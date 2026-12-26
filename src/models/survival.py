"""Discrete-time competing-risks and semi-Markov transition heads.

Competing-risks setup (§4.D of the manuscript):
    For each row t we observe (T_t, delta_t, c_t) where
        T_t = seconds until the first event of type in {1,2,3}, or until trace end
        c_t in {1,2,3} is the event type (1=degradation, 2=inter-RAT, 3=black-out)
        delta_t = 0 iff right-censored

    Cause-specific discrete hazard at interval tau is
        lambda_j(tau | h) = sigma(W_j h + b_j)
    Overall survival to tau
        S(tau | h) = prod_{s<tau} (1 - sum_j lambda_j(s | h))
    Interval-censored CR likelihood per row:
        delta=1: log(lambda_{c}(T | h)) + log(S(T | h))
        delta=0: log(S(T | h))
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _survival_from_hazards(hazards: torch.Tensor) -> torch.Tensor:
    """hazards: (B, T, C). Returns S(tau) at the END of each interval tau: (B, T)."""
    overall = hazards.sum(dim=-1).clamp(min=0.0, max=0.999)
    one_minus = (1.0 - overall).clamp(min=1e-6)
    log_surv = torch.log(one_minus).cumsum(dim=-1)
    return log_surv.exp()


class CompetingRisksHead(nn.Module):
    def __init__(self, in_dim: int, num_causes: int = 3, max_horizon: int = 60) -> None:
        super().__init__()
        self.num_causes = num_causes
        self.max_horizon = max_horizon
        self.hazard_logits = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(),
            nn.Linear(64, num_causes * max_horizon),
        )
        # Initialize final layer bias to output small initial hazards (sigmoid(-4) ~ 0.018)
        # Without this, three unbiased causes each ~0.5 sum to 1.5 and the survival collapses at step 0.
        with torch.no_grad():
            self.hazard_logits[-1].bias.fill_(-4.0)
            self.hazard_logits[-1].weight.mul_(0.01)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, in_dim). Returns hazards: (B, max_horizon, num_causes)."""
        B = h.shape[0]
        raw = self.hazard_logits(h).view(B, self.max_horizon, self.num_causes)
        return torch.sigmoid(raw)

    def loss(
        self,
        hazards: torch.Tensor,     # (B, H, C) per-interval cause-specific hazards
        event_time: torch.Tensor,  # (B,) int, seconds to event (clipped to H-1)
        event_cause: torch.Tensor, # (B,) long in 0..C (C = censored)
        event_observed: torch.Tensor,  # (B,) float 1/0
    ) -> torch.Tensor:
        """Discrete-time competing-risks log-likelihood (negative, averaged)."""
        B, H, C = hazards.shape
        device = hazards.device
        et = event_time.clamp(max=H - 1).long()
        surv = _survival_from_hazards(hazards)          # (B, H), S(end of interval tau)
        prev_surv = torch.cat([torch.ones(B, 1, device=device), surv[:, :-1]], dim=1)  # S(start of tau)
        idx = torch.arange(B, device=device)
        # for observed rows: log pi_c(T) = log prev_surv(T) + log hazard_{c}(T)
        hazard_at_event = hazards[idx, et, event_cause.clamp(max=C - 1).long()]
        log_pi = torch.log(prev_surv[idx, et].clamp(min=1e-8)) + torch.log(hazard_at_event.clamp(min=1e-8))
        # for censored rows: log S(T)
        log_s = torch.log(surv[idx, et].clamp(min=1e-8))
        ll = event_observed * log_pi + (1.0 - event_observed) * log_s
        return -ll.mean()

    def cumulative_incidence(self, hazards: torch.Tensor, cause: int, up_to: int) -> torch.Tensor:
        """CIF_c(up_to): P(event at or before `up_to`, of cause `c`). Returns (B,)."""
        surv = _survival_from_hazards(hazards)
        B, H, C = hazards.shape
        prev_surv = torch.cat([torch.ones(B, 1, device=hazards.device), surv[:, :-1]], dim=1)
        contrib = prev_surv * hazards[..., cause]
        return contrib[:, :up_to + 1].sum(dim=1)


class SemiMarkovHead(nn.Module):
    """Semi-Markov transition head with discrete-Weibull sojourn hazards.

    State transitions follow a semi-Markov chain over the 5 states, with the
    sojourn-time hazard in each state governed by a discrete-Weibull
    shape/scale pair.
    """
    def __init__(self, in_dim: int, num_states: int = 5) -> None:
        super().__init__()
        self.num_states = num_states
        self.transition_logits = nn.Linear(in_dim, num_states * num_states)
        self.log_weibull_shape = nn.Parameter(torch.zeros(num_states))
        self.weibull_scale_head = nn.Linear(in_dim, num_states)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = h.shape[0]
        trans = torch.softmax(
            self.transition_logits(h).view(B, self.num_states, self.num_states), dim=-1,
        )
        shape = F.softplus(self.log_weibull_shape).clamp(min=0.5, max=5.0)
        scale = F.softplus(self.weibull_scale_head(h)).clamp(min=1.0)
        return trans, shape, scale

    def loss(
        self,
        trans: torch.Tensor,       # (B, S, S)
        shape: torch.Tensor,       # (S,)
        scale: torch.Tensor,       # (B, S)
        from_state: torch.Tensor,  # (B,) long
        to_state: torch.Tensor,    # (B,) long
        sojourn: torch.Tensor,     # (B,) float seconds >=1
        observed: torch.Tensor,    # (B,) float 1/0
    ) -> torch.Tensor:
        """Discrete-Weibull semi-Markov likelihood (negative log-likelihood)."""
        B = trans.shape[0]
        idx = torch.arange(B, device=trans.device)
        # transition log-prob
        log_trans = torch.log(trans[idx, from_state, to_state].clamp(min=1e-8))
        # discrete Weibull PMF: p(k) = exp(-((k-1)/scale)^shape) - exp(-(k/scale)^shape)
        k = sojourn.clamp(min=1.0)
        s = shape[from_state]
        sc = scale[idx, from_state].clamp(min=1.0)
        s_prev = torch.exp(-((k - 1) / sc).pow(s))
        s_curr = torch.exp(-(k / sc).pow(s))
        pmf = (s_prev - s_curr).clamp(min=1e-8)
        log_sojourn = torch.log(pmf)
        log_surv = torch.log(s_curr.clamp(min=1e-8))
        ll = observed * (log_trans + log_sojourn) + (1.0 - observed) * log_surv
        return -ll.mean()
