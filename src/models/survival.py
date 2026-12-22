"""Discrete-time competing-risks and semi-Markov transition heads."""

from __future__ import annotations

import torch
from torch import nn


class CompetingRisksHead(nn.Module):
    """Cause-specific hazards for degradation, inter-RAT fallback, and black-out.

    Operates on discrete 1-second intervals under right censoring.
    """

    def __init__(self, in_dim: int, num_causes: int = 3) -> None:
        super().__init__()
        self.hazard_logits = nn.Linear(in_dim, num_causes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.hazard_logits(h))

    def loss(
        self,
        pi: torch.Tensor,
        event_time: torch.Tensor,
        event_cause: torch.Tensor,
        event_observed: torch.Tensor,
    ) -> torch.Tensor:
        """Discrete-time competing-risks likelihood.

        TODO: Implement the interval-censored competing-risks likelihood
        exactly as written in Section IV.D of the manuscript. The current
        implementation is a placeholder that returns a scalar zero so the
        pipeline can be wired end-to-end.
        """
        _ = (pi, event_time, event_cause, event_observed)
        return torch.zeros((), device=pi.device)


class SemiMarkovHead(nn.Module):
    """Semi-Markov transition head with discrete-Weibull sojourn hazards."""

    def __init__(self, in_dim: int, num_states: int = 5) -> None:
        super().__init__()
        self.transition_logits = nn.Linear(in_dim, num_states * num_states)
        self.weibull_shape = nn.Parameter(torch.ones(num_states))
        self.num_states = num_states

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.transition_logits(h).view(*h.shape[:-1], self.num_states, self.num_states)
        return torch.softmax(logits, dim=-1)

    def loss(
        self,
        transitions: torch.Tensor,
        sojourn_times: torch.Tensor,
    ) -> torch.Tensor:
        """TODO: Implement the discrete-Weibull semi-Markov likelihood."""
        _ = (transitions, sojourn_times)
        return torch.zeros((), device=transitions.device)
