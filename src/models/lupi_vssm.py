"""Teacher-student LUPI variational state-space model with soft capacity envelope.

Follows paper §3:
    prior            p_theta(z_t | z_{t-1}, x_t)
    teacher posterior q_omega^T(z_t | z_{t-1}, x_t, r_{t-1}, u_t)       (training only)
    student posterior q_phi^S  (z_t | z_{t-1}, x_t, r_{t-1})            (deployed)
    capacity         r_cap(x_t, z_t), monotonically non-increasing in z_t

Training objective per batch:
    L_elbo       = reconstruction(r_t | r_cap(x_t, z_t)) - KL(q || p)
    L_distil     = KL(sg(q^T) || q^S)                                  (LUPI transfer, forward KL per paper Eq 4)
    L_total      = L_elbo + lupi_weight * L_distil

For Raca 4G there is no privileged u_t: we run the student-only branch
(lupi_weight = 0, teacher skipped) and still get the latent impairment state z_t
plus the capacity-envelope throughput prediction.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def _gaussian_kl(mu_q, logs_q, mu_p, logs_p):
    """Analytic KL(N(mu_q, s_q^2) || N(mu_p, s_p^2)) summed over last dim."""
    sq = (2 * logs_q).exp()
    sp = (2 * logs_p).exp()
    kl = logs_p - logs_q + (sq + (mu_q - mu_p) ** 2) / (2 * sp) - 0.5
    return kl.sum(dim=-1)


class _GaussianLogit(nn.Module):
    """Diagonal Gaussian over logit(z); z = sigmoid(logit)."""
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.mu = nn.Linear(in_dim, out_dim)
        self.log_sigma = nn.Linear(in_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, h: torch.Tensor):
        mu = self.mu(h)
        log_sigma = self.log_sigma(h).clamp(-5.0, 2.0)
        return mu, log_sigma


class _SoftCapacityEnvelope(nn.Module):
    """r_cap = softplus(f(x_t)) - softplus(slope) * z_t ; monotone decreasing in z."""
    def __init__(self, x_dim: int, z_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(x_dim, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )
        self.slope = nn.Parameter(torch.zeros(z_dim))
        self.log_noise = nn.Parameter(torch.tensor(-1.0))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ceiling = F.softplus(self.base(x)).squeeze(-1)
        slope = F.softplus(self.slope)
        mean = ceiling - (slope * z).sum(dim=-1)
        return mean, self.log_noise.exp()


class LUPIVariationalStateSpaceModel(nn.Module):
    def __init__(
        self,
        x_dim: int,
        r_dim: int = 1,
        u_dim: int = 0,
        z_dim: int = 8,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.use_teacher = u_dim > 0
        self.student_encoder = nn.GRU(x_dim + r_dim, hidden, batch_first=True)
        self.prior = _GaussianLogit(x_dim + z_dim, z_dim)
        self.student_posterior = _GaussianLogit(hidden + z_dim, z_dim)
        if self.use_teacher:
            self.teacher_encoder = nn.GRU(x_dim + r_dim + u_dim, hidden, batch_first=True)
            self.teacher_posterior = _GaussianLogit(hidden + z_dim, z_dim)
        self.capacity = _SoftCapacityEnvelope(x_dim, z_dim)

    def _init_z(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.z_dim, device=device)

    def _step(self, which: str, h_t, z_prev, x_t):
        if which == "prior":
            mu, logs = self.prior(torch.cat([x_t, z_prev], dim=-1))
        elif which == "student":
            mu, logs = self.student_posterior(torch.cat([h_t, z_prev], dim=-1))
        elif which == "teacher":
            mu, logs = self.teacher_posterior(torch.cat([h_t, z_prev], dim=-1))
        else:
            raise ValueError(which)
        return mu, logs

    def forward(
        self,
        x: torch.Tensor,            # (B, T, x_dim)
        r_prev: torch.Tensor,       # (B, T, 1)
        u: torch.Tensor | None = None,
        m: torch.Tensor | None = None,
    ) -> dict:
        B, T, _ = x.shape
        device = x.device
        h_stud, _ = self.student_encoder(torch.cat([x, r_prev], dim=-1))
        if self.use_teacher and u is not None:
            h_teach, _ = self.teacher_encoder(torch.cat([x, r_prev, u], dim=-1))
        else:
            h_teach = None

        z_s = self._init_z(B, device)
        z_t = self._init_z(B, device)
        prior_mus, prior_ls = [], []
        stud_mus, stud_ls, z_stud_samples = [], [], []
        teach_mus, teach_ls = [], []
        r_caps = []
        for t in range(T):
            x_t = x[:, t]
            # prior from prev z and x_t
            pmu, pls = self._step("prior", None, z_s, x_t)
            prior_mus.append(pmu); prior_ls.append(pls)
            # student posterior
            smu, sls = self._step("student", h_stud[:, t], z_s, x_t)
            stud_mus.append(smu); stud_ls.append(sls)
            eps = torch.randn_like(smu)
            z_s_sample = torch.sigmoid(smu + eps * sls.exp())
            z_stud_samples.append(z_s_sample)
            z_s = z_s_sample
            if self.use_teacher and h_teach is not None:
                tmu, tls = self._step("teacher", h_teach[:, t], z_t, x_t)
                teach_mus.append(tmu); teach_ls.append(tls)
                eps_t = torch.randn_like(tmu)
                z_t = torch.sigmoid(tmu + eps_t * tls.exp())
            r_mean, r_sig = self.capacity(x_t, z_s_sample)
            r_caps.append(r_mean)

        def _stack(xs): return torch.stack(xs, dim=1) if xs else None

        return {
            "prior_mu": _stack(prior_mus),
            "prior_logsig": _stack(prior_ls),
            "student_mu": _stack(stud_mus),
            "student_logsig": _stack(stud_ls),
            "teacher_mu": _stack(teach_mus),
            "teacher_logsig": _stack(teach_ls),
            "z_student": _stack(z_stud_samples),
            "r_cap": _stack(r_caps),
            "r_sig": self.capacity.log_noise.exp(),
        }


def loss_fn(
    out: dict,
    r_target: torch.Tensor,     # (B, T)
    lupi_weight: float = 0.0,
    kl_weight: float = 1.0,
    recon_weight: float = 1.0,
) -> dict:
    r_mean = out["r_cap"]
    r_sig = out["r_sig"]
    # Gaussian NLL on throughput (normalized target)
    recon = 0.5 * ((r_target - r_mean) / r_sig).pow(2) + r_sig.log()
    recon = recon.mean()

    kl = _gaussian_kl(out["student_mu"], out["student_logsig"], out["prior_mu"], out["prior_logsig"]).mean()

    distil = torch.zeros((), device=r_target.device)
    if lupi_weight > 0 and out["teacher_mu"] is not None:
        # Forward KL per paper Eq 4: KL( sg[q^T] || q^S ).
        # Teacher is stop-gradient (source); gradient flows through student (target).
        distil = _gaussian_kl(
            out["teacher_mu"].detach(), out["teacher_logsig"].detach(),
            out["student_mu"], out["student_logsig"],
        ).mean()

    total = recon_weight * recon + kl_weight * kl + lupi_weight * distil
    return {"loss": total, "recon": recon.detach(), "kl": kl.detach(), "distil": distil.detach()}
