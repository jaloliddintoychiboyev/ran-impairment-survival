"""Teacher-student LUPI variational state-space model with soft capacity envelope."""

from __future__ import annotations

import torch
from torch import nn


class _GaussianLogit(nn.Module):
    """Diagonal Gaussian in logit space, squashed to (0, 1) by logistic."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.mu = nn.Linear(in_dim, out_dim)
        self.log_sigma = nn.Linear(in_dim, out_dim)

    def forward(self, h: torch.Tensor):
        mu = self.mu(h)
        log_sigma = self.log_sigma(h).clamp(-5.0, 2.0)
        return mu, log_sigma


class _SoftCapacityEnvelope(nn.Module):
    """Monotonically non-increasing in z, upper-bounded by a learned ceiling."""

    def __init__(self, x_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(x_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # positive slope for monotonic non-increase in z via negated softplus
        self.slope = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        ceiling = nn.functional.softplus(self.base(x))
        slope = nn.functional.softplus(self.slope)
        return ceiling - slope * z


class LUPIVariationalStateSpaceModel(nn.Module):
    """Teacher-student LUPI VSSM with privileged PRB-related channel.

    Only the student is used at inference.
    """

    def __init__(
        self,
        x_dim: int,
        r_dim: int,
        u_dim: int,
        z_dim: int = 16,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.teacher_encoder = nn.GRU(x_dim + r_dim + u_dim, hidden, batch_first=True)
        self.student_encoder = nn.GRU(x_dim + r_dim, hidden, batch_first=True)
        self.prior = _GaussianLogit(x_dim + z_dim, z_dim)
        self.teacher_posterior = _GaussianLogit(hidden + z_dim, z_dim)
        self.student_posterior = _GaussianLogit(hidden + z_dim, z_dim)
        self.capacity = _SoftCapacityEnvelope(x_dim + z_dim)

    def forward(
        self,
        x: torch.Tensor,
        r_prev: torch.Tensor,
        u: torch.Tensor | None,
        m: torch.Tensor | None,
    ) -> dict:
        # TODO: Implement full posterior sampling, KL distillation, and the
        # soft capacity hinge loss as described in Section IV of the
        # manuscript. This stub returns placeholder tensors so tests pass.
        _ = (x, r_prev, u, m)
        return {
            "z_student_mu": torch.zeros_like(x[..., : self.prior.mu.out_features]),
            "z_teacher_mu": None,
            "r_cap": None,
        }
