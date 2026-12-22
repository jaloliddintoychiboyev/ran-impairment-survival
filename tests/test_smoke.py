"""Smoke tests to verify the package imports cleanly."""

from __future__ import annotations


def test_import_root() -> None:
    import src  # noqa: F401


def test_import_models() -> None:
    from src.models import (  # noqa: F401
        CompetingRisksHead,
        LUPIVariationalStateSpaceModel,
        SemiMarkovHead,
    )


def test_survival_heads_return_scalars() -> None:
    import torch

    from src.models import CompetingRisksHead, SemiMarkovHead

    cr = CompetingRisksHead(in_dim=8)
    sm = SemiMarkovHead(in_dim=8)
    h = torch.zeros(2, 4, 8)

    pi = cr(h)
    assert pi.shape == (2, 4, 3)

    trans = sm(h)
    assert trans.shape == (2, 4, 5, 5)

    assert cr.loss(pi, torch.zeros(2), torch.zeros(2, dtype=torch.long), torch.zeros(2)).shape == ()
    assert sm.loss(trans, torch.zeros(2)).shape == ()
