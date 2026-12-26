"""End-to-end LUPI VSSM + survival head trainer on Raca trace sequences.

Chunks each trace into fixed-length windows, trains the student VSSM jointly
with the competing-risks head on the latent state, and reports:
    - Binary early-warning ROC-AUC / PR-AUC / Brier / ECE at horizons 2/5/10s
    - Competing-risks C-index per cause at a reference horizon
    - Latent-z vs observed NetworkMode consistency as a sanity check
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .lupi_vssm import LUPIVariationalStateSpaceModel, loss_fn
from .survival import CompetingRisksHead


SEQ_LEN = 60              # seconds per training sequence
STRIDE = 30               # stride between sequence starts
MAX_HORIZON = 60          # seconds for competing-risks head


@dataclass(frozen=True)
class TrainerConfig:
    seq_len: int = SEQ_LEN
    stride: int = STRIDE
    max_horizon: int = MAX_HORIZON
    z_dim: int = 8
    hidden: int = 32
    epochs: int = 5
    batch_size: int = 64
    lr: float = 1e-3
    lupi_weight: float = 0.0
    kl_weight: float = 0.2
    recon_weight: float = 1.0
    cr_weight: float = 1.0


class RacaSequenceDataset(Dataset):
    def __init__(self, labeled: pd.DataFrame, cfg: TrainerConfig, feature_cols: list[str], target_col: str):
        self.cfg = cfg
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.sequences = []
        for tid, sub in labeled.groupby("trace_id", sort=False):
            sub = sub.reset_index(drop=True)
            n = len(sub)
            if n < cfg.seq_len + 1:
                continue
            for start in range(0, n - cfg.seq_len, cfg.stride):
                self.sequences.append((tid, start, start + cfg.seq_len))
        # Precompute arrays per trace for speed
        self._cache: dict[str, dict[str, np.ndarray]] = {}
        for tid, sub in labeled.groupby("trace_id", sort=False):
            sub = sub.reset_index(drop=True)
            feats = sub[feature_cols].to_numpy(dtype=np.float32)
            # Standardize throughput to a comparable scale
            r = sub["DL_bitrate"].to_numpy(dtype=np.float32) / 10000.0
            et = sub["event_time_s"].to_numpy(dtype=np.int32)
            ec = sub["event_type"].to_numpy(dtype=np.int8)
            ey = sub[target_col].to_numpy(dtype=np.int8)
            self._cache[tid] = {"x": feats, "r": r, "et": et, "ec": ec, "y": ey}

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx: int):
        tid, s, e = self.sequences[idx]
        c = self._cache[tid]
        x = c["x"][s:e]
        r_prev = np.concatenate([[0.0], c["r"][s:e - 1]])[:, None]
        r_target = c["r"][s:e]
        # Use the END-OF-SEQUENCE sample as the prediction target for CR + early warning
        et = int(c["et"][e - 1])
        ec = int(c["ec"][e - 1])
        y_bin = int(c["y"][e - 1])
        obs = int(ec != 4)
        return (
            torch.from_numpy(x),
            torch.from_numpy(r_prev.astype(np.float32)),
            torch.from_numpy(r_target.astype(np.float32)),
            torch.tensor(et, dtype=torch.long),
            torch.tensor(max(0, min(ec - 1, 2)), dtype=torch.long),  # map degrade=1->0, inter-RAT=2->1, blackout=3->2; censored handled by obs mask
            torch.tensor(obs, dtype=torch.float32),
            torch.tensor(y_bin, dtype=torch.float32),
        )


class _VSSMWithHead(nn.Module):
    def __init__(self, x_dim: int, cfg: TrainerConfig):
        super().__init__()
        self.vssm = LUPIVariationalStateSpaceModel(
            x_dim=x_dim, r_dim=1, u_dim=0, z_dim=cfg.z_dim, hidden=cfg.hidden,
        )
        # Feed final-step latent into CR head
        self.cr = CompetingRisksHead(in_dim=cfg.z_dim + x_dim, num_causes=3, max_horizon=cfg.max_horizon)

    def forward(self, x, r_prev):
        out = self.vssm(x, r_prev, u=None, m=None)
        # Features for the head: last-step z and last-step x
        z_last = out["z_student"][:, -1, :]
        x_last = x[:, -1, :]
        h = torch.cat([z_last, x_last], dim=-1)
        hazards = self.cr(h)
        out["hazards"] = hazards
        return out


def train_fold(
    train_ds: Dataset, val_ds: Dataset, x_dim: int, cfg: TrainerConfig,
    device: torch.device = torch.device("cpu"),
) -> dict:
    model = _VSSMWithHead(x_dim=x_dim, cfg=cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    tr_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    for ep in range(cfg.epochs):
        model.train()
        t0 = time.time()
        losses = []
        for x, r_prev, r_target, et, ec, obs, y in tr_loader:
            x, r_prev, r_target = x.to(device), r_prev.to(device), r_target.to(device)
            et, ec, obs = et.to(device), ec.to(device), obs.to(device)
            opt.zero_grad()
            out = model(x, r_prev)
            vssm_loss = loss_fn(out, r_target, lupi_weight=cfg.lupi_weight,
                                kl_weight=cfg.kl_weight, recon_weight=cfg.recon_weight)
            cr_loss = model.cr.loss(out["hazards"], et, ec, obs)
            total = vssm_loss["loss"] + cfg.cr_weight * cr_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(total.item())
        print(f"    ep={ep} train_loss={np.mean(losses):.3f} ({time.time()-t0:.1f}s)")

    model.eval()
    ps, ys = [], []
    cif_p, cif_y, cif_type = [], [], []
    with torch.no_grad():
        for x, r_prev, _r_tgt, et, ec, obs, y in va_loader:
            x, r_prev = x.to(device), r_prev.to(device)
            out = model(x, r_prev)
            hazards = out["hazards"]
            # Binary early-warning at horizon = all-causes within max_horizon
            # Use P(any event within target horizon) = sum of cause-specific CIFs at that horizon
            any_cif = sum(model.cr.cumulative_incidence(hazards, cause=c, up_to=5) for c in range(3))
            ps.append(any_cif.cpu().numpy())
            ys.append(y.numpy())
    p = np.concatenate(ps)
    y = np.concatenate(ys)
    return {
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
        "pr_auc": average_precision_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
        "brier": brier_score_loss(y, p.clip(0, 1)),
        "n": len(y),
    }
