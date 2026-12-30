"""Compare student-only vs LUPI (student+teacher) on Raida 2020 PRB congestion prediction.

Task: given UE observables (TBS avg, TBS max, sample duration) at time t, predict
whether PRB utilization will exceed 95% for >= 5 s within the next 5 s (y_cong_h10).

Two configurations trained on the same splits:
  - student-only: VSSM with u_dim = 0, no teacher branch
  - LUPI:         VSSM with u_dim = 1 (prb_utilization_perc/100), teacher sees
                  u_t, student does not; distillation loss weight 0.5

5-fold trace-grouped CV over 30 pseudo-traces.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.raida_loader import load_pla, label_congestion, RaidaConfig, UE_OBSERVABLE
from src.data import trace_grouped_folds
from src.models.lupi_vssm import LUPIVariationalStateSpaceModel, loss_fn
from src.models.survival import CompetingRisksHead, _survival_from_hazards

import os
ROOT = Path(os.environ.get("RAIDA_ROOT", Path(__file__).resolve().parents[1] / "data" / "raida_2020"))
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

SEQ_LEN = 40          # 40 samples = ~20 s at 500 ms
STRIDE = 20
HORIZON_LABEL = "y_cong_h10"  # ~5 s ahead
MAX_HORIZON = 40
SEED = 1
N_SPLITS = 5
EPOCHS = 10
BATCH_SIZE = 128
Z_DIM = 8
HIDDEN = 48


class RaidaDataset(Dataset):
    def __init__(self, labeled: pd.DataFrame, feature_cols, use_privileged: bool):
        self.use_privileged = use_privileged
        self.seqs = []
        self._cache = {}
        # Global standardization stats (robust: subtract median, divide by IQR/1.35)
        self.x_mean = labeled[feature_cols].median().to_numpy(dtype=np.float32)
        q75 = labeled[feature_cols].quantile(0.75).to_numpy(dtype=np.float32)
        q25 = labeled[feature_cols].quantile(0.25).to_numpy(dtype=np.float32)
        self.x_scale = np.maximum((q75 - q25) / 1.35, 1e-6).astype(np.float32)
        r_med = float(labeled["tbs_avg_bits"].median())
        r_iqr = float((labeled["tbs_avg_bits"].quantile(0.75)
                       - labeled["tbs_avg_bits"].quantile(0.25)) / 1.35)
        self.r_mean = r_med
        self.r_scale = max(r_iqr, 1e-6)
        for tid, sub in labeled.groupby("trace_id", sort=False):
            sub = sub.reset_index(drop=True)
            n = len(sub)
            if n < SEQ_LEN + 1:
                continue
            xs = (sub[feature_cols].to_numpy(dtype=np.float32) - self.x_mean) / self.x_scale
            xs = np.clip(xs, -5.0, 5.0)
            r = (sub["tbs_avg_bits"].to_numpy(dtype=np.float32) - self.r_mean) / self.r_scale
            r = np.clip(r, -5.0, 5.0)
            u = sub["prb_utilization_perc"].to_numpy(dtype=np.float32) / 100.0 if use_privileged else None
            y = sub[HORIZON_LABEL].to_numpy(dtype=np.int8)
            steps_to = sub["steps_to_congestion"].to_numpy(dtype=np.int32)
            onset = (sub["congestion_state"].to_numpy(dtype=np.int8))
            self._cache[tid] = dict(x=xs, r=r, u=u, y=y, steps=steps_to, onset=onset)
            for s in range(0, n - SEQ_LEN, STRIDE):
                self.seqs.append((tid, s, s + SEQ_LEN))

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        tid, s, e = self.seqs[i]
        c = self._cache[tid]
        x = torch.from_numpy(c["x"][s:e])
        r_prev = torch.from_numpy(np.concatenate([[0.0], c["r"][s:e - 1]])[:, None].astype(np.float32))
        r_tgt = torch.from_numpy(c["r"][s:e])
        y = torch.tensor(int(c["y"][e - 1]), dtype=torch.float32)
        et = torch.tensor(int(min(c["steps"][e - 1], MAX_HORIZON - 1)), dtype=torch.long)
        obs = torch.tensor(1.0 if int(c["steps"][e - 1]) < MAX_HORIZON else 0.0, dtype=torch.float32)
        if self.use_privileged:
            u = torch.from_numpy(c["u"][s:e, None].astype(np.float32))
            return x, r_prev, r_tgt, y, et, obs, u
        else:
            return x, r_prev, r_tgt, y, et, obs, torch.zeros(0)  # placeholder


class _Model(torch.nn.Module):
    def __init__(self, x_dim: int, u_dim: int):
        super().__init__()
        self.vssm = LUPIVariationalStateSpaceModel(
            x_dim=x_dim, r_dim=1, u_dim=u_dim, z_dim=Z_DIM, hidden=HIDDEN,
        )
        self.cr = CompetingRisksHead(in_dim=Z_DIM + x_dim, num_causes=1, max_horizon=MAX_HORIZON)

    def forward(self, x, r_prev, u=None):
        out = self.vssm(x, r_prev, u=u, m=None)
        z_last = out["z_student"][:, -1]
        x_last = x[:, -1]
        h = torch.cat([z_last, x_last], dim=-1)
        out["hazards"] = self.cr(h)
        return out


def _train_eval(labeled, folds, use_privileged: bool, lupi_weight: float):
    feature_cols = UE_OBSERVABLE
    ds = RaidaDataset(labeled, feature_cols, use_privileged=use_privileged)
    print(f"  Dataset ({'LUPI' if use_privileged else 'student-only'}): {len(ds)} seqs")
    tid_arr = np.array([s[0] for s in ds.seqs])
    results = []
    for fi, (tr, te) in enumerate(folds(tid_arr)):
        model = _Model(x_dim=len(feature_cols), u_dim=1 if use_privileged else 0)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        tr_loader = DataLoader(Subset(ds, tr.tolist()), batch_size=BATCH_SIZE, shuffle=True)
        va_loader = DataLoader(Subset(ds, te.tolist()), batch_size=BATCH_SIZE, shuffle=False)
        for ep in range(EPOCHS):
            model.train()
            losses = []
            for batch in tr_loader:
                if use_privileged:
                    x, r_prev, r_tgt, y, et, obs, u = batch
                else:
                    x, r_prev, r_tgt, y, et, obs, _ = batch
                    u = None
                opt.zero_grad()
                out = model(x, r_prev, u=u)
                vssm_loss = loss_fn(out, r_tgt, lupi_weight=lupi_weight, kl_weight=0.1, recon_weight=0.5)
                cr_loss = model.cr.loss(out["hazards"], et, torch.zeros_like(et), obs)
                total = vssm_loss["loss"] + cr_loss
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                losses.append(total.item())
            print(f"    fold={fi} ep={ep} loss={np.mean(losses):.3f}", flush=True)
        model.eval()
        ps, ys = [], []
        with torch.no_grad():
            for batch in va_loader:
                if use_privileged:
                    x, r_prev, r_tgt, y, et, obs, u = batch
                else:
                    x, r_prev, r_tgt, y, et, obs, _ = batch
                    u = None
                out = model(x, r_prev, u=u)
                h = out["hazards"]
                S = _survival_from_hazards(h)
                p = (1.0 - S[:, 10]).clamp(0, 1).cpu().numpy()
                ps.append(p); ys.append(y.numpy())
        y_all = np.concatenate(ys); p_all = np.concatenate(ps)
        if len(np.unique(y_all)) < 2:
            print(f"    fold={fi}: no positives in test, skipping")
            continue
        row = {
            "fold": fi, "config": "LUPI" if use_privileged else "student-only",
            "roc_auc": roc_auc_score(y_all, p_all),
            "pr_auc": average_precision_score(y_all, p_all),
            "brier": brier_score_loss(y_all, p_all),
            "n_val": len(y_all), "pos_rate": float(y_all.mean()),
        }
        results.append(row)
        print(f"    fold={fi} RESULT: ROC-AUC={row['roc_auc']:.3f} PR-AUC={row['pr_auc']:.3f}", flush=True)
    return results


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    t0 = time.time()
    df = load_pla(ROOT, n_pseudo_traces=30)
    labeled = label_congestion(df)
    print(f"Loaded + labeled in {time.time()-t0:.1f}s")
    print(f"  rows={len(labeled)}, pseudo-traces={labeled['trace_id'].nunique()}, pos@h10={labeled['y_cong_h10'].mean():.3f}")

    # Precompute folds deterministically on the pseudo-trace granularity
    def folds_from_seqs(tid_arr):
        fake = pd.DataFrame({"trace_id": tid_arr, "sample_idx": np.arange(len(tid_arr))})
        return trace_grouped_folds(fake, n_splits=N_SPLITS, purge_gap_seconds=0, seed=SEED)

    all_rows = []
    print("\n=== Student-only ===")
    all_rows.extend(_train_eval(labeled, folds_from_seqs, use_privileged=False, lupi_weight=0.0))
    print("\n=== LUPI (teacher sees PRB, student does not) ===")
    all_rows.extend(_train_eval(labeled, folds_from_seqs, use_privileged=True, lupi_weight=0.5))

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(OUT / "lupi_raida_per_fold.csv", index=False)
    summary = df_out.groupby("config").agg(
        ROC_AUC=("roc_auc", "mean"), ROC_AUC_std=("roc_auc", "std"),
        PR_AUC=("pr_auc", "mean"), PR_AUC_std=("pr_auc", "std"),
        Brier=("brier", "mean"), Brier_std=("brier", "std"),
        n_folds=("fold", "count"),
    ).reset_index()
    summary.to_csv(OUT / "lupi_raida_summary.csv", index=False)
    print("\n=== SUMMARY ===")
    print(summary.to_string(index=False))
    print(f"\nWrote {OUT/'lupi_raida_per_fold.csv'} and {OUT/'lupi_raida_summary.csv'}")


if __name__ == "__main__":
    main()
