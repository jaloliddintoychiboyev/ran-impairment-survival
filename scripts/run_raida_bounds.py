"""Establish the predictability bounds on Raida 2020:
    - Student-only (UE-observable TBS features, 5-fold trace-grouped CV)
    - PRB-oracle (UE + PRB privileged features) — upper bound a UE-side model
      could reach if it had access to the teacher's privileged channel.

The gap PRB-oracle - Student is the LUPI opportunity.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.raida_loader import load_pla, label_congestion, RaidaConfig, UE_OBSERVABLE
from src.data import trace_grouped_folds

import os
ROOT = Path(os.environ.get("RAIDA_ROOT", Path(__file__).resolve().parents[1] / "data" / "raida_2020"))
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

WINDOW = 10            # 10 samples = ~5 s at 500 ms
HORIZON_LABEL = "y_cong_h10"  # 5 s ahead
SEED = 1
N_SPLITS = 5


def _rolling_stats_df(sub: pd.DataFrame, cols: list[str], window: int) -> pd.DataFrame:
    frames = []
    for k in cols:
        r = sub[k].rolling(window, min_periods=1)
        frames.append(pd.DataFrame({
            f"{k}_mean": r.mean(), f"{k}_std": r.std(ddof=0).fillna(0),
            f"{k}_min": r.min(), f"{k}_max": r.max(),
        }))
    return pd.concat(frames, axis=1)


def _ece(y, p, nb=10):
    bins = np.linspace(0, 1, nb + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, nb - 1)
    e = 0.0
    for b in range(nb):
        m = idx == b
        if m.any():
            e += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return e


def main():
    t0 = time.time()
    df = load_pla(ROOT, n_pseudo_traces=30)
    lbl = label_congestion(df)
    print(f"Loaded + labeled in {time.time()-t0:.1f}s | rows={len(lbl)} | traces={lbl['trace_id'].nunique()}")
    print(f"  Positive rate ({HORIZON_LABEL}): {100*lbl[HORIZON_LABEL].mean():.2f}%")

    # Build features per trace
    feats = []
    for tid, sub in lbl.groupby("trace_id", sort=False):
        sub = sub.reset_index(drop=True)
        xf = _rolling_stats_df(sub, UE_OBSERVABLE + ["prb_utilization_perc"], WINDOW)
        xf["trace_id"] = tid
        xf["sample_idx"] = np.arange(len(sub))
        xf["y"] = sub[HORIZON_LABEL].values
        feats.append(xf.iloc[WINDOW - 1:])
    full = pd.concat(feats, ignore_index=True)
    y = full["y"].values.astype(np.int8)
    tid = full["trace_id"].values
    sidx = full["sample_idx"].values
    student_cols = [c for c in full.columns if c.startswith(tuple(UE_OBSERVABLE))]
    oracle_cols = student_cols + [c for c in full.columns if c.startswith("prb_utilization_perc")]
    print(f"  student feats: {len(student_cols)}   oracle feats: {len(oracle_cols)}")

    # 5-fold trace-grouped CV
    fake = pd.DataFrame({"trace_id": tid, "sample_idx": sidx})
    folds = list(trace_grouped_folds(fake, n_splits=N_SPLITS, purge_gap_seconds=0, seed=SEED))

    rows = []
    for name, cols in [("Student (UE only)", student_cols), ("PRB-oracle (UE + PRB)", oracle_cols)]:
        X = full[cols].values.astype(np.float32)
        for fi, (tr, te) in enumerate(folds):
            rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=50, n_jobs=-1, random_state=SEED)
            rf.fit(X[tr], y[tr])
            p = rf.predict_proba(X[te])[:, 1]
            row = {
                "config": name, "fold": fi,
                "roc_auc": roc_auc_score(y[te], p) if len(np.unique(y[te])) > 1 else float("nan"),
                "pr_auc": average_precision_score(y[te], p) if len(np.unique(y[te])) > 1 else float("nan"),
                "brier": brier_score_loss(y[te], p),
                "ece": _ece(y[te], p),
                "pos_rate": float(y[te].mean()),
                "n_val": len(y[te]),
            }
            rows.append(row)
            print(f"  [{name:<22s} fold={fi}] ROC-AUC={row['roc_auc']:.3f} PR-AUC={row['pr_auc']:.3f} Brier={row['brier']:.3f}", flush=True)

    df_rows = pd.DataFrame(rows)
    df_rows.to_csv(OUT / "raida_bounds_per_fold.csv", index=False)
    summary = df_rows.groupby("config").agg(
        ROC_AUC=("roc_auc", "mean"), ROC_AUC_std=("roc_auc", "std"),
        PR_AUC=("pr_auc", "mean"), PR_AUC_std=("pr_auc", "std"),
        Brier=("brier", "mean"), ECE=("ece", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "raida_bounds_summary.csv", index=False)
    print("\n=== SUMMARY ===")
    print(summary.to_string(index=False))

    # LUPI gap
    gap_roc = summary.loc[summary["config"] == "PRB-oracle (UE + PRB)", "ROC_AUC"].values[0] - \
              summary.loc[summary["config"] == "Student (UE only)", "ROC_AUC"].values[0]
    gap_pr = summary.loc[summary["config"] == "PRB-oracle (UE + PRB)", "PR_AUC"].values[0] - \
             summary.loc[summary["config"] == "Student (UE only)", "PR_AUC"].values[0]
    print(f"\nLUPI opportunity gap: ΔROC-AUC = {gap_roc:+.3f},  ΔPR-AUC = {gap_pr:+.3f}")


if __name__ == "__main__":
    main()
