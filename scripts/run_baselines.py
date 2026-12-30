"""Run tabular baselines on Raca Op A and Op B across all (window, horizon) combos.

Writes per-fold results + aggregated summary tables to results/.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_corpus, trace_grouped_folds
from src.data.labels import label_corpus, LabelConfig
from src.data.features import build_window_features
from src.baselines.tabular import train_all, summarize

import os
ROOT = Path(os.environ.get("RACA_ROOT", Path(__file__).resolve().parents[1] / "data" / "raca_4g" / "Dataset"))
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

WINDOWS = (5, 10)
HORIZONS = (2, 5, 10)
SEED = 1


def run_for_operator(op: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    corpus, _ = load_corpus(ROOT, operator=op)
    q25 = float(corpus[corpus["NetworkMode"] == "LTE"]["DL_bitrate"].quantile(0.25))
    labeled = label_corpus(corpus, LabelConfig(degrade_threshold_kbps=q25))
    print(f"[Op {op}] loaded+labeled in {time.time()-t0:.1f}s | rows={len(labeled)} | LTE-Q25={q25:.1f} kbps")

    all_fold_rows: list[dict] = []
    for W in WINDOWS:
        for H in HORIZONS:
            print(f"[Op {op}] building features W={W}s H={H}s ...", flush=True)
            X, y, tid, sidx, names = build_window_features(labeled, window_s=W, horizon_s=H)
            # 5-fold trace-grouped CV: build folds on a per-row DataFrame
            fake_df = pd.DataFrame({"trace_id": tid, "sample_idx": sidx})
            folds = list(trace_grouped_folds(fake_df, n_splits=5, purge_gap_seconds=0, seed=SEED))
            print(f"[Op {op} W={W} H={H}] X={X.shape} pos={y.mean():.4f} folds={len(folds)}", flush=True)
            res = train_all(X, y, folds, W, H, names, seed=SEED)
            for r in res:
                row = r.__dict__ | {"operator": op}
                all_fold_rows.append(row)
    fold_df = pd.DataFrame(all_fold_rows)
    return fold_df, fold_df


def main():
    all_folds = []
    all_aggs = []
    for op in ("A", "B"):
        fdf, _ = run_for_operator(op)
        all_folds.append(fdf)
    full = pd.concat(all_folds, ignore_index=True)
    full.to_csv(OUT / "new_baselines_per_fold.csv", index=False)
    agg = full.groupby(["operator", "model", "window", "horizon"]).agg(
        ROC_AUC=("roc_auc", "mean"), ROC_AUC_std=("roc_auc", "std"),
        PR_AUC=("pr_auc", "mean"), PR_AUC_std=("pr_auc", "std"),
        Brier=("brier", "mean"), Brier_std=("brier", "std"),
        ECE=("ece", "mean"), ECE_std=("ece", "std"),
        Precision=("precision", "mean"), Recall=("recall", "mean"), F1=("f1", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "new_baselines_summary.csv", index=False)
    print(f"\nWrote {OUT/'new_baselines_per_fold.csv'}")
    print(f"Wrote {OUT/'new_baselines_summary.csv'}")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
