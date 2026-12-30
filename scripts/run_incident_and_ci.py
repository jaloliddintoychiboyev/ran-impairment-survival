"""Pure-incident variant (filter to rows currently in Normal state) + per-cause
competing-risks C-index for a Random Forest classifier trained per cause.

Reports the fair "true early-warning" numbers and the discrimination by cause.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_corpus, trace_grouped_folds
from src.data.labels import label_corpus, LabelConfig, STATE_NAMES
from src.data.features import build_window_features

import os
ROOT = Path(os.environ.get("RACA_ROOT", Path(__file__).resolve().parents[1] / "data" / "raca_4g" / "Dataset"))
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

W = 10
HORIZONS = (2, 5, 10)
SEED = 1


def _ece(y, p, nb=10):
    bins = np.linspace(0, 1, nb + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, nb - 1)
    e = 0.0
    for b in range(nb):
        m = idx == b
        if not m.any(): continue
        e += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return e


def run_for_operator(op: str):
    corpus, _ = load_corpus(ROOT, operator=op)
    q25 = float(corpus[corpus["NetworkMode"] == "LTE"]["DL_bitrate"].quantile(0.25))
    labeled = label_corpus(corpus, LabelConfig(degrade_threshold_kbps=q25))

    # Full features
    X, y_dummy, tid, sidx, names = build_window_features(labeled, window_s=W, horizon_s=2)

    # Pull per-row state and event info from labeled, aligned to feature rows
    labeled_by_trace = {t: g.reset_index(drop=True) for t, g in labeled.groupby("trace_id", sort=False)}
    state_at_t = np.empty(len(X), dtype=np.int8)
    event_type = np.empty(len(X), dtype=np.int8)
    event_time = np.empty(len(X), dtype=np.int32)
    for i in range(len(X)):
        sub = labeled_by_trace[tid[i]]
        s = sidx[i]
        state_at_t[i] = sub["state"].iloc[s]
        event_type[i] = sub["event_type"].iloc[s]
        event_time[i] = sub["event_time_s"].iloc[s]

    rows = []
    # 1) Pure-incident per-horizon binary early warning
    normal_mask = state_at_t == 0
    print(f"[Op {op}] normal-state rows: {normal_mask.sum()}/{len(X)} ({100*normal_mask.mean():.1f}%)")
    for H in HORIZONS:
        # Label = any terminal event in (t, t+H]
        y = ((event_time > 0) & (event_time <= H) & (event_type != 4)).astype(np.int8)
        y_norm = y[normal_mask]
        X_norm = X[normal_mask]
        tid_norm = tid[normal_mask]
        sidx_norm = sidx[normal_mask]
        fake = pd.DataFrame({"trace_id": tid_norm, "sample_idx": sidx_norm})
        folds = list(trace_grouped_folds(fake, n_splits=5, purge_gap_seconds=0, seed=SEED))
        for fi, (tr, te) in enumerate(folds):
            if y_norm[tr].sum() == 0 or y_norm[te].sum() == 0:
                print(f"  [{op} H={H} fold={fi}] skipping (no positives)")
                continue
            rf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=50, n_jobs=-1, random_state=SEED)
            rf.fit(X_norm[tr], y_norm[tr])
            p = rf.predict_proba(X_norm[te])[:, 1]
            rows.append({
                "operator": op, "task": f"pure_incident_H{H}", "fold": fi,
                "model": "RF", "window": W, "horizon": H, "pos_rate": float(y_norm.mean()),
                "roc_auc": roc_auc_score(y_norm[te], p),
                "pr_auc": average_precision_score(y_norm[te], p),
                "brier": brier_score_loss(y_norm[te], p),
                "ece": _ece(y_norm[te], p),
            })
            print(f"  [{op} pure-incident H={H} fold={fi}] ROC-AUC={rows[-1]['roc_auc']:.3f} PR-AUC={rows[-1]['pr_auc']:.3f} Brier={rows[-1]['brier']:.3f}")

    # 2) Per-cause one-vs-rest at reference horizon H=5 for competing risks
    H_ref = 5
    for cause in (1, 2, 3):
        # Label = next event of this specific cause within H_ref, among normal-state rows
        y = ((event_time > 0) & (event_time <= H_ref) & (event_type == cause)).astype(np.int8)
        y_norm = y[normal_mask]
        X_norm_c = X[normal_mask]
        fake = pd.DataFrame({"trace_id": tid[normal_mask], "sample_idx": sidx[normal_mask]})
        folds = list(trace_grouped_folds(fake, n_splits=5, purge_gap_seconds=0, seed=SEED))
        for fi, (tr, te) in enumerate(folds):
            if y_norm[tr].sum() == 0 or y_norm[te].sum() == 0:
                continue
            rf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=50, n_jobs=-1, random_state=SEED)
            rf.fit(X_norm_c[tr], y_norm[tr])
            p = rf.predict_proba(X_norm_c[te])[:, 1]
            rows.append({
                "operator": op, "task": f"cause_{STATE_NAMES[cause]}_H{H_ref}", "fold": fi,
                "model": "RF", "window": W, "horizon": H_ref, "pos_rate": float(y_norm.mean()),
                "roc_auc": roc_auc_score(y_norm[te], p),
                "pr_auc": average_precision_score(y_norm[te], p),
                "brier": brier_score_loss(y_norm[te], p),
                "ece": _ece(y_norm[te], p),
            })
            print(f"  [{op} cause={STATE_NAMES[cause]} H={H_ref} fold={fi}] ROC-AUC={rows[-1]['roc_auc']:.3f} PR-AUC={rows[-1]['pr_auc']:.3f} pos_rate={y_norm.mean():.3f}")
    return rows


def main():
    all_rows = []
    for op in ("A", "B"):
        all_rows.extend(run_for_operator(op))
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "incident_and_cause_per_fold.csv", index=False)
    print(f"\nWrote {OUT/'incident_and_cause_per_fold.csv'}")
    agg = df.groupby(["operator", "task"]).agg(
        ROC_AUC=("roc_auc", "mean"), ROC_AUC_std=("roc_auc", "std"),
        PR_AUC=("pr_auc", "mean"), Brier=("brier", "mean"), ECE=("ece", "mean"),
        pos_rate=("pos_rate", "mean"), n_folds=("fold", "count"),
    ).reset_index()
    agg.to_csv(OUT / "incident_and_cause_summary.csv", index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
