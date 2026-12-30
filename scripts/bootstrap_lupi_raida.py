"""Paired trace-level bootstrap on Raida LUPI vs student predictions.

Reads results/lupi_raida_predictions.csv (one row per (seed, fold, trace_id,
seq_start, config, pred, label), produced by run_lupi_raida_multiseed.py).

Computes:
  - Per-seed per-config metrics (pooled over folds, each sequence counted once).
  - Across-seed mean + SD for each metric (sanity check vs fold-SD).
  - Paired trace-level bootstrap on the LUPI - student delta. For B samples:
        - Resample trace_ids with replacement.
        - For each seed, re-score both configs on predictions whose trace is
          in the resample. Take delta = metric(LUPI) - metric(student).
        - Average deltas across seeds -> one bootstrap estimate.
    Report mean delta and 2.5 / 97.5 percentile.
  - Base-rate Brier (predict mean label) and Brier skill = 1 - Brier/Brier_base.

Reviewer D2 (>=10 seeds + paired interval) and D9 (trace-level bootstrap,
base-rate, Brier skill).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

OUT = Path(__file__).resolve().parents[1] / "results"
B = 1000
RNG = np.random.default_rng(42)


def metric_set(y: np.ndarray, p: np.ndarray) -> dict:
    if len(np.unique(y)) < 2:
        return {"roc_auc": np.nan, "pr_auc": np.nan, "brier": np.nan}
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
    }


def main():
    preds = pd.read_csv(OUT / "lupi_raida_predictions.csv")
    seeds = sorted(preds["seed"].unique())
    traces = sorted(preds["trace_id"].unique())
    base_rate = float(preds[preds["config"] == "student"].drop_duplicates(
        subset=["trace_id", "seq_start"])["label"].mean())
    brier_base = base_rate * (1 - base_rate)  # Brier of always-predict-base-rate
    print(f"Seeds: {len(seeds)}, traces: {len(traces)}, base_rate={base_rate:.4f}, "
          f"Brier_base={brier_base:.4f}")

    # --- Per-seed per-config metrics (point estimates) ---
    per_seed = []
    for seed in seeds:
        for cfg in ["student", "LUPI"]:
            sub = preds[(preds["seed"] == seed) & (preds["config"] == cfg)]
            m = metric_set(sub["label"].to_numpy(), sub["pred"].to_numpy())
            m.update({"seed": seed, "config": cfg,
                      "brier_skill": 1 - m["brier"] / brier_base if not np.isnan(m["brier"]) else np.nan})
            per_seed.append(m)
    per_seed_df = pd.DataFrame(per_seed)
    per_seed_df.to_csv(OUT / "lupi_raida_per_seed.csv", index=False)

    summary = per_seed_df.groupby("config").agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        brier_mean=("brier", "mean"), brier_std=("brier", "std"),
        brier_skill_mean=("brier_skill", "mean"),
    ).reset_index()
    print("\n=== Per-seed summary (pooled over folds) ===")
    print(summary.to_string(index=False))

    # --- Paired trace-level bootstrap on (LUPI - student) delta ---
    pivot = preds.pivot_table(index=["seed", "trace_id", "seq_start"],
                               columns="config", values=["pred", "label"],
                               aggfunc="first").reset_index()
    pivot.columns = ["_".join(c for c in col if c).strip("_") for col in pivot.columns]
    # Verify labels agree between configs on paired rows
    assert np.array_equal(pivot["label_LUPI"].to_numpy(), pivot["label_student"].to_numpy()), \
        "Student and LUPI predictions should carry identical labels on paired rows"
    pivot = pivot.rename(columns={"label_LUPI": "label"}).drop(columns=["label_student"])

    # Precompute per-seed numpy slabs keyed by trace_id for fast bootstrap
    trace_arr = np.array(traces)
    n_traces = len(trace_arr)
    tid_to_idx = {t: i for i, t in enumerate(trace_arr)}

    # Group pivot rows by (seed, trace_id) once
    per_seed_cache = {}
    for seed in seeds:
        sub = pivot[pivot["seed"] == seed]
        tids = sub["trace_id"].map(tid_to_idx).to_numpy()
        y = sub["label"].to_numpy()
        ps = sub["pred_student"].to_numpy()
        pl = sub["pred_LUPI"].to_numpy()
        # groups[t] = row indices of rows with trace index t
        groups = [np.where(tids == t)[0] for t in range(n_traces)]
        per_seed_cache[seed] = (y, ps, pl, groups)

    deltas = {"roc_auc": [], "pr_auc": [], "brier": []}
    for b in range(B):
        boot_t_idx = RNG.integers(0, n_traces, size=n_traces)
        per_seed_delta = {"roc_auc": [], "pr_auc": [], "brier": []}
        for seed in seeds:
            y_all, ps_all, pl_all, groups = per_seed_cache[seed]
            row_idx = np.concatenate([groups[t] for t in boot_t_idx])
            y = y_all[row_idx]
            if len(np.unique(y)) < 2:
                continue
            m_s = metric_set(y, ps_all[row_idx])
            m_l = metric_set(y, pl_all[row_idx])
            for k in per_seed_delta:
                per_seed_delta[k].append(m_l[k] - m_s[k])
        for k in deltas:
            if per_seed_delta[k]:
                deltas[k].append(np.mean(per_seed_delta[k]))
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b+1}/{B}", flush=True)

    print(f"\n=== Paired trace-level bootstrap (B={B}) on LUPI - student delta ===")
    boot_rows = []
    for k, vs in deltas.items():
        a = np.asarray(vs)
        mean = float(a.mean())
        lo, hi = float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
        row = {"metric": k, "delta_mean": mean, "ci_lo_95": lo, "ci_hi_95": hi,
               "crosses_zero": (lo <= 0 <= hi)}
        boot_rows.append(row)
        print(f"  {k:8s}: delta={mean:+.4f}  95%CI=[{lo:+.4f}, {hi:+.4f}]  "
              f"{'(crosses zero)' if lo <= 0 <= hi else '(sig)'}")
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT / "lupi_raida_paired_bootstrap.csv", index=False)

    # --- Base-rate reference row for the paper table ---
    base_row = pd.DataFrame([{
        "config": "base-rate",
        "roc_auc_mean": 0.5, "roc_auc_std": 0.0,
        "pr_auc_mean": base_rate, "pr_auc_std": 0.0,
        "brier_mean": brier_base, "brier_std": 0.0,
        "brier_skill_mean": 0.0,
    }])
    summary_full = pd.concat([summary, base_row], ignore_index=True)
    summary_full.to_csv(OUT / "lupi_raida_multiseed_summary.csv", index=False)

    print(f"\nWrote:")
    print(f"  {OUT / 'lupi_raida_per_seed.csv'}")
    print(f"  {OUT / 'lupi_raida_multiseed_summary.csv'}")
    print(f"  {OUT / 'lupi_raida_paired_bootstrap.csv'}")


if __name__ == "__main__":
    main()
