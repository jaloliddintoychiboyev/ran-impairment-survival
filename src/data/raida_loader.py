"""Raida 2020 LTE PLA/PRB loader (TU Wien, GLOBECOM 2020).

Reads the aggregate PLA stream (pla.csv) from the Raida indoor-office dataset:
    columns: timestamp, sample_duration_ms, prb_utilization_perc, tbs_avg_bits, tbs_max_bits

For LUPI, we treat `prb_utilization_perc / 100` as the privileged channel u_t
(available at training time only), and `(tbs_avg_bits, tbs_max_bits,
sample_duration_ms)` as the UE-observable x_t (the deployable student sees
only these).

The continuous ~90h recording is sliced into pseudo-traces by fixed time
gaps (sample_duration_ms > 3 s marks a break).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


UE_OBSERVABLE = ["tbs_avg_bits", "tbs_max_bits", "sample_duration_ms"]
PRIVILEGED = ["prb_utilization_perc"]


@dataclass(frozen=True)
class RaidaConfig:
    congestion_threshold_perc: float = 95.0       # PRB utilization threshold
    congestion_duration_steps: int = 10           # consecutive samples (~5 s at 500 ms)
    gap_break_ms: int = 3000                      # sample gaps larger than this start a new pseudo-trace
    horizons_steps: tuple[int, ...] = (4, 10, 20)  # ~2, 5, 10 seconds at 500 ms


def load_pla(root: Path, n_pseudo_traces: int = 30) -> pd.DataFrame:
    """Load pla.csv and chunk the continuous stream into N equal-sized pseudo-traces
    (the raw file has no real gaps so trace-grouped CV would otherwise be impossible)."""
    df = pd.read_csv(Path(root) / "pla.csv")
    df = df.sort_values("timestamp").reset_index(drop=True)
    chunk = len(df) // n_pseudo_traces + 1
    trace_idx = (np.arange(len(df)) // chunk)
    df["trace_id"] = ["raida_" + str(i) for i in trace_idx]
    return df


def _runs_ge(mask: np.ndarray, min_run: int) -> np.ndarray:
    """True at index i iff mask[i] True and a run of >= min_run consecutive True
    values starts at i."""
    n = len(mask)
    out = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        if j - i >= min_run:
            out[i : j - min_run + 1] = True
        i = j
    return out


def label_congestion(df: pd.DataFrame, cfg: RaidaConfig | None = None) -> pd.DataFrame:
    """Add per-row `congestion_state` (1 iff at start of a >=duration run above
    threshold) and per-horizon early-warning labels `y_cong_h<steps>`."""
    cfg = cfg or RaidaConfig()
    pieces = []
    for tid, sub in df.groupby("trace_id", sort=False):
        sub = sub.reset_index(drop=True).copy()
        above = sub["prb_utilization_perc"].to_numpy() >= cfg.congestion_threshold_perc
        onset = _runs_ge(above, cfg.congestion_duration_steps)
        sub["congestion_state"] = onset.astype(np.int8)
        # time-to-next-onset per row (steps)
        n = len(sub)
        next_onset = n
        time_to = np.full(n, np.iinfo(np.int32).max, dtype=np.int32)
        for i in range(n - 1, -1, -1):
            if onset[i]:
                next_onset = i
            time_to[i] = next_onset - i if next_onset < n else n - i
        sub["steps_to_congestion"] = time_to
        sub["censored"] = (time_to == n - np.arange(n)).astype(np.int8)
        for h in cfg.horizons_steps:
            sub[f"y_cong_h{h}"] = ((time_to > 0) & (time_to <= h) & (~sub["censored"].astype(bool))).astype(np.int8)
        pieces.append(sub)
    return pd.concat(pieces, ignore_index=True)


def summarize(df: pd.DataFrame, cfg: RaidaConfig | None = None) -> None:
    cfg = cfg or RaidaConfig()
    print(f"Rows: {len(df):,}   Traces: {df['trace_id'].nunique()}")
    print(f"PRB util: mean={df['prb_utilization_perc'].mean():.1f}%  "
          f"P95={df['prb_utilization_perc'].quantile(0.95):.1f}%  "
          f"P99={df['prb_utilization_perc'].quantile(0.99):.1f}%")
    print(f"Congestion-onset rows: {df['congestion_state'].sum()} ({100*df['congestion_state'].mean():.2f}%)")
    for h in cfg.horizons_steps:
        print(f"  y_cong_h{h}: positive rate {100*df[f'y_cong_h{h}'].mean():.2f}%")
    print(f"Censored rows: {100*df['censored'].mean():.2f}%")
