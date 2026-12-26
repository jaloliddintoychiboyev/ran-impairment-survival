"""Sliding-window feature extraction for Raca.

For each row t in a trace, build a feature vector summarizing the W-second
lookback window [t-W+1, t]: mean, std, min, max of each radio KPI, plus
bitrate statistics, mobility context, and the raw observation at t.

Rows for which the full W-second window is not available are dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .raca_loader import RADIO_FEATURES, CONTEXT_FEATURES


def _rolling_stats(arr: np.ndarray, window: int) -> np.ndarray:
    """(n,) -> (n, 4) with [mean, std, min, max] over the trailing `window` samples.

    Vectorized via pandas .rolling (min_periods=1).
    """
    s = pd.Series(arr)
    roll = s.rolling(window=window, min_periods=1)
    mean = roll.mean().to_numpy(dtype=np.float32)
    std = roll.std(ddof=0).to_numpy(dtype=np.float32)
    mn = roll.min().to_numpy(dtype=np.float32)
    mx = roll.max().to_numpy(dtype=np.float32)
    return np.column_stack([mean, std, mn, mx])


def build_window_features(
    labeled: pd.DataFrame,
    window_s: int,
    horizon_s: int = 5,
    target: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return (X, y, trace_id_array, sample_idx_array, feature_names).

    X: (N, D) float32 feature matrix.
    y: (N,) label (whichever column is passed in `target`, default y_any_{horizon_s}s).
    """
    target = target or f"y_any_{horizon_s}s"
    kpis = RADIO_FEATURES + ["DL_bitrate", "UL_bitrate"]
    piece_X: list[np.ndarray] = []
    piece_y: list[np.ndarray] = []
    piece_tid: list[np.ndarray] = []
    piece_sidx: list[np.ndarray] = []
    feature_names: list[str] | None = None

    for tid, sub in labeled.groupby("trace_id", sort=False):
        sub = sub.reset_index(drop=True)
        n = len(sub)
        if n < window_s:
            continue
        cols: list[np.ndarray] = []
        names: list[str] = []
        for k in kpis:
            arr = sub[k].to_numpy(dtype=float)
            stats = _rolling_stats(arr, window_s)
            cols.append(stats)
            names.extend([f"{k}_mean_{window_s}s", f"{k}_std_{window_s}s", f"{k}_min_{window_s}s", f"{k}_max_{window_s}s"])
        for c in CONTEXT_FEATURES:
            v = sub[c].to_numpy(dtype=float).reshape(-1, 1).astype(np.float32)
            cols.append(v)
            names.append(f"{c}_now")
        # raw instantaneous KPIs at t
        for k in kpis:
            cols.append(sub[k].to_numpy(dtype=float).reshape(-1, 1).astype(np.float32))
            names.append(f"{k}_now")
        X_trace = np.concatenate(cols, axis=1)
        y_trace = sub[target].to_numpy(dtype=np.int64)

        valid = np.arange(window_s - 1, n, dtype=np.int64)
        piece_X.append(X_trace[valid])
        piece_y.append(y_trace[valid])
        piece_tid.append(np.array([tid] * len(valid)))
        piece_sidx.append(valid)
        feature_names = names

    X = np.concatenate(piece_X, axis=0).astype(np.float32)
    y = np.concatenate(piece_y, axis=0)
    tid_arr = np.concatenate(piece_tid, axis=0)
    sidx_arr = np.concatenate(piece_sidx, axis=0)
    # Impute remaining NaNs (e.g. all-NaN rolling windows) with column medians
    col_med = np.nanmedian(X, axis=0)
    nan_mask = np.isnan(X)
    X[nan_mask] = np.take(col_med, np.where(nan_mask)[1])
    return X, y, tid_arr, sidx_arr, feature_names
