"""Five-state event taxonomy and per-sample survival labels for Raca traces.

Taxonomy (per paper §3.4):
    0 Normal                     — LTE AND DL_bitrate >= degrade_threshold
    1 Sustained in-RAT degradation — LTE AND DL_bitrate < degrade_threshold
                                     for >= degrade_duration consecutive seconds
    2 Inter-RAT transition       — NetworkMode in {HSPA+, HSUPA, UMTS, EDGE, GPRS}
    3 Black-out                  — DL_bitrate == 0 for >= blackout_duration seconds
    4 Right-censored             — trace ends before any terminal event

Competing-risks setup: for each row we compute (event_time, event_type) where
event_time is seconds until the first state in {1, 2, 3} occurs from row t, and
event_type is the type of that event (or 4 = censored if trace ends first).

Also produces per-horizon early-warning binary labels for horizons h in {2, 5, 10}:
    y_any_h = 1 if any event of type {1, 2, 3} occurs within (t, t+h]
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


STATE_NORMAL = 0
STATE_DEGRADE = 1
STATE_INTERRAT = 2
STATE_BLACKOUT = 3
STATE_CENSORED = 4

STATE_NAMES = ["Normal", "Sustained-degradation", "Inter-RAT", "Black-out", "Censored"]
NON_LTE_RATS = {"HSPA+", "HSUPA", "UMTS", "EDGE", "GPRS", "HSDPA"}


@dataclass(frozen=True)
class LabelConfig:
    degrade_threshold_kbps: float = 1000.0   # per-operator Q25 of LTE DL_bitrate
    degrade_duration_s: int = 5
    blackout_duration_s: int = 3
    horizons_s: tuple[int, ...] = (2, 5, 10)


def _runs_ge(mask: np.ndarray, min_run: int) -> np.ndarray:
    """Return a boolean array that is True at index i iff mask[i] is True and
    there is a run of at least `min_run` consecutive True values *starting* at i.
    """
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
        run_len = j - i
        if run_len >= min_run:
            out[i : j - min_run + 1] = True
        i = j
    return out


def _per_trace_states(df: pd.DataFrame, cfg: LabelConfig) -> pd.DataFrame:
    """Assign the 5-state label to each row, given a single-trace DataFrame."""
    df = df.copy().reset_index(drop=True)
    is_lte = df["NetworkMode"].to_numpy() == "LTE"
    is_non_lte = df["NetworkMode"].isin(NON_LTE_RATS).to_numpy()
    bitrate = df["DL_bitrate"].to_numpy(dtype=float)

    blackout_mask = (bitrate == 0.0)
    blackout = _runs_ge(blackout_mask, cfg.blackout_duration_s)

    low_bitrate = is_lte & (bitrate < cfg.degrade_threshold_kbps) & ~blackout_mask
    degrade = _runs_ge(low_bitrate, cfg.degrade_duration_s)

    state = np.full(len(df), STATE_NORMAL, dtype=np.int8)
    state[is_lte] = STATE_NORMAL
    state[degrade] = STATE_DEGRADE
    state[is_non_lte] = STATE_INTERRAT
    state[blackout] = STATE_BLACKOUT
    df["state"] = state
    return df


def _per_trace_survival(df: pd.DataFrame, cfg: LabelConfig) -> pd.DataFrame:
    """Add competing-risks fields event_time_s, event_type, and per-horizon flags."""
    n = len(df)
    state = df["state"].to_numpy()
    event_mask = np.isin(state, [STATE_DEGRADE, STATE_INTERRAT, STATE_BLACKOUT])
    event_time = np.full(n, np.iinfo(np.int32).max, dtype=np.int32)
    event_type = np.full(n, STATE_CENSORED, dtype=np.int8)
    next_event_idx = n
    next_event_state = STATE_CENSORED
    for i in range(n - 1, -1, -1):
        if event_mask[i]:
            next_event_idx = i
            next_event_state = int(state[i])
        if next_event_idx < n:
            event_time[i] = next_event_idx - i
            event_type[i] = next_event_state
        else:
            event_time[i] = n - i
            event_type[i] = STATE_CENSORED
    df = df.copy()
    df["event_time_s"] = event_time
    df["event_type"] = event_type
    for h in cfg.horizons_s:
        df[f"y_any_{h}s"] = ((event_time <= h) & (event_type != STATE_CENSORED)).astype(np.int8)
    return df


def label_corpus(corpus: pd.DataFrame, cfg: LabelConfig | None = None) -> pd.DataFrame:
    """Apply state + survival labelling per trace. Input must contain a 'trace_id' column."""
    cfg = cfg or LabelConfig()
    pieces = []
    for _, sub in corpus.groupby("trace_id", sort=False):
        sub2 = _per_trace_states(sub, cfg)
        sub3 = _per_trace_survival(sub2, cfg)
        pieces.append(sub3)
    return pd.concat(pieces, ignore_index=True)
