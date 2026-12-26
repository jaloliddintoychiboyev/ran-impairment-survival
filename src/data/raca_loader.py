"""Raca 4G LTE loader (Beyond Throughput, ACM MMSys 2018).

Loads the 135 CSV traces from the Zenodo release, tags each with operator and
mobility class, and provides trace-grouped K-fold splits with a purge gap to
prevent temporal leakage between folds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


RACA_COLUMNS = [
    "Timestamp", "Longitude", "Latitude", "Speed", "Operatorname", "CellID",
    "NetworkMode", "RSRP", "RSRQ", "SNR", "CQI", "RSSI", "DL_bitrate",
    "UL_bitrate", "State", "NRxRSRP", "NRxRSRQ",
    "ServingCell_Lon", "ServingCell_Lat", "ServingCell_Distance",
]
RADIO_FEATURES = ["RSRP", "RSRQ", "SNR", "CQI", "RSSI", "NRxRSRP", "NRxRSRQ"]
CONTEXT_FEATURES = ["Speed", "ServingCell_Distance"]
MOBILITY_CLASSES = ("bus", "car", "pedestrian", "static", "train")
_FILENAME_RE = re.compile(r"^([AB])_(\d{4}\.\d{2}\.\d{2}_\d{2}\.\d{2}\.\d{2})\.csv$")


@dataclass(frozen=True)
class TraceMeta:
    trace_id: str
    operator: str
    mobility: str
    path: Path
    n_samples: int


def _parse_filename(path: Path) -> tuple[str, str]:
    m = _FILENAME_RE.match(path.name)
    if m is None:
        raise ValueError(f"Unexpected Raca filename: {path.name}")
    return m.group(1), m.group(2)


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for col in RADIO_FEATURES + CONTEXT_FEATURES + ["DL_bitrate", "UL_bitrate"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def scan_traces(root: Path) -> list[TraceMeta]:
    """Walk the Dataset/{mobility}/ tree; return one TraceMeta per CSV."""
    root = Path(root)
    traces: list[TraceMeta] = []
    for mobility in MOBILITY_CLASSES:
        mob_dir = root / mobility
        if not mob_dir.exists():
            continue
        for csv in sorted(mob_dir.glob("*.csv")):
            operator, stamp = _parse_filename(csv)
            trace_id = f"{operator}_{mobility}_{stamp}"
            n = sum(1 for _ in csv.open("r", encoding="utf-8")) - 1
            traces.append(TraceMeta(trace_id, operator, mobility, csv, n))
    return traces


def load_trace(meta: TraceMeta) -> pd.DataFrame:
    df = pd.read_csv(meta.path, na_values=["-", ""])
    missing = set(RACA_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{meta.path.name} missing columns: {missing}")
    df = _coerce_numeric(df)
    df["trace_id"] = meta.trace_id
    df["operator"] = meta.operator
    df["mobility"] = meta.mobility
    df["sample_idx"] = np.arange(len(df))
    return df


def load_corpus(
    root: Path,
    operator: str | None = None,
    exclude_non_lte: bool = False,
) -> tuple[pd.DataFrame, list[TraceMeta]]:
    """Load the full corpus (or a per-operator subset) as one DataFrame.

    Per the Raca README, operator A (TCP bulk) and operator B (cap-switched)
    must be kept separate; pass operator="A" or "B" to enforce that.
    """
    metas = scan_traces(root)
    if operator is not None:
        metas = [m for m in metas if m.operator == operator]
    frames = [load_trace(m) for m in metas]
    corpus = pd.concat(frames, ignore_index=True)
    if exclude_non_lte:
        corpus = corpus[corpus["NetworkMode"] == "LTE"].reset_index(drop=True)
    return corpus, metas


def trace_grouped_folds(
    corpus: pd.DataFrame,
    n_splits: int = 5,
    purge_gap_seconds: int = 20,
    seed: int = 1,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """K-fold with traces as the grouping unit (never split one trace across folds).

    The purge gap drops the first `purge_gap_seconds` rows of each test trace
    from the training fold if any of its earlier samples accidentally ended up
    there (defensive; by construction grouping already prevents this, but the
    gap also protects against any later within-trace splitting).
    """
    rng = np.random.default_rng(seed)
    trace_ids = corpus["trace_id"].to_numpy()
    unique_traces = np.array(sorted(corpus["trace_id"].unique()))
    rng.shuffle(unique_traces)
    group_lookup = {tid: i for i, tid in enumerate(unique_traces)}
    groups = np.array([group_lookup[t] for t in trace_ids])
    gkf = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in gkf.split(np.zeros(len(corpus)), groups=groups):
        test_traces = set(trace_ids[test_idx])
        if purge_gap_seconds > 0:
            keep = np.ones(len(train_idx), dtype=bool)
            for i, row in enumerate(train_idx):
                if trace_ids[row] in test_traces and corpus["sample_idx"].iloc[row] < purge_gap_seconds:
                    keep[i] = False
            train_idx = train_idx[keep]
        yield train_idx, test_idx


def summarize(metas: list[TraceMeta]) -> pd.DataFrame:
    rows = [
        {"operator": m.operator, "mobility": m.mobility, "n_samples": m.n_samples}
        for m in metas
    ]
    summary = pd.DataFrame(rows)
    return summary.groupby(["operator", "mobility"]).agg(
        traces=("n_samples", "count"), samples=("n_samples", "sum"),
    ).reset_index()
