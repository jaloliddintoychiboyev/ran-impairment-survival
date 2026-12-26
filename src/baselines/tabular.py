"""Tabular baselines for the early-warning task.

Trains Logistic Regression, Random Forest, and XGBoost with 5-fold trace-grouped
CV and reports: ROC-AUC, PR-AUC, Brier, ECE (10-bin equal-width), precision,
recall, F1 at the 0.5 threshold, for each horizon h in {2, 5, 10}.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False


def _ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error over equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        acc = y_true[mask].mean()
        conf = p[mask].mean()
        ece += (mask.sum() / len(p)) * abs(acc - conf)
    return ece


def _snr_rule_baseline(X: np.ndarray, feature_names: list[str], threshold: float = -5.0) -> np.ndarray:
    """Fixed SNR threshold rule from legacy baselines: predict event if SNR_now < threshold."""
    snr_idx = feature_names.index("SNR_now")
    snr = X[:, snr_idx]
    return (snr < threshold).astype(np.float32)


@dataclass
class FoldResult:
    model: str
    fold: int
    horizon: int
    window: int
    roc_auc: float
    pr_auc: float
    brier: float
    ece: float
    precision: float
    recall: float
    f1: float


def _metrics(y: np.ndarray, p: np.ndarray, p_hard: np.ndarray | None = None) -> dict[str, float]:
    if p_hard is None:
        p_hard = (p >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "ece": _ece(y, p),
        "precision": precision_score(y, p_hard, zero_division=0),
        "recall": recall_score(y, p_hard, zero_division=0),
        "f1": f1_score(y, p_hard, zero_division=0),
    }


def _make_models(seed: int = 1) -> dict[str, Callable[[], object]]:
    models: dict[str, Callable[[], object]] = {
        "LR":  lambda: Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, random_state=seed))]),
        "RF":  lambda: RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=50, n_jobs=-1, random_state=seed),
    }
    if HAVE_XGB:
        models["XGB"] = lambda: xgb.XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", random_state=seed, n_jobs=-1,
            eval_metric="logloss",
        )
    return models


def train_all(
    X: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
    window: int, horizon: int, feature_names: list[str], seed: int = 1,
) -> list[FoldResult]:
    """Train each model on each fold; return per-fold metrics."""
    results: list[FoldResult] = []
    base_rate = y.mean()
    for fold_i, (tr, te) in enumerate(folds):
        Xtr, ytr = X[tr], y[tr]
        Xte, yte = X[te], y[te]

        # SNR-rule baseline (no training)
        p_hard = _snr_rule_baseline(Xte, feature_names)
        m = _metrics(yte, p_hard, (p_hard >= 0.5).astype(int))
        results.append(FoldResult("SNR-rule", fold_i, horizon, window, **m))

        for name, factory in _make_models(seed).items():
            t0 = time.time()
            model = factory()
            model.fit(Xtr, ytr)
            p = model.predict_proba(Xte)[:, 1]
            m = _metrics(yte, p)
            results.append(FoldResult(name, fold_i, horizon, window, **m))
            print(f"    [W={window} H={horizon} fold={fold_i} {name}] ROC-AUC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f} Brier={m['brier']:.3f} ECE={m['ece']:.3f} F1={m['f1']:.3f} ({time.time()-t0:.1f}s)")
    return results


def summarize(results: list[FoldResult]) -> pd.DataFrame:
    df = pd.DataFrame([r.__dict__ for r in results])
    agg = df.groupby(["model", "window", "horizon"]).agg(
        ROC_AUC=("roc_auc", "mean"), ROC_AUC_std=("roc_auc", "std"),
        PR_AUC=("pr_auc", "mean"), PR_AUC_std=("pr_auc", "std"),
        Brier=("brier", "mean"), Brier_std=("brier", "std"),
        ECE=("ece", "mean"), ECE_std=("ece", "std"),
        Precision=("precision", "mean"), Recall=("recall", "mean"), F1=("f1", "mean"),
    ).reset_index()
    return agg
