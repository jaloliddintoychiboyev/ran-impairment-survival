"""Compute summary from existing raida_bounds_per_fold.csv."""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"
df = pd.read_csv(OUT / "raida_bounds_per_fold.csv")
summary = df.groupby("config").agg(
    ROC_AUC=("roc_auc", "mean"), ROC_AUC_std=("roc_auc", "std"),
    PR_AUC=("pr_auc", "mean"), PR_AUC_std=("pr_auc", "std"),
    Brier=("brier", "mean"), ECE=("ece", "mean"),
).reset_index()
summary.to_csv(OUT / "raida_bounds_summary.csv", index=False)
print(summary.to_string(index=False))

gap_roc = (summary.loc[summary["config"] == "PRB-oracle (UE + PRB)", "ROC_AUC"].values[0]
           - summary.loc[summary["config"] == "Student (UE only)", "ROC_AUC"].values[0])
gap_pr = (summary.loc[summary["config"] == "PRB-oracle (UE + PRB)", "PR_AUC"].values[0]
          - summary.loc[summary["config"] == "Student (UE only)", "PR_AUC"].values[0])
print(f"\nLUPI opportunity gap: dROC-AUC = {gap_roc:+.3f},  dPR-AUC = {gap_pr:+.3f}")
