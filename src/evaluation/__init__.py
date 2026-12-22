"""Metrics for RAN Impairment Survival.

Required metrics:
- PR-AUC, ROC-AUC with 95 percent trace-cluster bootstrap confidence
- Brier score and expected calibration error (ECE)
- ARE95 and PARE10 (Basit et al., IEEE MASS 2024)
- Lead time at False Alarm Rate at most 1 percent and 5 percent
- Negative flip rate
- Faithfulness of SHAP attributions against PRB ground truth (when available)
"""
