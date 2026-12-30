"""Train LUPI VSSM + competing-risks head on Raca 4G Op A, 5-fold trace-grouped.

Reports per-fold:
    - Binary early-warning ROC-AUC/PR-AUC/Brier at horizon H=5s (via CIF sum)
    - Competing-risks C-index per cause (1=degrade, 2=inter-RAT, 3=blackout)
    - Throughput regression MAPE (normalized)

Writes per-fold rows to results/vssm_per_fold.csv and a summary to
results/vssm_summary.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_corpus, trace_grouped_folds, RADIO_FEATURES, CONTEXT_FEATURES
from src.data.labels import label_corpus, LabelConfig
from src.models.trainer import RacaSequenceDataset, TrainerConfig, _VSSMWithHead
from src.models.lupi_vssm import loss_fn
from src.models.survival import _survival_from_hazards

import os
ROOT = Path(os.environ.get("RACA_ROOT", Path(__file__).resolve().parents[1] / "data" / "raca_4g" / "Dataset"))
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

OPERATOR = "A"
HORIZON_REF = 5
SEED = 1
N_SPLITS = 5
EPOCHS = 3
BATCH_SIZE = 64


def _c_index_cause(pred: np.ndarray, time_arr: np.ndarray, cause_arr: np.ndarray, target_cause: int) -> float:
    """One-vs-rest Harrell-style concordance: among pairs where one has the target cause
    and the other doesn't (either different cause or censored at least as long), count
    the fraction where pred of the target-cause subject is higher. Pred should be
    higher = higher risk of target cause."""
    n = len(pred)
    tc_mask = (cause_arr == target_cause)
    other_mask = ~tc_mask
    tc_idx = np.where(tc_mask)[0]
    o_idx = np.where(other_mask)[0]
    if len(tc_idx) == 0 or len(o_idx) == 0:
        return float("nan")
    conc, tie, total = 0, 0, 0
    # Subsample for speed if huge
    rng = np.random.default_rng(0)
    if len(tc_idx) * len(o_idx) > 500_000:
        tc_idx = rng.choice(tc_idx, size=min(1000, len(tc_idx)), replace=False)
        o_idx = rng.choice(o_idx, size=min(1000, len(o_idx)), replace=False)
    for i in tc_idx:
        for j in o_idx:
            total += 1
            if pred[i] > pred[j]:
                conc += 1
            elif pred[i] == pred[j]:
                tie += 1
    return (conc + 0.5 * tie) / max(1, total)


def main(folds_to_run: list[int] | None = None, epochs: int = EPOCHS) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    t0 = time.time()
    corpus, metas = load_corpus(ROOT, operator=OPERATOR)
    q25 = float(corpus[corpus["NetworkMode"] == "LTE"]["DL_bitrate"].quantile(0.25))
    labeled = label_corpus(corpus, LabelConfig(degrade_threshold_kbps=q25))
    print(f"[Op {OPERATOR}] loaded+labeled in {time.time()-t0:.1f}s | rows={len(labeled)}")

    feature_cols = RADIO_FEATURES + CONTEXT_FEATURES + ["DL_bitrate", "UL_bitrate"]
    # standardize per-column on the whole corpus for stable training
    stats = labeled[feature_cols].describe().loc[["mean", "std"]]
    for c in feature_cols:
        mu, sd = stats.loc["mean", c], stats.loc["std", c]
        labeled[c] = (labeled[c].fillna(mu) - mu) / (sd + 1e-6)

    cfg = TrainerConfig(epochs=epochs, batch_size=BATCH_SIZE)
    ds = RacaSequenceDataset(labeled, cfg, feature_cols, target_col=f"y_any_{HORIZON_REF}s")
    print(f"Dataset: {len(ds)} sequences")

    # Build 5-fold trace-grouped CV on sequence level by trace_id
    seq_trace_ids = np.array([s[0] for s in ds.sequences])
    fake = pd.DataFrame({"trace_id": seq_trace_ids, "sample_idx": np.arange(len(ds))})
    folds = list(trace_grouped_folds(fake, n_splits=N_SPLITS, purge_gap_seconds=0, seed=SEED))

    results = []
    for fold_i, (tr, te) in enumerate(folds):
        if folds_to_run is not None and fold_i not in folds_to_run:
            continue
        print(f"\n=== Fold {fold_i}: train={len(tr)} val={len(te)} ===", flush=True)
        train_ds = Subset(ds, tr.tolist())
        val_ds = Subset(ds, te.tolist())

        x_dim = len(feature_cols)
        model = _VSSMWithHead(x_dim=x_dim, cfg=cfg)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        tr_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
        va_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

        for ep in range(cfg.epochs):
            model.train()
            tep = time.time()
            losses = []
            for x, r_prev, r_target, et, ec, obs, y in tr_loader:
                opt.zero_grad()
                out = model(x, r_prev)
                vssm_loss = loss_fn(out, r_target, lupi_weight=cfg.lupi_weight,
                                    kl_weight=cfg.kl_weight, recon_weight=cfg.recon_weight)
                cr_loss = model.cr.loss(out["hazards"], et, ec, obs)
                total = vssm_loss["loss"] + cfg.cr_weight * cr_loss
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                losses.append(total.item())
            print(f"  ep={ep} train_loss={np.mean(losses):.3f} ({time.time()-tep:.1f}s)", flush=True)

        # Evaluate
        model.eval()
        ps_any, ps_c1, ps_c2, ps_c3 = [], [], [], []
        ys, ets, ecs, obss, r_tgt_all, r_pred_all = [], [], [], [], [], []
        with torch.no_grad():
            for x, r_prev, r_target, et, ec, obs, y in va_loader:
                out = model(x, r_prev)
                h = out["hazards"]
                # Aggregate "any event in <=H" = 1 - overall survival(H)
                S = _survival_from_hazards(h)
                any_prob = (1.0 - S[:, HORIZON_REF]).clamp(0, 1)
                ps_any.append(any_prob.cpu().numpy())
                ps_c1.append(model.cr.cumulative_incidence(h, 0, HORIZON_REF).cpu().numpy())
                ps_c2.append(model.cr.cumulative_incidence(h, 1, HORIZON_REF).cpu().numpy())
                ps_c3.append(model.cr.cumulative_incidence(h, 2, HORIZON_REF).cpu().numpy())
                ys.append(y.numpy()); ets.append(et.numpy()); ecs.append(ec.numpy()); obss.append(obs.numpy())
                r_tgt_all.append(r_target[:, -1].numpy())
                r_pred_all.append(out["r_cap"][:, -1].cpu().numpy())
        y = np.concatenate(ys); p = np.concatenate(ps_any)
        ev_time = np.concatenate(ets); ev_cause = np.concatenate(ecs); ev_obs = np.concatenate(obss)
        p_c = [np.concatenate(ps_c1), np.concatenate(ps_c2), np.concatenate(ps_c3)]
        r_t = np.concatenate(r_tgt_all); r_p = np.concatenate(r_pred_all)

        row = {
            "fold": fold_i,
            "roc_auc_any": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
            "pr_auc_any": average_precision_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
            "brier_any": brier_score_loss(y, p.clip(0, 1)),
            "n_val": len(y),
            "r_mae_norm": float(np.mean(np.abs(r_t - r_p))),
        }
        # Per-cause C-index (only on observed rows) — target_cause idx: 1=degrade-->0, 2=interrat-->1, 3=blackout-->2
        obs_mask = ev_obs > 0.5
        for ci, cause_idx in enumerate([0, 1, 2]):
            if obs_mask.sum() > 50:
                c_idx = _c_index_cause(p_c[cause_idx][obs_mask], ev_time[obs_mask], ev_cause[obs_mask], target_cause=cause_idx)
            else:
                c_idx = float("nan")
            row[f"c_index_cause{cause_idx+1}"] = c_idx
        results.append(row)
        print(f"  FOLD {fold_i} RESULT: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "fold"), flush=True)

        # Snapshot after each fold
        pd.DataFrame(results).to_csv(OUT / "vssm_per_fold.csv", index=False)

    df = pd.DataFrame(results)
    print("\n=== Summary ===")
    print(df.to_string(index=False))
    df.mean(numeric_only=True).to_frame().T.to_csv(OUT / "vssm_summary.csv", index=False)
    print(f"\nWrote {OUT/'vssm_per_fold.csv'} and {OUT/'vssm_summary.csv'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="0", help="comma-separated fold indices, or 'all'")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    folds_to_run = None if args.folds == "all" else [int(x) for x in args.folds.split(",")]
    main(folds_to_run=folds_to_run, epochs=args.epochs)
