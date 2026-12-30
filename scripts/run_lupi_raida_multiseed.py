"""Multi-seed LUPI vs student-only on Raida 2020 with paired per-sequence predictions.

For each of 10 seeds, run student-only and LUPI on the same 5-fold split with
the same init seed (so the two configs see identical init + minibatch order,
giving a paired comparison). For each sequence in the test fold, save:
    (seed, fold, trace_id, seq_start, config, pred, label)

That raw prediction table is enough for any after-the-fact statistic — ROC/PR/
Brier, paired bootstrap, reliability plots, lead-time curves — without any
retraining.

Follows reviewer D2 (need >=10 seeds + paired intervals) and D9 (need
trace-level bootstrap, base rates, Brier skill).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.raida_loader import load_pla, label_congestion, UE_OBSERVABLE
from src.data import trace_grouped_folds
from src.models.lupi_vssm import LUPIVariationalStateSpaceModel, loss_fn
from src.models.survival import CompetingRisksHead, _survival_from_hazards

# Import RaidaDataset and _Model from the single-seed driver to keep behavior identical
from run_lupi_raida import (
    RaidaDataset, _Model,
    SEQ_LEN, STRIDE, HORIZON_LABEL, MAX_HORIZON,
    N_SPLITS, EPOCHS, BATCH_SIZE, Z_DIM, HIDDEN,
)

ROOT = Path(os.environ.get("RAIDA_ROOT", Path(__file__).resolve().parents[1] / "data" / "raida_2020"))
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

SEEDS = list(range(1, 11))  # 10 seeds per reviewer D2


def set_all_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.use_deterministic_algorithms(False)  # GRU cudnn would otherwise fail


def _train_and_predict(ds: RaidaDataset, folds_fn, use_privileged: bool,
                       lupi_weight: float, seed: int) -> list[dict]:
    feature_cols = UE_OBSERVABLE
    tid_arr = np.array([s[0] for s in ds.seqs])
    rows: list[dict] = []

    for fi, (tr, te) in enumerate(folds_fn(tid_arr)):
        set_all_seeds(seed * 1000 + fi)  # per-fold seed, deterministic per (seed, fold)
        model = _Model(x_dim=len(feature_cols), u_dim=1 if use_privileged else 0)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        tr_loader = DataLoader(Subset(ds, tr.tolist()), batch_size=BATCH_SIZE,
                               shuffle=True, generator=torch.Generator().manual_seed(seed * 1000 + fi))
        va_loader = DataLoader(Subset(ds, te.tolist()), batch_size=BATCH_SIZE, shuffle=False)

        for ep in range(EPOCHS):
            model.train()
            losses = []
            for batch in tr_loader:
                if use_privileged:
                    x, r_prev, r_tgt, y, et, obs, u = batch
                else:
                    x, r_prev, r_tgt, y, et, obs, _ = batch
                    u = None
                opt.zero_grad()
                out = model(x, r_prev, u=u)
                vssm_loss = loss_fn(out, r_tgt, lupi_weight=lupi_weight,
                                    kl_weight=0.1, recon_weight=0.5)
                cr_loss = model.cr.loss(out["hazards"], et, torch.zeros_like(et), obs)
                total = vssm_loss["loss"] + cr_loss
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                losses.append(total.item())
            if ep == EPOCHS - 1:
                print(f"    seed={seed} fold={fi} ({'LUPI' if use_privileged else 'student'}) "
                      f"final_loss={np.mean(losses):.3f}", flush=True)

        model.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(va_loader):
                if use_privileged:
                    x, r_prev, r_tgt, y, et, obs, u = batch
                else:
                    x, r_prev, r_tgt, y, et, obs, _ = batch
                    u = None
                out = model(x, r_prev, u=u)
                S = _survival_from_hazards(out["hazards"])
                p = (1.0 - S[:, 10]).clamp(0, 1).cpu().numpy()
                y_np = y.numpy()

                offset = batch_idx * BATCH_SIZE
                for j in range(len(p)):
                    seq_global_idx = int(te[offset + j])
                    tid, s_start, _ = ds.seqs[seq_global_idx]
                    rows.append({
                        "seed": seed,
                        "fold": fi,
                        "config": "LUPI" if use_privileged else "student",
                        "trace_id": tid,
                        "seq_start": s_start,
                        "pred": float(p[j]),
                        "label": int(y_np[j]),
                    })
    return rows


def main():
    t0 = time.time()
    df = load_pla(ROOT, n_pseudo_traces=30)
    labeled = label_congestion(df)
    print(f"Loaded + labeled in {time.time() - t0:.1f}s")
    print(f"  rows={len(labeled)}, pseudo-traces={labeled['trace_id'].nunique()}, "
          f"pos@h10={labeled['y_cong_h10'].mean():.4f}")

    ds_student = RaidaDataset(labeled, UE_OBSERVABLE, use_privileged=False)
    ds_lupi = RaidaDataset(labeled, UE_OBSERVABLE, use_privileged=True)
    print(f"  dataset sequences: student={len(ds_student)}, LUPI={len(ds_lupi)}")

    def folds_from_seqs(tid_arr, split_seed: int):
        fake = pd.DataFrame({"trace_id": tid_arr, "sample_idx": np.arange(len(tid_arr))})
        return trace_grouped_folds(fake, n_splits=N_SPLITS, purge_gap_seconds=0, seed=split_seed)

    csv_path = OUT / "lupi_raida_predictions.csv"
    all_rows: list[dict] = []
    done_seeds: set[int] = set()
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        # Count a seed as done only if BOTH configs are present for it
        for sd in prev["seed"].unique():
            sub = prev[prev["seed"] == sd]
            if {"student", "LUPI"}.issubset(set(sub["config"].unique())):
                done_seeds.add(int(sd))
        all_rows = prev[prev["seed"].isin(done_seeds)].to_dict("records")
        print(f"  resume: {len(done_seeds)} seed(s) already complete: {sorted(done_seeds)}")

    for si, seed in enumerate(SEEDS):
        if seed in done_seeds:
            print(f"\n=== Seed {seed} ({si + 1}/{len(SEEDS)}) SKIPPED (already in CSV) ===")
            continue
        print(f"\n=== Seed {seed} ({si + 1}/{len(SEEDS)}) elapsed={time.time() - t0:.0f}s ===")
        folds = lambda tid_arr: folds_from_seqs(tid_arr, split_seed=seed)
        all_rows.extend(_train_and_predict(ds_student, folds, use_privileged=False,
                                            lupi_weight=0.0, seed=seed))
        all_rows.extend(_train_and_predict(ds_lupi, folds, use_privileged=True,
                                            lupi_weight=0.5, seed=seed))

        # Checkpoint after every seed in case the run is interrupted
        pd.DataFrame(all_rows).to_csv(csv_path, index=False)
        print(f"  checkpointed {len(all_rows)} rows to lupi_raida_predictions.csv")

    print(f"\nTotal elapsed: {(time.time() - t0) / 60:.1f} min")
    print(f"Wrote {OUT / 'lupi_raida_predictions.csv'} ({len(all_rows)} rows)")
    print("\nNext: run scripts/bootstrap_lupi_raida.py for paired CI and base-rate skill.")


if __name__ == "__main__":
    main()
