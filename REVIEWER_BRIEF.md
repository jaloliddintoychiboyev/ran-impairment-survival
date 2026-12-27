# Paper 1 — Project Overview

**Title.** *Physics-Bounded Latent Service-Impairment Filtering and Multi-State Inter-RAT Survival in Partially Observed Cellular Networks.*

**Authors.** Jaloliddin To'ychiboyev (NewUU), Abdug'ofur O. Rakhimov (TUIT), Mahmudjon A. Sadikov (TUIT).

**Repository.** `https://github.com/jaloliddintoychiboyev/ran-impairment-survival`

---

## 1. What problem does this paper solve?

Mobile-network operators want to warn an end-user before their LTE/5G connection becomes degraded (slow, drops to 3G, or goes dark). All public UE-side datasets record only what the handset sees — RSRP, RSRQ, SNR, throughput — but cell load, scheduler state, and the base-station PRB (resource-block) utilization that actually cause most degradations are *not observable* from the UE. Prior work either (i) throws away ~30 % of real degradations as unclassifiable RAT-fallback events, (ii) uses lagged throughput as a feature and gets physically impossible predictions above the carrier capacity, or (iii) uses binary "incident / no-incident" labels that near-saturate at ROC-AUC $\approx 0.99$ on standard datasets and tell us nothing about *which* kind of failure is coming.

**Who established these problem statements, with venue rank:**

- **Brik et al., IEEE Communications Surveys & Tutorials, 2024 (Q1, IF 35.6)** — the recent Q1 survey on Explainable AI in 6G O-RAN. We take from it the taxonomy of RIC-side ML interpretability gaps and the list of unresolved problems it closes with.
- **Basit et al., IEEE MASS 2024** — the 1000 km U.S. drive-test paper that *formalized* the "conflicting samples" problem in fine-grained throughput prediction. Our pure-incident / per-cause split (§5) is a direct response.
- **Minovski et al., IEEE Transactions on Mobile Computing, 2021 (Q1, IF 7.9)** — proactive QoE prediction with tabular ensembles; the paper we position against as "binary early warning saturated".

This paper reframes the problem as (a) a *partial-observability* filtering problem where a latent impairment state $z_t \in (0,1)$ summarizes what the UE can't see, and (b) a *multi-state competing-risks survival* problem over five labeled event types.

## 2. Key references — role in the paper

Format: **[role] Reference (venue, rank).** — what we take from it.

### Problem statement and surveys

- **[Q1 survey]** Brik et al., IEEE Communications Surveys & Tutorials, 2024. — Problem taxonomy for RIC-side ML in 6G O-RAN.
- **[Q1 journal]** Minovski et al., IEEE Transactions on Mobile Computing, 2021. — Prior binary-early-warning baseline; we show it saturates.

### Datasets we use

- **[Dataset]** Raca et al., ACM MMSys 2018. — Raca 4G: 135 LTE traces, our primary track.
- **[Dataset]** Raca et al., ACM MMSys 2020. — Raca 5G: 83 files; reserved for pending extension.
- **[Dataset]** Raida, Svoboda, Rupp, IEEE GLOBECOM 2020. — Only public LTE dataset with privileged PRB utilization. Used to train the LUPI teacher and establish the predictability ceiling.
- **[Dataset]** Narayanan et al. (Lumos5G), ACM IMC 2020. — mmWave 5G throughput; reserved for pending extension.
- **[Dataset]** Basit et al., IEEE MASS 2024. — Longitudinal drive test; the "predictability" protocol anchors our pure-incident setup.

### Methodological scaffolding

- **[Framework we adapt]** Vapnik & Vashist, Neural Networks, 2009 (Q1 journal). — The original Learning Using Privileged Information (LUPI) framework. Our LUPI VSSM is a variational generalization.
- **[Statistical frame]** Putter, Fiocco, Geskus, Statistics in Medicine, 2007 (Q1 journal). — Competing-risks and multi-state models. We borrow the interval-censored likelihood directly.
- **[Standard]** 3GPP TS 38.306. — The carrier-capacity ceiling that bounds our monotone envelope $g_\psi$.

### Closest recent competitors

- **[Closest prior]** Marantis et al., IEEE Transactions on Vehicular Technology, 2026 (Q1 journal, IF 6.1) — DS-RAN-XAP: dual-stage explainable anomaly prediction. Our LUPI VSSM is the closest architectural competitor and we cite them as the main benchmark.
- **[Baseline]** Panitsas & Tassiulas, arXiv 2604.04271 (2026) — TimeRAN RAN foundation model.
- **[Baseline]** Rezazadeh et al., arXiv 2508.07778 (2025) — RA-MAT reservoir-augmented masked-autoencoding transformer.
- **[Baseline]** Salavati et al., arXiv 2610.25510 (2026) — KAC multimodal anomaly detection.
- **[Testbed]** Polese et al., IEEE Transactions on Mobile Computing, 2022 (Q1) — ColO-RAN; the testbed for pending extensions.
- **[Related baseline]** Cilínio et al., IEEE VTC-Spring 2022 — low-throughput diagnosis with gradient boosting + TreeSHAP; cited as prior boosting baseline.

## 3. Contributions — with the paper each one builds on / improves over

| # | Contribution | Builds on | Improves over |
|---|---|---|---|
| 1 | **Five-state event taxonomy** (Normal, Sustained-degradation, Inter-RAT, Blackout, Censored) applied to Raca 4G | Raca 2018 raw labels | Minovski 2021 binary task, which discards ~30 % of real fallbacks |
| 2 | **LUPI Variational State-Space Model** (teacher with PRB, student without) | Vapnik & Vashist 2009 (LUPI) | Marantis 2026 (DS-RAN-XAP) which has no privileged channel |
| 3 | **3GPP-anchored monotonic capacity envelope** $g_\psi$ | 3GPP TS 38.306 ceiling | Prior work that outputs unbounded regression and can overshoot carrier capacity |
| 4 | **Competing-risks + semi-Markov survival heads** | Putter 2007 competing-risks tutorial | Binary-horizon predictors with no cause attribution |
| 5 | **Predictability-bounds protocol on Raida 2020** (RF student vs PRB-oracle RF) | Raida 2020 dataset structure | No prior work has quantified the PRB-oracle ceiling on public data |
| 6 | **Honest LUPI negative result**: vanilla $\mathrm{KL}(q_s\|\mathrm{sg}(q_t))$ distillation closes only $\approx 4\%$ of the $+0.092$ ROC gap | Our own Raida bounds (contribution 5) | Papers that report positive distillation results without a ceiling to measure them against |

## 4. Draft state

| Section | Status |
|---|---|
| §1 Introduction | Complete. Motivates partial observability, confounding, 30 % discarded fallbacks. |
| §2 Related work | Complete. Positions against DS-RAN-XAP, TimeRAN, RA-MAT, Minovski, Cilínio. |
| §3 Problem formulation | Complete. Partial-observability filter + multi-state survival formalism. |
| §4 Methodology | Complete, with §4.1 system-architecture TikZ figure showing teacher-student LUPI flow. |
| §5 Experiments | Six populated subsections: (a) 5-state taxonomy baselines on Raca Op A/B, (b) pure-incident (Normal-state-only) binary, (c) per-cause one-vs-rest at H=5 s, (d) 5-fold LUPI VSSM on Raca Op A, (e) predictability bounds on Raida 2020, (f) Raida LUPI transfer (negative result). |
| §6 Conclusion | Complete with two-regime finding + Raida ceiling. |
| References | 15 entries, zero `\TODO` left. |

## 5. Headline results

- **Binary early warning near-saturates:** XGBoost on Raca 4G Op A reaches ROC-AUC $\approx 0.99$ with ECE as low as 0.005 on the unfiltered task.
- **Pure-incident (Normal-only) is the honest early-warning task:** Op A 0.88–0.90 ROC, Op B 0.80–0.85.
- **Per-cause C-index (VSSM, 5-fold Op A):** Sustained-degradation 0.75, Inter-RAT 0.85, Blackout 0.41 ± 0.21.
- **Raida 2020 predictability ceiling:** RF student (UE only) 0.622 ± 0.058 vs RF PRB-oracle 0.715 ± 0.045 → $+0.092$ ROC gap.
- **Raida LUPI transfer:** VSSM student 0.569 vs VSSM LUPI 0.573 → $+0.004$ ROC gap closed (≈ 4 %), honest negative for the vanilla posterior-matching distillation.

The repository contains all code, CSVs, and training logs needed to reproduce every table.
