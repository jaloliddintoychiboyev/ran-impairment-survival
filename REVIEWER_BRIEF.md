# Reviewer Brief — Paper 1

**Title.** *Physics-Bounded Latent Service-Impairment Filtering and Multi-State Inter-RAT Survival in Partially Observed Cellular Networks.*

**Authors.** Jaloliddin To'ychiboyev (NewUU), Abdug'ofur O. Rakhimov (TUIT), Mahmudjon A. Sadikov (TUIT).

**Target venue.** A Q1 cellular-networking or ML-for-networking journal (final choice open — the draft is kept un-trimmed so section budget stays flexible).

**Repository.** `https://github.com/jaloliddintoychiboyev/ran-impairment-survival`
**Overleaf (edit access).** *[paste the Share → Link Sharing → "Read & Edit" URL here]*

---

## 1. What problem does this paper solve?

Mobile-network operators want to warn an end-user before their LTE/5G connection becomes degraded (slow, drops to 3G, or goes dark). All public UE-side datasets record only what the handset sees — RSRP, RSRQ, SNR, throughput — but cell load, scheduler state, and the base-station PRB (resource-block) utilization that actually cause most degradations are *not observable* from the UE. Prior work either (i) throws away ~30 % of real degradations as unclassifiable RAT-fallback events, (ii) uses lagged throughput as a feature and gets physically impossible predictions above the carrier capacity, or (iii) uses binary "incident / no-incident" labels that near-saturate at ROC-AUC $\approx 0.99$ on standard datasets and tell us nothing about *which* kind of failure is coming.

Our paper reframes the problem as (a) a *partial-observability* filtering problem where a latent impairment state $z_t \in (0,1)$ summarizes what the UE can't see, and (b) a *multi-state competing-risks survival* problem over five labeled event types.

## 2. Who have we read (the key references we lean on)

The closest neighbors, and the Q1 surveys we cite as background:

- **Raca 4G (ACM MMSys 2018)** and **Raca 5G (MMSys 2020)** — the dataset we build on (135 real LTE traces plus 83 5G traces).
- **Raida *et al.* (IEEE GLOBECOM 2020)** — the LTE dataset that includes privileged PRB utilization, used to train the LUPI teacher.
- **Basit *et al.* (IEEE MASS 2024)** — the recent "predictability of cellular throughput" paper that motivates our conflicting-sample taxonomy.
- **Brik *et al.* (IEEE Communications Surveys & Tutorials, 2024)** — Q1 survey on Explainable AI in 6G O-RAN.
- **Marantis *et al.* (IEEE TVT 2026)** — DS-RAN-XAP, closest recent prior work on dual-stage anomaly prediction.
- **Vapnik & Vashist (Neural Networks, 2009)** — the LUPI (Learning Using Privileged Information) framework we adapt.
- **Putter *et al.* (Statistics in Medicine, 2007)** — competing-risks tutorial; the statistical frame we borrow.
- **TimeRAN (arXiv:2604.04271)**, **RA-MAT (arXiv:2508.07778)**, **KAC (arXiv:2610.25510)** — three 2025–26 arXiv RAN foundation / anomaly-model baselines included for comparison.

## 3. What this paper contributes

1. A **five-state event taxonomy** (Normal, Sustained-degradation, Inter-RAT, Blackout, Censored) applied to Raca 4G. This keeps the ~30 % of RAT-fallback degradations prior work discards.
2. A **privileged-information variational state-space model** (LUPI VSSM): a teacher that sees PRB utilization during training, distills into a student that at inference uses only UE-observable KPIs.
3. A **3GPP-anchored monotonic capacity envelope** $g_\psi(x_t, z_t)$ that bounds throughput predictions by the TS 38.306 ceiling, so the model cannot output throughput above the carrier's physical limit.
4. **Discrete-time competing-risks and semi-Markov survival heads** for the five-state taxonomy with interval-censored likelihoods.
5. A **predictability-bounds protocol**: on the Raida 2020 track, we measure the ROC gap between a UE-only student random forest and a PRB-oracle random forest ($+0.092$), defining the LUPI opportunity ceiling.
6. **Honest reporting of a LUPI negative result** on Raida 2020 (the vanilla $\mathrm{KL}(q_s\|\mathrm{sg}(q_t))$ distillation only closes $\approx 4\%$ of that $+0.092$ gap), which motivates richer teacher channels as future work.

## 4. What's in the draft right now

| Section | Status |
|---|---|
| §1 Introduction | Complete. Motivates partial observability, confounding, 30 % discarded fallbacks. |
| §2 Related work | Complete. Positions against DS-RAN-XAP, TimeRAN, RA-MAT, Minovski, Cilínio. |
| §3 Problem formulation | Complete. Partial-observability filter + multi-state survival formalism. |
| §4 Methodology | Complete, with §4.1 **system-architecture TikZ figure** showing teacher-student LUPI flow. |
| §5 Experiments | Six populated subsections: (a) 5-state taxonomy baselines on Raca Op A/B, (b) pure-incident (Normal-state-only) binary, (c) per-cause one-vs-rest at H=5 s, (d) 5-fold LUPI VSSM on Raca Op A, (e) predictability bounds on Raida 2020, (f) Raida LUPI transfer (negative result). |
| §6 Conclusion | Complete with two-regime finding + Raida ceiling. |
| References | 15 entries, zero `\TODO` left. |

## 5. Headline results

- **Binary early warning near-saturates:** XGBoost on Raca 4G Op A reaches ROC-AUC $\approx 0.99$ with ECE as low as 0.005 on the unfiltered task.
- **Pure-incident (Normal-only) is the honest early-warning task:** Op A 0.88–0.90 ROC, Op B 0.80–0.85.
- **Per-cause C-index (VSSM, 5-fold Op A):** Sustained-degradation 0.75, Inter-RAT 0.85, Blackout 0.41 ± 0.21 (variance motivates LUPI).
- **Raida 2020 predictability ceiling:** RF student (UE only) 0.622 ± 0.058 vs RF PRB-oracle 0.715 ± 0.045 → $+0.092$ ROC gap.
- **Raida LUPI transfer:** VSSM student 0.569 vs VSSM LUPI 0.573 → $+0.004$ ROC gap closed (≈ 4 %), **honest negative** for the vanilla posterior-matching distillation.

## 6. Where I'd like your eyes

- §3 mathematical formulation — is the partial-observability filter notation clean and consistent?
- §4 methodology — is the LUPI VSSM presentation (teacher-student + monotone envelope + competing-risks) clear enough for a Q1 reader not from the LUPI community?
- §5 results — are the three experiments I ran (baselines, predictability bounds, LUPI transfer) enough for a first submission, or should we add TelecomTS / Raca 5G / Lumos5G tracks before sending out?
- The abstract and §6 conclusion wording — I framed the negative result as a strength (honest ceiling + 4 % recovery → motivation for future richer distillation). Does that read correctly?

The GitHub repo has all the code, CSVs, and training logs needed to reproduce every table.
