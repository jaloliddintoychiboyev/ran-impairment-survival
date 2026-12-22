# RAN Impairment Survival

**Paper:** _Physics-Bounded Latent Service-Impairment Filtering and Multi-State Inter-RAT Survival in Partially Observed Cellular Networks_

Parallel project of the two-paper portfolio.
Authors: Jaloliddin Toychiboyev (New Uzbekistan University, MSc AI & ML) and
Mahmudjon A. Sadikov (TUIT), with faculty supervision.

> This repository inherits and extends the original XAI-KPI-degradation draft
> that was first developed in `github.com/jaloliddintoychiboyev/xai-kpi-degradation`.
> The legacy draft lives on the branch `v0-legacy-raca-draft` of that
> repository. This repository re-opens it as a full scientific paper with a
> latent state-space model and multi-state survival dynamics.

## Scientific Contribution (In One Paragraph)

User-equipment (UE) side cellular KPIs omit base-station scheduling state and
cell load, which forces tabular predictors to lean on lagged throughput
features and causes filtering to discard roughly 30% of RAT-fallback
degradations. We formulate degradation early warning as a partial-observability
and multi-state survival problem. First, we establish empirical predictability
limits and conflicting-sequence diagnostics across horizons, radio bins, and
traffic-protocol regimes. Second, we introduce a teacher-student Learning
Using Privileged Information (LUPI) variational state-space model that
estimates a composite latent network-service impairment state in (0, 1),
regularized by a 3GPP TS 38.306 anchored monotonic soft capacity envelope.
Third, we model sustained in-RAT degradation, inter-RAT transitions, and
zero-throughput black-outs under 1-second interval censoring using both
discrete-time competing-risks and multi-state semi-Markov likelihoods.

## Target Venues (In Order of Preference)

1. _IEEE Transactions on Network and Service Management_ (TNSM)
2. _IEEE Transactions on Mobile Computing_ (TMC)
3. _IEEE Transactions on Cognitive Communications and Networking_ (TCCN)
4. _Computer Networks_ (Elsevier)

### Optional Short-Form Alternative: ICICV-2027

As a lower-stakes first publication, a 6-10 page version of this paper can
be formatted for ICICV-2027 (Springer LNCS proceedings, Scopus indexed).
Deadline: 15 January 2027. If this is your chosen route, switch
`paper/main.tex` to the Springer LNCS template and trim Sections 4 and 5 to
their essentials.

## Repository Layout

```
.
├── paper/
│   ├── main.tex           # IEEEtran journal template entry point
│   ├── references.bib
│   ├── sections/
│   └── figures/
├── src/
│   ├── models/            # LUPI variational state-space, survival heads
│   ├── baselines/         # tuned tabular, deep sequence, foundation models
│   ├── data/              # Raca 4G/5G, Raida GLOBECOM 2020, TelecomTS, Lumos5G, Basit MASS 2024
│   └── evaluation/        # predictability, PR-AUC, calibration, lead time
├── configs/
├── scripts/
├── data/README.md
├── tests/
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Protocol

```bash
python scripts/train.py --config configs/default.yaml --seed 1
python scripts/evaluate.py --config configs/default.yaml --seed 1
```

All experimental numbers in `paper/main.tex` are currently placeholder
(`[PENDING RUN]`). No number is added until it is produced by the pipeline
on a published dataset release.

## Ethics and Data Handling

This repository uses only publicly released datasets. No operator-internal
or employer data is included.
