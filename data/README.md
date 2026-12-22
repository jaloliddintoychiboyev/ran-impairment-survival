# Data Directory

**Never commit raw datasets to this repository.** This file documents how to
obtain each dataset and lists verified SHA-256 checksums.

## Required Datasets

### 1. Raca 4G LTE
- ACM MMSys 2018.
- 135 traces, approximately 174,523 1-second samples.
- Op A (TCP bulk) and Op B (cap-switched TCP and YouTube) must be kept
  separate; never pool them.

### 2. Raca 5G NR
- ACM MMSys 2020.
- 83 files, approximately 188,000 samples.

### 3. Raida GLOBECOM 2020 (Real LTE with PRB Ground Truth)
- 90 hours, over 600,000 samples at 500 ms resolution.
- `pla.csv` and `pla_prb.csv` provide PRB percentages.
- Used as the privileged PRB supervision for the LUPI teacher.

### 4. TelecomTS (Dual-Sided 5G)
- Hugging Face release and GitHub code repository.
- 18 KPIs recorded from both base station and UE at 100 ms resolution.
- Note the documented time-alignment offset between BS and UE streams.

### 5. Lumos5G
- ACM IMC 2020.
- Commercial mmWave 5G NR and LTE throughput traces.

### 6. Basit MASS 2024 (Fine-Grained Predictability Study)
- Over 1,000 km across three U.S. operators.

### 7. ColO-RAN (Emulated O-RAN Scheduler Control)
- IEEE TMC 2022. See https://openrangym.com/datasets/colosseum-coloran-dataset

### 8. Live PM Dataset_01 (Zenodo 17815388)
- CC BY 4.0, 25 BS LTE 2100 MHz and NR 1800 MHz, 15-minute timestamps.

## Layout After Local Preparation

```
data/
├── raw/                 # downloaded source bundles (gitignored)
├── processed/           # cleaned, split parquet files (gitignored)
└── manifests/           # YAML manifests with SHA-256 for every file
```

## Integrity Policy

Every parquet or CSV file we use must appear in a manifest with its
SHA-256 digest. The training entry point refuses to load any file whose
digest does not match.
