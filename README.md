# EnzyKAN

**Authors:** Sanjay R, B. Rajendra
**Affiliation:** School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, India
**Repository:** https://github.com/sanjuz-cas/ENZYKAN

Reproducibility package for *EnzyKAN: Protein Language Model Embeddings and
Kolmogorov–Arnold Network Variants for Enzyme Commission Classification, with
a Proposed Electron-Transfer Physics Feature Framework*.

This repo contains every script, result file, and the manuscript itself, so
that every number reported in the paper can be reproduced or audited.

## Dataset

All experiments use the public **CLEAN benchmark** dataset:

> Yu T, Cui H, Li JC, et al. Enzyme function prediction using contrastive
> learning. *Science*. 2023;379(6639):1358–1363.
> https://github.com/tttianhao/CLEAN

The dataset is not redistributed here. Run `data/download_clean_dataset.sh`
to fetch it directly from the source before running any script in `src/`.

## Setup

```bash
pip install -r requirements.txt
bash data/download_clean_dataset.sh
```

GPU note: `src/EnzyKAN_colab_v4.py` and `EnzyKAN_colab_v4b_load_embeddings.py`
compute/use ESM-2 (650M) embeddings and were run on a free-tier Kaggle/Colab
GPU. The other scripts (`run_pilot_full.py`, `run_pilot_v2.py`) are CPU-only
and run in well under a minute.

## Script → paper section/table mapping

| Script | Paper section | Tables | What it does |
|---|---|---|---|
| `src/run_pilot_full.py` | §3.1–3.3 | Tables 1–3 | Sequence-only baseline: amino-acid composition + physicochemical + redox-proxy features (30-dim) vs. fixed-basis KAN-style models, single 80/20 split |
| `src/run_pilot_v2.py` | §3.4 | Tables 4–5 | Extended feature set (+dipeptide composition, 430-dim) with class-balanced training; adds Random Forest / HistGradientBoosting |
| `src/EnzyKAN_colab_v4.py` | §3.5 | Table 6 | Full pipeline from scratch: downloads CLEAN, computes ESM-2 (650M) embeddings, runs 5-fold CV across LogReg / MLP / HistGradientBoosting / learnable SineKAN |
| `src/EnzyKAN_colab_v4b_load_embeddings.py` | §3.5 | Table 6 | Same as above but loads precomputed embeddings from disk (skip re-running ESM-2) |
| `src/sinekan_fix_v2.py` | §2.7 | — | Standalone, documented version of the corrected learnable SineKAN module (bottleneck + fixed tensor shapes), referenced from the v4 scripts |

## Result files

| File | Corresponds to |
|---|---|
| `results/pilot_results_full.json` | Tables 1–3 (sequence-only baseline) |
| `results/pilot_results_v2.json` | Tables 4–5 (extended features + class balancing) |
| `results/esm2_results.json` | Table 6 (ESM-2 embeddings, 5-fold CV, including per-fold breakdown) |

## Known issues / honest caveats (see paper Discussion §4.1 and Limitations §4.4 for full discussion)

- The fixed-basis KAN-style models in §3.1–3.4 (Morlet/Mexican-hat WavKAN-style,
  SineKAN-style, B-Spline-KAN-style) use a fixed grid of basis functions, not
  learned scale/translation/frequency parameters — they are *approximations*
  of the architectures described in the cited WavKAN/SineKAN papers, not full
  reimplementations.
- The learnable SineKAN in §3.5 uses a 64-dimensional linear bottleneck before
  the SineKAN layers, required because a SineKAN layer operating directly on
  the full 1280-dimensional ESM-2 embedding would need a basis tensor on the
  order of tens of GB. This is a real architectural constraint, not a hidden
  shortcut — it's documented in the Methods section.
- On ESM-2 embeddings, the learnable SineKAN underperforms logistic regression
  and an MLP on both macro-F1 and accuracy (Table 6). We report this as-is;
  see Discussion §4.1 for candidate explanations.
- All `class_weight='balanced'` settings trade some overall accuracy for
  better minority-class recall — see the macro-F1/accuracy tables for the
  size of that trade-off in each experiment.

## Citing the CLEAN dataset

If you use this repo, please also cite the original CLEAN paper (see
`paper/references.bib`, entry `yu2023`).

## Paper

The manuscript source (`paper/EnzyKAN_bioRxiv.tex`, `paper/references.bib`)
and a compiled PDF (`paper/EnzyKAN_bioRxiv.pdf`) are included. Authors:
Sanjay R and B. Rajendra (School of Artificial Intelligence, Amrita Vishwa
Vidyapeetham, India). Corresponding author email pending.
