# Results

Everything here comes from Kaggle runs (2 × Tesla T4) on the full INTERACTION data: 12 locations,
63,106 / 12,258 / 14,136 train / val / test windows, seeds 0, 1 and 2. The folders are numbered in the order
the work was done.

| folder | what it is | summary |
|---|---|---|
| `1_ddpm_main_run/` | Stage 1. Preprocessing, hyperparameter sweep, training of 3 seeds, 100-step DDPM candidates (K = 8), evaluation of every selection method. Its trained models are used by stage 2. | [RESULTS.md](1_ddpm_main_run/outputs/RESULTS.md) |
| `2_ddpm_replication_run/` | The same pipeline run a second time, without the sweep (default settings: diffusion lr 3e-4, GRU hidden 128). Checks that stage 1 reproduces. | [RESULTS.md](2_ddpm_replication_run/outputs/RESULTS.md) |
| `3_ddim_extended_study/` | Stage 2. The stage 1 models, no retraining: DDIM-10 sampling, smoothing, conformal margin (SafeDiff-CP), K sweep, risk-guided sampling, IDM-reactive check. | [EXTENDED_RESULTS.md](3_ddim_extended_study/outputs/EXTENDED_RESULTS.md) |
| `4_visuals/` | GIFs and still images made from the runs above with `scripts/5_visuals/`. | |

## Inside a run folder

```
1_ddpm_main_run/
  kaggle_kernel.log          full output of the Kaggle notebook
  outputs/
    RESULTS.md               every table of the run in one file
    tables/                  the same tables as CSV and Markdown, tuned parameters, tuning grids
    figures/                 PNG figures
    data_validation/         data checks and example scenes
    logs/                    one log per training run
    sweep/                   (main run only) the 8 sweep runs and their scores
    safediff_how_it_works.gif

3_ddim_extended_study/
  kaggle_kernel.log
  outputs/
    EXTENDED_RESULTS.md
    extended/tables/         CSV + Markdown, including the configuration chosen on validation
    extended/figures/
    data_validation/         data checks of the rebuilt splits (the notebook stops if they differ from stage 1)
    logs/
```

The Kaggle logs show the script paths of the time (`scripts/evaluate.py` and so on). The scripts were later
moved into the numbered folders of `scripts/`, with the few helpers they shared moved into `src/`. What they
compute did not change.

## 4_visuals

```
4_visuals/
  1_gifs/
    1_ddpm_vs_ddim.gif       the same trained model sampled with 100 DDPM steps and with 10 DDIM steps
    2_ddim_pipeline.gif      one test scene: DDIM denoising, smoothing, forecast, scoring, the 3 s drive
  2_images/                  charts (1 to 7)
    4d/                      still frames of the 3D scene view (1 to 9)
```

The candidate plans shown in these visuals were re-sampled locally with the trained seed-0 models (same model
and selection rules as on Kaggle). Every percentage shown is over the full test set.

## Not in the repository

Kept locally because of their size: the trained checkpoints (`best.pt`), the candidate caches, the per-seed
pickles of stage 2, the two videos and the interactive HTML pages.
