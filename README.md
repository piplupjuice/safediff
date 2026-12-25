# SafeDiff

Choosing safer trajectories from a diffusion model with a learned forecast of the other cars. Tested on the
INTERACTION driving dataset.


![One test scene: 16 candidate plans, the forecast of the other cars, and the plan each method picks](results/4_visuals/2_images/4d/5_score_and_pick.png)

*One test scene from the USA Intersection GL location. The diffusion model proposed 16 plans for the ego car.
Most of them come within 1 m of the forecast path (yellow) of another car. The medoid, which is what plain
diffusion would give, is one of them. SafeDiff-CP picks a plan that stays clear.*

## What we did

A diffusion model can propose several different future paths for a car, but it does not know which of them
is safe. We kept the diffusion model unchanged and added a selection step after it:

1. the diffusion model samples K candidate plans for the ego car,
2. a small GRU model forecasts where the neighbouring cars will go,
3. every candidate is scored against that forecast, and the one with the lowest cost is chosen.

The cost is

    J = wR * R  +  wS * S  -  wP * P

where R is a collision-risk term against the forecast, S is jerk and P is forward progress.

To compare methods fairly, all of them choose from the same saved candidates. Only the selection rule differs.

We did this in two stages:

- **Stage 1 (DDPM):** 100-step sampling, 8 candidates per scene, compared with three baselines.
- **Stage 2 (DDIM):** the same trained models sampled with 10 DDIM steps, 16 candidates, plus a few extra
  ideas (smoothing, a conformal safety margin, guided sampling, reactive neighbours).

Main results on 14,136 test scenes, mean over 3 training seeds:

- Stage 1: proxy risk goes from 7.57 % (medoid, plain diffusion) to 6.26 % (SafeDiff), with about the same
  forward progress. An oracle that is allowed to see the real future reaches 6.04 %.
- The same cost with a constant-velocity forecast instead of the GRU gets 6.89 %, so the learned forecast
  matters.
- Stage 2: DDIM-10 brings the planning time per scene from 716 ms to 86 ms on a Tesla T4, and SafeDiff-CP
  reaches 5.90 % proxy risk on its own candidate pool.

Proxy risk is not a crash rate. The next section explains what it measures.

## Contents

- [How safety is measured](#how-safety-is-measured)
- [Data](#data)
- [Pipeline](#pipeline)
- [Results, stage 1: DDPM](#results-stage-1-ddpm)
- [Results, stage 2: DDIM](#results-stage-2-ddim)
- [Compute](#compute)
- [Limitations](#limitations)
- [How to run](#how-to-run)
- [Repository layout](#repository-layout)
- [References](#references)

## How safety is measured

The dataset records what every car actually did. For each test scene we take the plan a method chose and check
whether the ego car's box comes within 1.0 m (`d_safe`) of the recorded box of any neighbour during the next
3 s. The share of scenes where this happens is the **proxy risk**. The **overlap rate** is the same check with
`d_safe = 0`, meaning the boxes touch.

This is only a proxy. The recorded drivers reacted to the real ego car, not to our plan. In stage 2 we added a
simple reactive check where neighbours can brake for the ego car (IDM car-following). The numbers moved by at
most 0.07 points and the ranking stayed the same.

Only the oracle looks at the recorded future to choose. All other methods see only the last 2 s.

## Data

[INTERACTION](https://interaction-dataset.com/) vehicle tracks at 10 Hz, from the Hugging Face mirror
`Manishaaaaa5/INTERACTION-dataset` (CC-BY-4.0): 207 recordings from 12 locations (merges, roundabouts and
intersections in China, Germany, Bulgaria and the USA). The data is not in this repository, see
[data/README.md](data/README.md).

| split | recordings | windows | recorded gap < 1 m | mean neighbours |
|---|---|---|---|---|
| train | 143 | 63,106 | 4.97 % | 6.46 |
| val | 32 | 12,258 | 6.37 % | 6.22 |
| test | 32 | 14,136 | 6.15 % | 6.29 |

Whole recordings go to one split, separately within each location, so no test recording is seen in training.

## Pipeline

The scripts are numbered in the order they run. The two notebooks in `notebooks/` are the ones we ran on
Kaggle; they call these scripts in this order. Their printed output is saved as `kaggle_kernel.log` in each
results folder.

| step | script | what it does |
|---|---|---|
| 1 | `scripts/1_data/prepare_data.py` | cut recordings into windows, split, move to ego frame, run data checks |
| 2a | `scripts/2_training/sweep.py` | short runs to pick learning rate and model size (validation only) |
| 2b | `scripts/2_training/train_all.py` | train the diffusion model and the GRU, 3 seeds each |
| 3a | `scripts/3_ddpm/cache_candidates.py` | sample 8 DDPM candidates and the GRU forecast for every val/test scene |
| 3b | `scripts/3_ddpm/evaluate.py` | score candidates, tune each method on val, evaluate once on test |
| 3c | `scripts/3_ddpm/make_demo_gif.py` | animate one test scene |
| 4a | `scripts/4_ddim/generate_pools.py` | sample DDIM-10 candidates from the same models |
| 4b | `scripts/4_ddim/evaluate_extended.py` | smoothing, conformal margin, K sweep, guidance, reactive check |
| 4c | `scripts/4_ddim/report_extended.py` | combine seeds, measure latency, make tables and figures |
| 5 | `scripts/5_visuals/` | GIFs and images from the results |

The shared code is in `src/`.

![The pipeline on one test scene](results/1_ddpm_main_run/outputs/safediff_how_it_works.gif)

### 1. Data (`src/preprocessing.py`)

- Every `vehicle_tracks_*.csv` file is one recording. Recordings are split 70/15/15 into train/val/test
  inside each location.
- From every car, truck and bus track we cut a window every 2 s: 2 s of history (20 frames) and 3 s of future
  (30 frames).
- Each location is capped at 10,000 windows so the two largest ones (Merging ZS with 107k windows,
  Intersection GL with 61k) do not dominate.
- We keep the 8 nearest cars within 50 m and move everything into the ego frame: the ego car is at (0, 0)
  facing +x.
- Normalisation statistics come from the training split only.

`src/data_checks.py` checks that no recording is in two splits and that velocities match position
differences (median error 0.04 m/s).

### 2. Models and training (`src/models/`, `src/training.py`)

**Diffusion model** (`diffusion_unet.py`, 5.31 M parameters)

- A small transformer encodes the 2 s history and size of the ego car and its 8 neighbours into one
  256-dimensional vector. The model does not use the map.
- A 1D U-Net over the 30 future steps (channels 64/128/256, as in Diffusion Policy) predicts the noise. The
  scene vector and the diffusion step enter every block through FiLM.
- Trained with the usual noise-prediction loss on a 100-step cosine schedule, AdamW and an EMA of the weights.
- Sampling different noise gives different plans, so K samples give K candidates.

**GRU forecaster** (`gru_world_model.py`, 0.67 M parameters)

- A GRU encodes each car's history. Each neighbour also sees the other cars around it through a small
  max-pooled MLP.
- A GRU decoder predicts 30 steps as a correction to constant velocity. The last layer starts at zero, so an
  untrained model is exactly constant velocity.
- It does not see the ego car's future, so all candidates are scored against the same forecast.

**Hyperparameters.** `sweep.py` trains 4 settings of each model for a short time (seed 0) and keeps the best
one on validation.

| model | setting | validation score |
|---|---|---|
| diffusion | channels 64/128/256, lr 3e-4 | minADE (K=8) 0.2514 m |
| diffusion | channels 64/128/256, lr 1e-3 (chosen) | minADE (K=8) 0.2285 m |
| diffusion | channels 128/256/512, lr 3e-4 | minADE (K=8) 0.2425 m |
| diffusion | channels 128/256/512, lr 1e-4 | minADE (K=8) 0.2735 m |
| GRU | hidden 64, lr 1e-3 | neighbour ADE 0.4611 m |
| GRU | hidden 128, lr 1e-3 | neighbour ADE 0.4209 m |
| GRU | hidden 256, lr 1e-3 (chosen) | neighbour ADE 0.3865 m |
| GRU | hidden 128, lr 3e-4 | neighbour ADE 0.5420 m |

Final training: diffusion 200 epochs, GRU 60 epochs, seeds 0, 1 and 2, keeping the best validation
checkpoint.

![Training curves](results/1_ddpm_main_run/outputs/figures/training_curves.png)

### 3. Stage 1: DDPM candidates and selection (`src/selection.py`, `src/evaluation.py`)

For every val and test scene we sample 8 candidates with the 100-step DDPM and save them together with the GRU
forecast.

Every car is treated as an oriented box. For each candidate we compute the gap to each neighbour at each time
step, against three versions of the neighbours' future: the constant-velocity forecast, the GRU forecast, and
the recorded future (used only for evaluation and by the oracle).

The risk term R: when the gap d is below a margin m, a step costs `exp((m - d) / m) - 1`. This is averaged
over the 3 s, and an overlap adds 10.

| method | how it picks |
|---|---|
| Medoid | the candidate closest to all the others (what plain diffusion gives) |
| Geometric filter | drop candidates too close to the constant-velocity forecast or with low time-to-collision, then take the one with the most progress |
| J + CV | our cost, but with the constant-velocity forecast |
| SafeDiff | our cost with the GRU forecast |
| Oracle | our cost with the recorded future (not a real method, an upper reference) |

Each method is tuned on validation only. The cost methods try 300 weight and margin combinations, the
geometric filter 12 thresholds. For every method we keep the setting with the lowest proxy risk whose mean
progress is at least 90 % of the medoid's, and then run it once on test. We report mean and standard deviation
over 3 seeds, and a paired bootstrap 95 % confidence interval for the differences.

### 4. Stage 2: DDIM (`src/sampling.py`, `src/conformal.py`, `src/reactive.py`)

Stage 1 takes about 0.7 s per scene, almost all of it in the 100 denoising steps. In stage 2 we reused the
stage 1 checkpoints without retraining and changed how they are sampled and used. The notebook first rebuilds
the data splits and stops if they differ from the ones used for training.

- **DDIM sampling** with 10 of the 100 steps. Steps packed towards the noisy end (spacing power 0.5) gave
  minADE 0.231 m on validation, evenly spaced steps 0.305 m.
- **32 candidates** per scene; K = 4, 8 and 16 use the first K. K = 16 is the main setting.
- **Smoothing.** DDIM samples have small high-frequency noise that inflates jerk. A Savitzky-Golay filter
  (window 21, chosen on validation) removes it.
- **SafeDiff-CP.** On validation we measure how far off the GRU forecast is at each horizon and use split
  conformal prediction to get a radius r(t). Each neighbour is treated as r(t) wider before scoring.
- **Risk-guided sampling.** A baseline that pushes samples away from the forecast neighbours during
  denoising instead of choosing afterwards.
- **Reactive check.** Neighbours keep their recorded paths but brake for the ego car with the Intelligent
  Driver Model when it is in front of them.

### 5. Visuals (`scripts/5_visuals/`)

The GIFs and images were made from the seed 0 models and the result tables. We also made two short videos,
which are not in the repository because of their size.

## Results, stage 1: DDPM

100-step DDPM, K = 8, test split, `d_safe = 1.0 m`, mean ± std over 3 seeds. All tables:
[results/1_ddpm_main_run/outputs/RESULTS.md](results/1_ddpm_main_run/outputs/RESULTS.md).

**Model quality**

| | value |
|---|---|
| diffusion minADE / minFDE (K=8) | 0.19 m / 0.54 m |
| constant-velocity ego ADE / FDE, for scale | 1.18 m / 3.21 m |
| GRU neighbour ADE / FDE | 0.30 m / 1.02 m |
| constant-velocity neighbour ADE / FDE | 1.11 m / 3.10 m |

**Selection from the same candidates**

| method | proxy risk (%) | overlap (%) | progress (m) | ADE to recorded ego (m) |
|---|---|---|---|---|
| Medoid | 7.57 ± 0.04 | 0.47 ± 0.02 | 11.49 | 0.37 |
| Geometric filter | 7.02 ± 0.08 | 0.41 ± 0.05 | 11.82 | 0.51 |
| J + CV | 6.89 ± 0.04 | 0.41 ± 0.02 | 11.63 | 0.48 |
| SafeDiff | 6.26 ± 0.02 | 0.16 ± 0.02 | 11.66 | 0.48 |
| Oracle (sees the future) | 6.04 ± 0.03 | 0.09 ± 0.01 | 11.66 | 0.48 |
| Recorded human driver | 5.92 | 0.04 | 11.57 | 0 |

Lower is better for risk and overlap. Paired difference in proxy risk, SafeDiff minus baseline, in
percentage points:

| baseline | seed 0 | seed 1 | seed 2 | 95 % CI excludes 0 |
|---|---|---|---|---|
| Medoid | -1.29 | -1.35 | -1.29 | all seeds |
| Geometric filter | -0.74 | -0.70 | -0.82 | all seeds |
| J + CV | -0.68 | -0.64 | -0.57 | all seeds |

Notes:

- J + CV and SafeDiff use the same cost and differ only in the forecast. The GRU forecast ranks the 8
  candidates closer to how they would actually do: Spearman correlation between forecast gap and recorded gap
  is 0.81 for the GRU and 0.71 for constant velocity.
- Validation chose zero weight for jerk and progress in all three seeds, so in stage 1 SafeDiff in practice
  picks the candidate with the lowest forecast risk. Without the risk term the cost prefers fast candidates
  and gets 8.29 %, worse than the medoid.
- SafeDiff's progress is close to the medoid's (11.66 m vs 11.49 m). Its plans are further from the human
  path (0.48 m vs 0.37 m), which is expected since the medoid is the most typical candidate.

The order of the methods is the same at other thresholds (each method re-tuned per threshold):

| method | d_safe = 0.5 m | 1.0 m | 2.0 m |
|---|---|---|---|
| Medoid | 2.12 | 7.57 | 26.96 |
| Geometric filter | 1.87 | 7.02 | 25.98 |
| J + CV | 1.83 | 6.89 | 25.26 |
| SafeDiff | 1.45 | 6.26 | 24.30 |
| Recorded human | 1.09 | 5.92 | 25.66 |

SafeDiff has the lowest risk of the four methods at all 12 locations. Merging ZS and Intersection VA stay high
for every method; these are dense stop-and-go scenes where cars often pass within a metre of each other.

![Proxy risk by location](results/1_ddpm_main_run/outputs/figures/per_location_risk.png)

Other figures: [scenes where the methods disagree](results/1_ddpm_main_run/outputs/figures/method_comparison.png),
[scenes where SafeDiff does worse](results/1_ddpm_main_run/outputs/figures/method_failures.png),
[risk against progress and jerk](results/1_ddpm_main_run/outputs/figures/tradeoff_curves.png).

### Replication

We ran the whole stage 1 pipeline a second time on a second Kaggle account, without the sweep (default
settings: diffusion lr 3e-4, GRU hidden 128). Outputs are in
[results/2_ddpm_replication_run/](results/2_ddpm_replication_run/).

| method | main run | replication |
|---|---|---|
| Medoid | 7.57 ± 0.04 | 7.75 ± 0.04 |
| Geometric filter | 7.02 ± 0.08 | 7.14 ± 0.13 |
| J + CV | 6.89 ± 0.04 | 7.00 ± 0.11 |
| SafeDiff | 6.26 ± 0.02 | 6.32 ± 0.10 |
| Oracle | 6.04 ± 0.03 | 6.08 ± 0.07 |

The order is the same and all paired intervals still exclude zero. The swept settings give a somewhat better
forecaster (GRU ADE 0.30 m vs 0.33 m), and all methods are slightly safer with it.

## Results, stage 2: DDIM

Same trained models, DDIM-10, K = 16 smoothed candidates. All rows choose from this new pool, so compare rows
within this table, not with stage 1. All tables:
[results/3_ddim_extended_study/outputs/EXTENDED_RESULTS.md](results/3_ddim_extended_study/outputs/EXTENDED_RESULTS.md).

![Same trained model, 100 DDPM steps vs 10 DDIM steps](results/4_visuals/1_gifs/1_ddpm_vs_ddim.gif)

| method | proxy risk (%) | reactive risk (%) | overlap (%) | mean jerk (m/s^3) | progress (m) |
|---|---|---|---|---|---|
| Medoid | 7.10 ± 0.15 | 7.06 ± 0.14 | 0.49 ± 0.03 | 1.8 | 11.61 |
| Geometric filter | 6.55 ± 0.03 | 6.48 ± 0.03 | 0.43 ± 0.03 | 3.5 | 11.84 |
| J + CV | 6.40 ± 0.13 | 6.35 ± 0.13 | 0.40 ± 0.01 | 2.7 | 11.74 |
| SafeDiff | 5.92 ± 0.14 | 5.88 ± 0.13 | 0.25 ± 0.03 | 3.8 | 11.68 |
| SafeDiff-CP | 5.90 ± 0.07 | 5.86 ± 0.07 | 0.24 ± 0.03 | 2.9 | 11.93 |
| Risk-guided sampling + medoid | 8.39 ± 0.04 | 8.37 ± 0.05 | 0.62 ± 0.05 | 12.1 | 11.61 |
| Oracle | 5.69 ± 0.16 | 5.66 ± 0.16 | 0.16 ± 0.02 | 3.7 | 11.68 |
| Recorded human driver | 5.92 | 5.89 | 0.04 | 2.0 | 11.57 |

SafeDiff-CP minus medoid per seed: -1.03, -1.37 and -1.20 points. Against the geometric filter and J + CV the
interval also excludes zero in every seed.

**Speed** (one scene per call, Tesla T4, 200 test scenes):

| | median | p95 |
|---|---|---|
| DDPM-100, K = 8 (stage 1) | 716 ms | 780 ms |
| DDIM-10, K = 16 | 75 ms | 82 ms |
| GRU forecast + smoothing + scoring | 6.5 + 0.2 + 4.5 ms | |
| SafeDiff-CP, total | 86 ms | 95 ms |

Both samplers were timed in the same Kaggle session.

**Smoothing** lowers the mean jerk of the candidates from 46.8 to 2.9 m/s^3 (the human driver has 2.0) and
leaves minADE at 0.19 m.

**What did not help**

- The conformal margin made no clear difference. SafeDiff-CP minus SafeDiff is -0.08, -0.03 and +0.06 points,
  and the interval includes zero in two of three seeds. The margin itself is calibrated (70 % target coverage,
  76.7 % on test), but it did not lower risk further.
- Risk-guided sampling made things worse. The step size chosen on validation gives 8.39 %. Larger steps
  lower risk but push the samples away from realistic paths (minADE 0.47 m, jerk 30.5 m/s^3) and fail the
  validation constraints.
- Fewer steps cost some accuracy. At the same K = 8, DDIM-10 has minADE 0.227 m against 0.187 m for DDPM-100,
  and SafeDiff-CP gets 6.07 % against 5.79 %. Using K = 16 makes up for this and is still about 8x faster.

**Reactive neighbours** change each number by at most 0.07 points and do not change the order.

**More candidates** help the cost-based selection but barely change the medoid:

![Proxy risk against the number of candidates](results/3_ddim_extended_study/outputs/extended/figures/k_sweep.png)

| K | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| Medoid | 7.22 | 7.15 | 7.10 | 7.05 |
| SafeDiff-CP | 6.34 | 6.07 | 5.90 | 5.82 |

## Compute

Everything ran on Kaggle with 2 Tesla T4 GPUs.

| stage | time |
|---|---|
| hyperparameter sweep (8 short runs) | 152 min |
| diffusion training, per seed (3 seeds share 2 GPUs) | 157 min |
| GRU training, per seed | 66 min |
| stage 1 total | about 8 h 27 min |
| stage 2 total | about 53 min |

The main run used an earlier version of `notebooks/1_ddpm_main_run.ipynb`. The version here adds two things we
added during the replication run: a short speed check that would shorten training if the Kaggle session were
about to run out, and caching the 3 seeds in parallel. The main run trained the full 200 / 60 epochs, and the
results do not depend on these changes.

## Limitations

1. **Proxy risk, not collisions.** Risk is measured against recorded traffic, which did not react to our plan.
   The IDM check is a simple test of this, not a closed-loop simulation. We make no claim about real collision
   rates.
2. **Open loop.** A plan is chosen once per scene and not re-planned.
3. **In stage 1, SafeDiff reduces to a risk filter**, because validation set the jerk and progress weights to
   zero.
4. **No map.** Neither model sees lanes; lane structure is only learned from where cars drove.
5. **Diffusion was still improving at epoch 200** (see the training curves). Longer training would probably
   give better candidates. All methods share the same candidates, so the comparison is still fair.
6. **Conformal coverage is per car, not per scene**, and validation and test are different recordings of the
   same locations, so the coverage guarantee is only approximate.
7. **Scope.** Vehicles only (no pedestrians or cyclists), at most 10,000 windows per location, one dataset.

## How to run

```bash
pip install -r requirements.txt
python -m pytest
```

Put the INTERACTION files under `data/raw/` (see [data/README.md](data/README.md)) and run the steps in order.
Outputs go to `outputs/`.

```bash
# 1. data
python scripts/1_data/prepare_data.py

# 2. training
python scripts/2_training/sweep.py
python scripts/2_training/train_all.py --seeds 0 1 2 --overrides_file outputs/sweep/best_overrides.json

# 3. stage 1: DDPM
python scripts/3_ddpm/cache_candidates.py --seed 0 --overrides_file outputs/sweep/best_overrides.json   # also 1 and 2
python scripts/3_ddpm/evaluate.py --seeds 0 1 2 --overrides_file outputs/sweep/best_overrides.json
python scripts/3_ddpm/make_demo_gif.py --seed 0 --overrides_file outputs/sweep/best_overrides.json

# 4. stage 2: DDIM (copy outputs/cache to outputs/cache_ddpm first for the DDPM-100 comparison row)
python scripts/4_ddim/generate_pools.py --seed 0 --step_sweep      # then --seed 1, --seed 2
python scripts/4_ddim/evaluate_extended.py --seed 0                # then 1, 2
python scripts/4_ddim/report_extended.py --seeds 0 1 2
```

Every script takes `--set section.key=value` to override [configs/default.yaml](configs/default.yaml), and
`--synthetic` to run on small generated scenes instead of INTERACTION. With `--synthetic` the whole chain runs
on a CPU; we used this to test the scripts.

On Kaggle, upload `src/`, `scripts/`, `configs/` and `tests/` as a dataset together with the INTERACTION
tracks and run [notebooks/1_ddpm_main_run.ipynb](notebooks/1_ddpm_main_run.ipynb) on 2 T4 GPUs. For stage 2,
also add the trained checkpoints and run
[notebooks/2_ddim_extended_study.ipynb](notebooks/2_ddim_extended_study.ipynb).

The scripts in step 5 are not needed for the results. They need the trained seed 0 checkpoints, `websockets`,
`imageio-ffmpeg` and a local Chrome or Edge. `build_offline_visuals.py` and the two `record_*` scripts also need
the interactive pages in `results/4_visuals/3_interactive/`, which we kept locally and did not include.

## Repository layout

```
configs/default.yaml          all settings
data/README.md                how to get the data (not included)
notebooks/                    the two Kaggle notebooks (stage 1, stage 2)
scripts/
  1_data/                     preprocessing
  2_training/                 sweep and training
  3_ddpm/                     stage 1: candidates, selection, evaluation
  4_ddim/                     stage 2: DDIM study
  5_visuals/                  GIFs and images
src/
  preprocessing.py  dataset.py  data_checks.py  maps.py  synthetic.py     data
  models/  training.py  inference.py                                       models and training
  geometry.py  selection.py  evaluation.py  metrics.py                     scoring and methods
  sampling.py  conformal.py  reactive.py                                   stage 2
  config.py  jobs.py  reporting.py  utils.py  visualize.py                 shared
tests/                        unit tests
results/
  1_ddpm_main_run/            stage 1 tables, figures, logs
  2_ddpm_replication_run/     stage 1 again, default settings
  3_ddim_extended_study/      stage 2 tables, figures, logs
  4_visuals/                  GIFs and images
```

Model checkpoints and candidate caches (about 1 GB) are not included. [results/README.md](results/README.md)
describes each results folder.

## References

- J. Ho, A. Jain, P. Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS 2020.
- J. Song, C. Meng, S. Ermon. Denoising Diffusion Implicit Models. ICLR 2021.
- A. Nichol, P. Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML 2021.
- C. Chi et al. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. RSS 2023.
- W. Zhan et al. INTERACTION Dataset. arXiv:1910.03088, 2019.
- M. Treiber, A. Hennecke, D. Helbing. Congested traffic states in empirical observations and microscopic
  simulations. Physical Review E, 2000.
- V. Vovk, A. Gammerman, G. Shafer. Algorithmic Learning in a Random World. Springer, 2005.
- J. Lei et al. Distribution-Free Predictive Inference for Regression. JASA, 2018.
