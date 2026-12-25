# Data

The data is not included in this repository. We used the INTERACTION dataset (vehicle tracks at 10 Hz and
Lanelet2 maps) from the Hugging Face mirror
[`Manishaaaaa5/INTERACTION-dataset`](https://huggingface.co/datasets/Manishaaaaa5/INTERACTION-dataset)
(CC-BY-4.0). The original source is <https://interaction-dataset.com/>.

## Getting it

```bash
pip install huggingface_hub
huggingface-cli download Manishaaaaa5/INTERACTION-dataset --repo-type dataset --local-dir data/raw
```

The download contains two archives, `INTERACTION-Dataset-DR-v1_1.rar` (11 locations) and
`INTERACTION-Dataset-TC-v1_0.zip` (Intersection VA). Extract both anywhere under `data/raw/`. We used
`data/raw/extracted/`. The preprocessing searches `data/raw/` recursively, so the folder names inside do
not matter. It needs:

- `vehicle_tracks_*.csv`: 207 files, one per recording, grouped in a folder per location
- `*.osm_xy`: one map per location. The maps are only used to draw figures, not by the models.

Pedestrian and bicycle files (`pedestrian_tracks_*.csv`) are ignored.

## What preprocessing writes

`python scripts/1_data/prepare_data.py` writes to `data/processed/interaction/`:

| file | content |
|---|---|
| `train.npz`, `val.npz`, `test.npz` | windows in the ego frame: ego history and future, 8 neighbours with masks, sizes |
| `splits.json` | which recording went to which split |
| `stats.json` | normalisation and cost-scaling statistics from the training split |

A copy of the data checks and example scenes is written to `outputs/data_validation/`. The copy from the
main run is in [results/1_ddpm_main_run/outputs/data_validation/](../results/1_ddpm_main_run/outputs/data_validation/).

## Synthetic scenes

`--synthetic` (on any script) generates small roundabout, merging and intersection scenes into
`data/synthetic_raw/` instead of reading INTERACTION. They exist only to test that the whole pipeline runs;
none of the reported results use them.
