# Prompt-Guided Region Growing

Official implementation of:

**Prompt-guided Region Growing and Foreground Identification Framework for Unsupervised Segmentation**

The method performs unsupervised foreground segmentation with SAM2 by combining superpixel-based region growing, prompt-guided mask generation, and mask-pool selection.

## Method Overview

The pipeline follows five stages:

1. Generate SLIC superpixels and construct a region adjacency graph.
2. Select initial positive and negative point prompts from region statistics.
3. Query SAM2 with the current prompt state.
4. Grow the foreground by promoting candidate superpixels supported by SAM2 masks.
5. Select the final prediction from the mask pool with heuristic filtering followed by area-based clustering.

The default configuration is `configs/pipeline.json`.

## Installation

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install or clone Meta SAM2 next to this repository:

```text
<project_root>/
├── prompt-guided-region-growing/
└── sam2/
```

Create a local path configuration:

```bash
cp CONSTANT.example.json CONSTANT.json
```

Edit `CONSTANT.json`:

```json
{
  "data_path": "/path/to/data_root",
  "checkpoint": "/path/to/sam2/checkpoints/sam2.1_hiera_large.pt",
  "model_cfg": "configs/sam2.1/sam2.1_hiera_l.yaml",
  "pipeline_cfg": "configs/pipeline.json"
}
```

## Data

Each dataset directory should contain paired image and mask folders:

```text
<data_root>/
├── dataset_name/
│   ├── images/
│   └── masks/
```

Dataset names are configured by the evaluation script and CV config. The supplied defaults evaluate `cropped` and `dataset_v0`.

## Run the Default Model

Run the configured pipeline:

```bash
./run.sh pipeline --pipeline-cfg configs/pipeline.json
```

Outputs are written to `assets/pipeline_experiment_<timestamp>/` and include metric summaries, visualizations, per-image predictions, and copies of the runtime configuration.

## Hyperparameter Tuning

Run k-fold cross-validation over a JSON-defined search space:

```bash
python experiments/tune_pipeline_cv.py \
  --config configs/cv_run.json \
  --output-dir assets/cv_tune
```

`configs/cv_run.json` defines the protocol: datasets, number of folds, split seed, base pipeline config, search-space file, ranking metric, and optional runtime limits.

`configs/cv_search.json` defines the candidate hyperparameter values. To evaluate the full grid, set `max_runs` and `early_stop_patience` in `configs/cv_run.json` to `null`. To run a smaller development check, set `max_samples` and `max_runs`.

Main outputs:

- `leaderboard.csv` / `leaderboard.json`: ranked settings
- `cv_results.csv` / `cv_results.json`: fold-level metrics
- `cv_best.json`: selected setting
- `final_inference/`: full-dataset evaluation of the selected setting when enabled

## Fixed-Config Experiments

After selecting hyperparameters, copy the template and edit the desired fields:

```bash
cp configs/pipeline.example.json configs/pipeline.my_experiment.json
```

Run the experiment:

```bash
./run.sh pipeline --pipeline-cfg configs/pipeline.my_experiment.json
```

For paper reproduction, use the supplied default:

```bash
./run.sh pipeline --pipeline-cfg configs/pipeline.json
```

## Additional Ablations

A retained-mask selection sweep is available as an auxiliary experiment:

```bash
python experiments/retain_k_sweep.py \
  --datasets cropped dataset_v0 \
  --retain-k 1 2 3 5 8 10 15 \
  --device auto \
  --output-root assets/retain_k_sweep
```

## Repository Structure

- `configs/`: pipeline configs, CV configs, and configuration guide
- `datasets/`: dataset loading utilities
- `experiments/`: reproducible experiment entry points
- `image_processings/`: superpixel graph construction, prompt state updates, region growing, and mask selection
- `metrics/`: IoU, Dice, HD95, and visualization utilities
- `docs/RESULTS.md`: reference results for the released configuration

## Citation

Citation information will be added when available.
