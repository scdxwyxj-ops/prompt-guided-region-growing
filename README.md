# Prompt-Guided Region Growing

Reference implementation for:

**Prompt-guided Region Growing and Foreground Identification Framework for Unsupervised Segmentation**

This repository is the lightweight paper-code release extracted from the larger WBS research workspace. It keeps the final method path, reproducibility configuration, cross-validation tuning workflow, and evaluation scripts, while excluding heavy experiment assets, manuscripts, notebooks, and historical exploration branches.

## Method

The paper method is an unsupervised SAM2-based segmentation pipeline:

1. over-segment the image with SLIC superpixels;
2. build a superpixel adjacency graph;
3. initialize positive/negative point prompts from region statistics;
4. iteratively expand the foreground by evaluating candidate superpixels with SAM2;
5. collect intermediate SAM2 masks in a mask pool;
6. select the final mask with heuristic-filtered cluster selection.

The final selector is unified as:

```text
mask pool -> heuristic filtering -> area-cluster selection -> final mask
```

The frozen paper default is stored in `configs/pipeline.json`. In the source WBS workspace, the selected setting used `selection_strategy = heuristic_filter_cluster_middle` and `heuristic_filter_top_k = 2`.

## Repository Layout

- `configs/pipeline.json` - fixed paper configuration for final experiments
- `configs/pipeline.example.json` - editable pipeline template
- `configs/cv_run.json` - k-fold cross-validation run configuration
- `configs/cv_search.json` - hyperparameter search space
- `debug_tests/debug_test.py` - core single-image pipeline and `run_unsupervised_segmentation(...)`
- `debug_tests/run_full_experiment.py` - fixed-config dataset evaluation
- `experiments/run_pipeline.py` - wrapper for reproducible fixed-config runs
- `experiments/tune_pipeline_cv.py` - overall k-fold CV hyperparameter tuning
- `experiments/round17_retain_k_sweep.py` - optional retained-mask ablation
- `datasets/dataset.py` - dataset loader
- `image_processings/` - superpixel graph, prompt state, mask pool, and selection logic
- `metrics/` - IoU, Dice, HD95, and visualization utilities
- `docs/RESULTS.md` - frozen headline results from the source research workspace

## Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

This code expects Meta SAM2 to be installed or available as a sibling checkout:

```text
<parent>/
├── prompt-guided-region-growing/
└── sam2/
```

Configure local paths by copying:

```bash
cp CONSTANT.example.json CONSTANT.json
```

Then edit `CONSTANT.json`:

```json
{
  "data_path": "/path/to/data_root",
  "checkpoint": "/path/to/sam2/checkpoints/sam2.1_hiera_large.pt",
  "model_cfg": "configs/sam2.1/sam2.1_hiera_l.yaml",
  "pipeline_cfg": "configs/pipeline.json"
}
```

## Data Layout

Datasets should be stored under `data_path` with paired `images/` and `masks/` folders:

```text
<data_root>/
├── dataset_v0/
│   ├── images/
│   └── masks/
├── cropped/
│   ├── images/
│   └── masks/
└── round13_gtbbox_s110/
    ├── images/
    └── masks/
```

## 1. Run the Model

For the standard paper pipeline, run the fixed configuration:

```bash
./run.sh pipeline --pipeline-cfg configs/pipeline.json
```

This command evaluates the datasets defined in `debug_tests/run_full_experiment.py` with the pipeline in `configs/pipeline.json`. Outputs are written under `assets/pipeline_experiment_<timestamp>/`, including config snapshots, per-image diagnostics, visualizations, and metric summaries.

You can also call the underlying runner directly:

```bash
PIPELINE_CFG=configs/pipeline.json \
PIPELINE_OUTPUT_DIR=assets/fixed_config_eval \
python debug_tests/run_full_experiment.py
```

## 2. Tune Hyperparameters With K-Fold CV

Use `experiments/tune_pipeline_cv.py` for overall k-fold cross-validation across datasets and the search space:

```bash
python experiments/tune_pipeline_cv.py \
  --config configs/cv_run.json \
  --output-dir assets/cv_tune
```

`configs/cv_run.json` controls the evaluation protocol:

- `datasets`: datasets included in the overall CV score
- `folds`: number of validation folds
- `seed`: fold split and shuffled-grid seed
- `pipeline_cfg`: base pipeline configuration
- `search_space_path`: JSON file containing candidate hyperparameters
- `primary_dataset`, `primary_threshold`, `primary_target`: ranking preferences when choosing the best run
- `max_samples`, `max_runs`, `early_stop_patience`: optional runtime throttles
- `run_final_inference`: whether to re-run the best setting on the full selected datasets

`configs/cv_search.json` contains the tunable hyperparameters. To run exhaustive CV, set `max_runs` and `early_stop_patience` in `configs/cv_run.json` to `null`. For a quick smoke test, temporarily set a small `max_samples` and `max_runs`.

Main outputs:

- `leaderboard.csv` / `leaderboard.json`: ranked hyperparameter settings
- `cv_results.csv` / `cv_results.json`: full fold metrics
- `cv_best.json`: selected hyperparameter setting
- `best_so_far.json`: running best during search
- `final_inference/`: full-dataset metrics for the selected setting when enabled

## 3. Run a Fixed-Config Experiment

After choosing hyperparameters, write them into a pipeline config:

```bash
cp configs/pipeline.example.json configs/pipeline.my_experiment.json
```

Edit `configs/pipeline.my_experiment.json`, then run:

```bash
./run.sh pipeline --pipeline-cfg configs/pipeline.my_experiment.json
```

For exact paper reproduction, keep using:

```bash
./run.sh pipeline --pipeline-cfg configs/pipeline.json
```

If you want `CONSTANT.json` to point to a fixed config by default, update:

```json
"pipeline_cfg": "configs/pipeline.my_experiment.json"
```

## Optional Ablation

The retained-mask sweep is kept for ablation and historical comparison; it is not the main paper workflow:

```bash
python experiments/round17_retain_k_sweep.py \
  --datasets cropped dataset_v0 \
  --retain-k 1 2 3 5 8 10 15 \
  --device auto \
  --output-root assets/retain_k_sweep
```

The WBS/Raabin `s110` protocol can be run with the fixed selected setting:

```bash
python experiments/round17_retain_k_sweep.py \
  --datasets round13_gtbbox_s110 \
  --retain-k 2 \
  --device auto \
  --output-root assets/s110_eval
```

## Notes

- Heavy outputs are intentionally ignored by git under `assets/`.
- `CONSTANT.json` is local-only and ignored by git.
- Historical selector branches remain in code for ablation, but the paper default is the unified heuristic-filtered cluster selector.

## Citation

Bibliographic information will be added when the paper is public.
