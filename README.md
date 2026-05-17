# Prompt-Guided Region Growing

Reference implementation for:

**Prompt-guided Region Growing and Foreground Identification Framework for Unsupervised Segmentation**

This repository is the lightweight paper-code release extracted from the larger WBS research workspace. It keeps the final method path, reproducibility configuration, and evaluation scripts, while excluding heavy experiment assets, manuscripts, notebooks, and historical exploration branches.

## Method

The paper method is an unsupervised SAM2-based segmentation pipeline:

1. over-segment the image with SLIC superpixels;
2. build a superpixel adjacency graph;
3. initialize positive/negative point prompts from region statistics;
4. iteratively expand the foreground by evaluating candidate superpixels with SAM2;
5. collect intermediate SAM2 masks in a mask pool;
6. select the final mask with **heuristic-filtered cluster selection**.

The final selector is unified as:

```text
mask pool -> heuristic filtering -> area-cluster selection -> final mask
```

The validated default is `retain_k = 2`, configured as:

```json
"selection_strategy": "heuristic_filter_cluster_middle",
"heuristic_filter_top_k": 2,
"heuristic_filter_min_keep": 1,
"heuristic_filter_cluster_n": 3,
"heuristic_filter_cluster_pick": "heuristic"
```

## Repository Layout

- `debug_tests/debug_test.py` - core single-image pipeline and `run_unsupervised_segmentation(...)`
- `debug_tests/run_full_experiment.py` - full dataset evaluation
- `experiments/round17_retain_k_sweep.py` - retained-mask hyperparameter sweep
- `configs/pipeline.json` - validated default pipeline configuration
- `configs/pipeline.example.json` - editable template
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

Configure your local paths by copying:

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

## Running

Run the default full evaluation:

```bash
./run.sh pipeline --pipeline-cfg configs/pipeline.json
```

Run a retained-mask sweep:

```bash
python experiments/round17_retain_k_sweep.py \
  --datasets cropped dataset_v0 \
  --retain-k 1 2 3 5 8 10 15 \
  --device auto \
  --output-root assets/retain_k_sweep
```

Run the selected method on the WBS/Raabin `s110` protocol:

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
- The older selector branches remain in code for ablation, but the paper default is heuristic-filtered cluster selection with `retain_k=2`.

## Citation

Bibliographic information will be added when the paper is public.
