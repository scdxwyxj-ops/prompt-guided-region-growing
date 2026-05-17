# Pipeline Configuration Guide

This document describes how to edit `configs/pipeline.json` to control the
unsupervised SAM2 segmentation pipeline.

## Overview

`pipeline.json` is loaded by `debug_tests/debug_test.py` (and any other Python
entry point that calls `configs.pipeline_config.load_pipeline_config`). Every
field is validated and converted into typed dataclasses, so missing keys or
invalid values will raise errors immediately. Update the sections below to
tune datasets, SLIC pre-processing, iterative prompt expansion, and SAM2
inference behaviour without touching code.

```text
pipeline.json
├── dataset              # Dataset source and resizing
├── preprocessing        # SLIC and graph construction
├── algorithm            # Prompt selection, scoring & iteration loop
└── sam                  # Predictor call options
```

## `dataset`

- `name` *(str)* – Name of the dataset directory under the data root (see
  `CONSTANT.json:data_path`).
- `target_long_edge` *(int | null)* – Optional long-edge resize applied when
  loading images and masks via `datasets.load_dataset`. Use this when you want
  the raw data scaled to a fixed size before SLIC.

## `preprocessing`

- `image_size` *(int)* – Target square size fed into `image_pre_seg.image_i_segment`.
  Images are resized and padded so the long edge matches this value.
- `num_graph_nodes` *(int)* – Upper bound on SLIC superpixels; also controls the
  graph node budget.
- `slic` *(object)* – Superpixel settings. Historical names are retained, but
  `method` can switch the backend:
  - `method` *("slic" | "slic_zero" | "felzenszwalb")* – Superpixel generator.
    `slic` is the historical default; `slic_zero` uses SLIC-zero; `felzenszwalb`
    uses graph-based image segmentation.
  - `compactness` *(float)* – Colour vs. spatial weighting. Higher → smoother, more
    regular superpixels for SLIC/SLIC-zero.
  - `sigma` *(float)* – Gaussian blur strength before SLIC.
  - `min_size_factor`, `max_size_factor` *(float)* – Size bounds relative to the
    average superpixel size (requires newer `skimage`).
  - `slic_zero` *(bool)* – Enable SLIC-zero without changing `method`; useful for
    small ablations.
  - `felzenszwalb_scale`, `felzenszwalb_sigma`, `felzenszwalb_min_size` – Settings
    forwarded to `skimage.segmentation.felzenszwalb` when `method` is
    `felzenszwalb`.

## `algorithm`

Controls the iterative prompt-promotion loop (`image_processings.info.Info`).

- `negative_pct` *(float)* – Fraction of superpixels on image borders marked as
  initial negative prompts.
- `score_lower_bound` *(float)* – Minimum per-node logit mean required to keep
  a candidate.
- `threshold` *(object)* – How we convert logits into foreground labels:
  - `mode` *("constant" | "mean" | "scaled_mean")* – Use the supplied value, the
    mask mean, or `value × mask_mean`.
  - `value` *(float)* – Scalar used by the chosen mode.
- `candidate_top_k` *(int)* – Number of neighbour candidates evaluated by SAM2
  each iteration (the algorithm picks the best score among them).
- `max_iterations` *(int)* – Hard stop on promotion rounds per image.
- `seed` *(int)* – Random seed used for candidate filtering and clustering.
- `augment_positive_points` *(bool)* – Enable convex-hull based positive point
  augmentation after promotions.
- `persist_augmented_points` *(bool)* – Whether convex-hull augmented points are
  written back into the long-lived positive prompt state. The historical
  pipeline used augmented points only for the current SAM call, so the default
  is `false`.
- `use_subset_points` *(bool)* – Whether to run spatial filtering on positive
  prompts (keeps them within a central window and separated by
  `min_point_distance`).
- `center_range` *(list[float, float])* – Normalised min/max for the central window.
- `min_point_distance` *(float)* – Minimum Euclidean distance between filtered
  positive points (pixels).
- `use_convex_hull` *(bool)* – If true, build mask prompts from the convex hull
  of current foreground segments (selective hull controlled by the threshold).
- `convex_hull_threshold` *(float)* – Area ratio threshold for hull replacement.
- `initial_color_mode` *("red" | "dark")* – How to rank nodes when seeding
  positives/negatives (`red` = bright red first, `dark` = darker regions first).
- `initial_positive_count` *(int)* – Number of seed positive nodes.
- `initial_center_range` *(list[float, float])* – Normalised min/max window used
  only for initial positive seeding. The default `[0.3, 0.7]` matches the
  historical `Node.is_center` behaviour and is intentionally narrower than
  `center_range`, which is used later for positive point filtering.
- `initial_positive_exclude_edge` *(bool)* – Exclude edge superpixels from
  initial positive seeding. This preserves the historical centre-node behaviour.
- `initial_negative_color_order` *("descending" | "ascending")* – Edge-node order
  for initial negative prompts. The historical pipeline used `descending`; use
  `ascending` only for explicit ablations.
- `foreground_update_policy` *("global_single_top_logit" | "frontier_single_top_logit" | "frontier_adjacent_or_global_fallback" | "frontier_twohop_or_global_fallback" | "frontier_twohop_component_escape")* –
  How SAM-positive superpixels are committed after each prediction:
  `global_single_top_logit` keeps the current one-best global promotion rule;
  `frontier_single_top_logit` only promotes unknown superpixels adjacent to the
  current foreground; `frontier_adjacent_or_global_fallback` tries the adjacent
  frontier first and falls back to global promotion only when the frontier has no
  SAM-supported candidate; `frontier_twohop_or_global_fallback` tries one-hop
  frontier, then two-hop frontier, then global promotion; and
  `frontier_twohop_component_escape` prefers the same order but restricts the
  first global escape to the SAM-mask connected component already touching the
  current foreground when possible.
- `deduplicate_mask_pool` *(bool)* – Toggle IoU-based mask pool deduplication.
- `mask_pool_iou_threshold` *(float)* – IoU threshold used to deduplicate the
  stored mask pool before final selection.
- `target_area_ratio` *(float)* – Target foreground ratio when scoring masks
  with the heuristic selector (entropy selector ignores it and only uses logits).
- `selection_strategy` *("heuristic_filter_cluster_middle" | "heuristic" | "entropy" | "edge_gradient" | "cluster_middle")* – How the
  final mask is chosen. The current main method is
  `heuristic_filter_cluster_middle`: rank masks by heuristic score, retain
  `heuristic_filter_top_k` masks, cluster the retained pool by mask area, then
  select inside the middle-area cluster. Older strategies remain available for
  ablation and historical reproduction.
- `heuristic_filter_top_k` *(int)* – Main Round17 retained-mask hyperparameter.
  The current validated default is `2`; `1` is the strongest-filter endpoint.
- `heuristic_filter_min_keep` *(int)* – Lower bound on retained masks. Keep this
  at `1` when sweeping `heuristic_filter_top_k`, otherwise `top_k=1` is masked
  by the minimum.

## `sam`

Options passed directly into `SAM2ImagePredictor.predict`. This is separate
from the algorithm-level mask prompt handling: both are used.

- `multimask_output` *(bool)* – Enable multi-mask sampling if you want multiple
  hypotheses returned per call (defaults to `False` for efficiency).
- `mask_prompt_source` *("slic" | "previous_low_res" | "none")* – Single switch
  for mask prompts fed into `mask_input`:
  - `slic` – Use the foreground mask built from the promoted SLIC segments
    (convex hull optional). This also triggers creation of a low-res mask inside
    the algorithm loop.
  - `previous_low_res` – Reuse the last low-res mask returned by SAM.
  - `none` – Disable mask prompting entirely.
- `refine_with_previous_low_res` *(bool)* – After the main loop, optionally run
  extra SAM passes seeded with the last low-res mask.
- `refine_rounds` *(int)* – Number of refinement passes when the above flag is
  true.
- `post_selection_refine` *(bool)* – After final mask selection, optionally run
  extra SAM passes seeded with the selected proposal's low-res mask. This is
  intended as an ablation for under-expanded selected proposals and is disabled
  by default.
- `post_selection_refine_rounds` *(int)* – Number of post-selection refinement
  passes when `post_selection_refine` is true.

## Workflow Tips

1. Adjust `dataset.name` and `target_long_edge` when switching dataset splits.
2. Tune `candidate_top_k` and `score_lower_bound` jointly: higher values require
   more confident logits but reduce false positives.
3. Disable `augment_positive_points` and/or `use_convex_hull` to evaluate their
   impact on new datasets.
4. When experimenting, copy `pipeline.json` and point `CONSTANT.json:pipeline_cfg`
   to the variant so you can switch configurations quickly.
5. Mask prompts are now controlled by a single switch: set `sam.mask_prompt_source`
   to `slic`, `previous_low_res`, or `none` depending on whether you want SLIC
   foreground, SAM’s last low-res output, or no mask prompt.
