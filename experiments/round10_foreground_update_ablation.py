"""Evaluate Round10 foreground update policies on bounded dataset slices.

This script keeps the post-selection strategy fixed and changes only the
superpixel foreground expansion rule. It is intended for greedy validation:
first run a small slice, then expand only if the direction looks promising.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SAM2_DIR = ROOT_DIR.parent / "sam2"
if SAM2_DIR.exists() and str(SAM2_DIR) not in sys.path:
    sys.path.insert(0, str(SAM2_DIR))

from configs.pipeline_config import PipelineConfig, apply_pipeline_overrides, load_pipeline_config
from datasets.dataset import load_dataset
from debug_tests.debug_test import _load_constants, run_unsupervised_segmentation
from metrics.metric import calculate_hd95
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


DEFAULT_POLICIES = [
    "global_single_top_logit",
    "frontier_single_top_logit",
    "frontier_adjacent_or_global_fallback",
    "frontier_twohop_or_global_fallback",
    "frontier_twohop_component_escape",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "pipeline.json")
    parser.add_argument("--datasets", nargs="+", default=["cropped", "dataset_v0"])
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument(
        "--selection-strategy",
        default=None,
        help="Optional override for algorithm.selection_strategy, e.g. heuristic or cluster_middle.",
    )
    parser.add_argument(
        "--heuristic-filter-top-k",
        type=int,
        default=None,
        help="Retain this many heuristic-ranked proposals before middle-area clustering. 0 disables top-k.",
    )
    parser.add_argument(
        "--heuristic-filter-top-fraction",
        type=float,
        default=None,
        help="Retain this fraction of heuristic-ranked proposals before middle-area clustering.",
    )
    parser.add_argument(
        "--heuristic-filter-min-keep",
        type=int,
        default=None,
        help="Minimum retained proposals before middle-area clustering.",
    )
    parser.add_argument(
        "--heuristic-filter-cluster-n",
        type=int,
        default=None,
        help="Number of area clusters used after heuristic filtering.",
    )
    parser.add_argument(
        "--heuristic-filter-cluster-pick",
        choices=["heuristic", "sam", "area_center"],
        default=None,
        help="How to pick the final proposal inside the retained middle-area cluster.",
    )
    parser.add_argument(
        "--initial-color-mode",
        default=None,
        help="Optional override for algorithm.initial_color_mode, e.g. red or dark.",
    )
    parser.add_argument(
        "--post-selection-refine",
        action="store_true",
        help="Enable sam.post_selection_refine for a small ablation.",
    )
    parser.add_argument(
        "--post-selection-refine-rounds",
        type=int,
        default=1,
        help="Override sam.post_selection_refine_rounds when post-selection refinement is enabled.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
        help="SAM2 device. Defaults to cpu to match the current repository batch runner.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Samples per dataset. Use 0 for the full dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "assets" / "round10" / "foreground_update_slice",
    )
    return parser.parse_args()


def _set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _prepare_predictor(constants: Dict[str, Any], *, device: str) -> SAM2ImagePredictor:
    model = build_sam2(
        constants["model_cfg"],
        constants["checkpoint"],
        device=device,
    )
    predictor = SAM2ImagePredictor(model)
    predictor.model.to(device)
    predictor.model.eval()
    return predictor


def _align_mask(gt_mask: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    if gt_mask.shape == pred_mask.shape:
        return gt_mask.astype(bool)
    return cv2.resize(
        gt_mask.astype(np.uint8),
        (pred_mask.shape[1], pred_mask.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ) > 0


def _mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection / union)


def _mask_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    intersection = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)


def _mask_hd95(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    value, _ = calculate_hd95([np.asarray(pred_mask, dtype=bool)], [np.asarray(gt_mask, dtype=bool)])
    return float(value)


def _stage_counts(history: Sequence[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for step in history:
        stage = str(getattr(step, "stage", "unknown"))
        counts[stage] = counts.get(stage, 0) + 1
    return counts


def _summarise(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["policy"]), str(row["dataset"])), []).append(row)

    summaries: List[Dict[str, Any]] = []
    for (policy, dataset), items in sorted(grouped.items()):
        ious = [float(item["iou"]) for item in items]
        dices = [float(item["dice"]) for item in items]
        hd95s = [float(item["hd95"]) for item in items]
        steps = [int(item["num_history_steps"]) for item in items]
        summaries.append(
            {
                "policy": policy,
                "dataset": dataset,
                "num_samples": len(items),
                "mean_iou": float(np.mean(ious)) if ious else 0.0,
                "median_iou": float(np.median(ious)) if ious else 0.0,
                "mean_dice": float(np.mean(dices)) if dices else 0.0,
                "mean_hd95": float(np.mean(hd95s)) if hd95s else 0.0,
                "mean_history_steps": float(np.mean(steps)) if steps else 0.0,
                "fail_iou_lt_075": int(sum(v < 0.75 for v in ious)),
                "severe_iou_lt_050": int(sum(v < 0.50 for v in ious)),
            }
        )
    return summaries


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_policy_dataset(
    *,
    base_config: PipelineConfig,
    base_overrides: Dict[str, Any],
    policy: str,
    dataset: str,
    predictor: SAM2ImagePredictor,
    limit: int,
) -> List[Dict[str, Any]]:
    overrides = dict(base_overrides)
    overrides.update(
        {
            "dataset.name": dataset,
            "algorithm.foreground_update_policy": policy,
        }
    )
    config = apply_pipeline_overrides(
        base_config,
        overrides,
    )
    _set_seed(config.algorithm.seed)

    images, gt_masks, image_names = load_dataset(
        dataset,
        data_root=None,
        target_long_edge=config.dataset.target_long_edge,
        return_paths=True,
    )
    if limit > 0:
        images = images[:limit]
        gt_masks = gt_masks[:limit]
        image_names = image_names[:limit]

    rows: List[Dict[str, Any]] = []
    for idx in tqdm(range(len(images)), desc=f"{dataset}:{policy}", unit="img", leave=False):
        pred_mask, history, _, _ = run_unsupervised_segmentation(images[idx], config, predictor)
        gt_aligned = _align_mask(gt_masks[idx], pred_mask)
        counts = _stage_counts(history)
        rows.append(
            {
                "policy": policy,
                "dataset": dataset,
                "index": idx,
                "file": image_names[idx],
                "iou": _mask_iou(pred_mask, gt_aligned),
                "dice": _mask_dice(pred_mask, gt_aligned),
                "hd95": _mask_hd95(pred_mask, gt_aligned),
                "pred_area_ratio": float(np.asarray(pred_mask, dtype=bool).mean()),
                "gt_area_ratio": float(np.asarray(gt_aligned, dtype=bool).mean()),
                "num_history_steps": len(history),
                "num_promotion_steps": counts.get("promotion", 0),
                "num_refine_steps": counts.get("refine", 0),
                "num_selection_steps": counts.get("selection", 0),
                "final_stage": str(getattr(history[-1], "stage", "none")) if history else "none",
            }
        )
    return rows


def main() -> None:
    args = _parse_args()
    constants = _load_constants()
    base_config = load_pipeline_config(args.config)
    base_overrides: Dict[str, Any] = {}
    if args.selection_strategy is not None:
        base_overrides["algorithm.selection_strategy"] = args.selection_strategy
    if args.heuristic_filter_top_k is not None:
        base_overrides["algorithm.heuristic_filter_top_k"] = args.heuristic_filter_top_k
    if args.heuristic_filter_top_fraction is not None:
        base_overrides["algorithm.heuristic_filter_top_fraction"] = args.heuristic_filter_top_fraction
    if args.heuristic_filter_min_keep is not None:
        base_overrides["algorithm.heuristic_filter_min_keep"] = args.heuristic_filter_min_keep
    if args.heuristic_filter_cluster_n is not None:
        base_overrides["algorithm.heuristic_filter_cluster_n"] = args.heuristic_filter_cluster_n
    if args.heuristic_filter_cluster_pick is not None:
        base_overrides["algorithm.heuristic_filter_cluster_pick"] = args.heuristic_filter_cluster_pick
    if args.initial_color_mode is not None:
        base_overrides["algorithm.initial_color_mode"] = args.initial_color_mode
    if args.post_selection_refine:
        base_overrides["sam.post_selection_refine"] = True
        base_overrides["sam.post_selection_refine_rounds"] = args.post_selection_refine_rounds
    _set_seed(base_config.algorithm.seed)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat()
    device = _resolve_device(args.device)
    predictor = _prepare_predictor(constants, device=device)

    rows: List[Dict[str, Any]] = []
    for policy in args.policies:
        for dataset in args.datasets:
            rows.extend(
                _run_policy_dataset(
                    base_config=base_config,
                    base_overrides=base_overrides,
                    policy=policy,
                    dataset=dataset,
                    predictor=predictor,
                    limit=args.limit,
                )
            )

    summaries = _summarise(rows)
    payload = {
        "timestamp": timestamp,
        "config": str(args.config),
        "limit": int(args.limit),
        "device": device,
        "base_overrides": base_overrides,
        "policies": list(args.policies),
        "datasets": list(args.datasets),
        "pipeline_config": asdict(base_config),
        "summary": summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "per_sample.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _write_csv(output_dir / "per_sample.csv", rows)

    print(json.dumps({"summary": summaries, "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
