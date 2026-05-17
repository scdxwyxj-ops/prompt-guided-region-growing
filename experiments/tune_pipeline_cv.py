"""5-fold CV hyperparameter tuning for the pipeline on multiple datasets."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SAM2_DIR = ROOT.parent / "sam2"
if SAM2_DIR.exists() and str(SAM2_DIR) not in sys.path:
    sys.path.insert(0, str(SAM2_DIR))

from configs.pipeline_config import (
    PipelineConfig,
    apply_pipeline_overrides,
    load_pipeline_config,
)
from datasets.dataset import load_dataset
from debug_tests.debug_test import run_unsupervised_segmentation
from experiments.runner import prepare_output_dir, save_metadata, set_seed
from metrics.metric import calculate_dice, calculate_hd95, calculate_miou
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


DEFAULT_SEARCH_SPACE: Dict[str, List[float]] = {
    "algorithm.threshold.value": [0.45, 0.5, 0.55],
    "algorithm.negative_pct": [0.05, 0.1],
    "preprocessing.slic.compactness": [8.0, 12.0],
}


def _load_constants() -> Dict[str, Any]:
    constants_path = ROOT / "CONSTANT.json"
    return json.loads(constants_path.read_text(encoding="utf-8"))


def _make_folds(num_samples: int, folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.RandomState(seed)
    indices = rng.permutation(num_samples)
    return [np.array(split) for split in np.array_split(indices, folds) if len(split) > 0]


def _apply_overrides(cfg: PipelineConfig, overrides: Dict[str, Any]) -> PipelineConfig:
    return apply_pipeline_overrides(cfg, overrides)


def _grid_from_space(space: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    if not space:
        return [{}]
    keys = list(space.keys())
    values = [space[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def _prepare_grid(
    grid: List[Dict[str, Any]],
    *,
    seed: int,
    strategy: str,
    max_runs: Optional[int],
) -> List[Dict[str, Any]]:
    prepared = list(grid)
    if strategy.lower() in {"shuffled", "random", "shuffle"}:
        rng = np.random.RandomState(seed)
        rng.shuffle(prepared)
    elif strategy.lower() not in {"sequential", "ordered"}:
        raise ValueError(f"Unsupported grid strategy: {strategy}")

    if max_runs is not None:
        prepared = prepared[: int(max_runs)]
    return prepared


def _evaluate_images(
    pipeline_cfg: PipelineConfig,
    predictor: SAM2ImagePredictor,
    images: List[np.ndarray],
    masks: List[np.ndarray],
    indices: Iterable[int],
) -> Tuple[float, float, float]:
    preds: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    eval_indices = list(indices)
    with torch.no_grad():
        for idx in tqdm(eval_indices, desc="eval", unit="img", leave=False):
            image = images[idx]
            gt = masks[idx]
            base_mask, _, _, _ = run_unsupervised_segmentation(image, pipeline_cfg, predictor)
            if base_mask.shape != gt.shape:
                base_mask = cv2.resize(
                    base_mask.astype(np.uint8),
                    (gt.shape[1], gt.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
            preds.append(base_mask)
            gts.append(gt)
    miou, _ = calculate_miou(preds, gts)
    dice, _ = calculate_dice(preds, gts)
    hd95, _ = calculate_hd95(preds, gts)
    return float(miou), float(dice), float(hd95)


def _load_search_space(path: str | None) -> Dict[str, List[Any]]:
    if not path:
        return DEFAULT_SEARCH_SPACE
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "search_space" in payload and isinstance(payload["search_space"], dict):
            return payload["search_space"]
        if "search_space_path" in payload:
            nested_path = Path(payload["search_space_path"])
            if not nested_path.is_absolute():
                nested_path = (ROOT / nested_path).resolve()
            nested_payload = json.loads(nested_path.read_text(encoding="utf-8"))
            if "search_space" in nested_payload and isinstance(nested_payload["search_space"], dict):
                return nested_payload["search_space"]
            if isinstance(nested_payload, dict):
                return nested_payload
        if all(isinstance(v, (list, tuple)) for v in payload.values()):
            return payload
    raise ValueError("Invalid search space file: expected a dict of list values or a config with search_space.")


def _make_logger(output_dir: Path):
    log_path = output_dir / "train.log"
    handle = log_path.open("a", encoding="utf-8")

    def _log(message: str) -> None:
        timestamp = datetime.now().isoformat(timespec="seconds")
        handle.write(f"[{timestamp}] {message}\n")
        handle.flush()

    return _log


def _aggregate_dataset_metrics(folds: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, Dict[str, List[float]]] = {}
    for row in folds:
        bucket = grouped.setdefault(
            row["dataset"],
            {"miou": [], "dice": [], "hd95": [], "count": []},
        )
        bucket["miou"].append(float(row["miou"]))
        bucket["dice"].append(float(row["dice"]))
        bucket["hd95"].append(float(row["hd95"]))
        bucket["count"].append(int(row["count"]))

    summary: Dict[str, Dict[str, float]] = {}
    for dataset, values in grouped.items():
        summary[dataset] = {
            "mean_miou": float(np.mean(values["miou"])) if values["miou"] else 0.0,
            "mean_dice": float(np.mean(values["dice"])) if values["dice"] else 0.0,
            "mean_hd95": float(np.mean(values["hd95"])) if values["hd95"] else 0.0,
            "num_folds": int(len(values["miou"])),
            "num_samples": int(sum(values["count"])),
        }
    return summary


def _rank_tuple(
    run_summary: Dict[str, Any],
    *,
    primary_dataset: str,
    primary_threshold: Optional[float],
    primary_target: Optional[float],
) -> Tuple[float, ...]:
    dataset_summary = run_summary.get("per_dataset", {})
    primary = dataset_summary.get(primary_dataset, {})
    primary_miou = float(primary.get("mean_miou", 0.0))
    primary_dice = float(primary.get("mean_dice", 0.0))
    target_reached = 1.0 if primary_target is not None and primary_miou >= primary_target else 0.0
    threshold_reached = 1.0 if primary_threshold is not None and primary_miou >= primary_threshold else 0.0
    return (
        target_reached,
        threshold_reached,
        primary_miou,
        float(run_summary.get("mean_miou", 0.0)),
        primary_dice,
        float(run_summary.get("mean_dice", 0.0)),
        -float(run_summary.get("mean_hd95", 0.0)),
    )


def _leaderboard_row(
    run_summary: Dict[str, Any],
    *,
    dataset_names: List[str],
    primary_dataset: str,
    primary_threshold: Optional[float],
    primary_target: Optional[float],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "name": run_summary["name"],
        "mean_miou": float(run_summary.get("mean_miou", 0.0)),
        "mean_dice": float(run_summary.get("mean_dice", 0.0)),
        "mean_hd95": float(run_summary.get("mean_hd95", 0.0)),
        "rank_key": list(
            _rank_tuple(
                run_summary,
                primary_dataset=primary_dataset,
                primary_threshold=primary_threshold,
                primary_target=primary_target,
            )
        ),
        "overrides": run_summary.get("overrides", {}),
    }
    per_dataset = run_summary.get("per_dataset", {})
    for dataset in dataset_names:
        metrics = per_dataset.get(dataset, {})
        row[f"{dataset}_miou"] = float(metrics.get("mean_miou", 0.0))
        row[f"{dataset}_dice"] = float(metrics.get("mean_dice", 0.0))
        row[f"{dataset}_hd95"] = float(metrics.get("mean_hd95", 0.0))
    return row


def _write_leaderboard(
    output_dir: Path,
    all_results: List[Dict[str, Any]],
    *,
    dataset_names: List[str],
    primary_dataset: str,
    primary_threshold: Optional[float],
    primary_target: Optional[float],
) -> None:
    rows = [
        _leaderboard_row(
            result,
            dataset_names=dataset_names,
            primary_dataset=primary_dataset,
            primary_threshold=primary_threshold,
            primary_target=primary_target,
        )
        for result in all_results
    ]
    (output_dir / "leaderboard.json").write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )

    csv_path = output_dir / "leaderboard.csv"
    headers = ["name", "mean_miou", "mean_dice", "mean_hd95"]
    for dataset in dataset_names:
        headers.extend([f"{dataset}_miou", f"{dataset}_dice", f"{dataset}_hd95"])
    headers.append("overrides")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in rows:
            values: List[Any] = [row["name"], row["mean_miou"], row["mean_dice"], row["mean_hd95"]]
            for dataset in dataset_names:
                values.extend([row[f"{dataset}_miou"], row[f"{dataset}_dice"], row[f"{dataset}_hd95"]])
            values.append(json.dumps(row["overrides"], ensure_ascii=False))
            writer.writerow(values)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-fold CV tuning for pipeline hyperparameters.")
    parser.add_argument("--config", default=None, help="Path to cv_run.json config (preferred).")
    parser.add_argument("--pipeline-cfg", default=str(ROOT / "configs" / "pipeline.json"))
    parser.add_argument("--datasets", default="dataset_v0,cropped")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search", default=None, help="Optional JSON file with search_space dict.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--grid-strategy", default="shuffled")
    parser.add_argument("--primary-dataset", default="cropped")
    parser.add_argument("--primary-threshold", type=float, default=0.80)
    parser.add_argument("--primary-target", type=float, default=0.81)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    if args.config:
        cfg_payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
        args.pipeline_cfg = cfg_payload.get("pipeline_cfg", args.pipeline_cfg)
        datasets = cfg_payload.get("datasets")
        if datasets:
            args.datasets = ",".join(datasets)
        args.folds = int(cfg_payload.get("folds", args.folds))
        args.seed = int(cfg_payload.get("seed", args.seed))
        args.search = cfg_payload.get("search_space_path", args.search)
        if cfg_payload.get("max_samples") is not None:
            args.max_samples = int(cfg_payload.get("max_samples"))
        args.max_runs = cfg_payload.get("max_runs")
        args.early_stop_patience = cfg_payload.get("early_stop_patience")
        args.grid_strategy = cfg_payload.get("grid_strategy", args.grid_strategy)
        args.primary_dataset = cfg_payload.get("primary_dataset", args.primary_dataset)
        if cfg_payload.get("primary_threshold") is not None:
            args.primary_threshold = float(cfg_payload.get("primary_threshold"))
        if cfg_payload.get("primary_target") is not None:
            args.primary_target = float(cfg_payload.get("primary_target"))
        args.run_final_inference = cfg_payload.get("run_final_inference", True)
        args.final_inference_max_samples = cfg_payload.get("final_inference_max_samples")

    output_dir = prepare_output_dir("cv_tune_pipeline", args.output_dir)
    log = _make_logger(output_dir)
    set_seed(args.seed)

    base_cfg = load_pipeline_config(Path(args.pipeline_cfg))
    search_space = _load_search_space(args.search)
    full_grid = _grid_from_space(search_space)
    grid = _prepare_grid(
        full_grid,
        seed=args.seed,
        strategy=args.grid_strategy,
        max_runs=args.max_runs,
    )

    constants = _load_constants()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam2(constants["model_cfg"], constants["checkpoint"], device=device)
    predictor = SAM2ImagePredictor(model)
    predictor.model.to(device)
    predictor.model.eval()

    dataset_names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    all_results: List[Dict[str, Any]] = []

    save_metadata(
        output_dir,
        {
            "mode": "cv_tune_pipeline",
            "seed": args.seed,
            "pipeline_cfg": args.pipeline_cfg,
            "datasets": dataset_names,
            "folds": args.folds,
            "search_space": search_space,
            "grid_strategy": args.grid_strategy,
            "primary_dataset": args.primary_dataset,
            "primary_threshold": args.primary_threshold,
            "primary_target": args.primary_target,
            "output_dir": str(output_dir),
        },
    )
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(
            {
                "pipeline_cfg": str(args.pipeline_cfg),
                "datasets": dataset_names,
                "folds": args.folds,
                "seed": args.seed,
                "search_space": search_space,
                "grid_strategy": args.grid_strategy,
                "primary_dataset": args.primary_dataset,
                "primary_threshold": args.primary_threshold,
                "primary_target": args.primary_target,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"Loaded pipeline config: {args.pipeline_cfg}")
    log(f"Datasets: {dataset_names} | folds={args.folds} | seed={args.seed}")
    log(
        f"Grid size: full={len(full_grid)} selected={len(grid)} "
        f"strategy={args.grid_strategy} primary_dataset={args.primary_dataset}"
    )

    best_rank: Optional[Tuple[float, ...]] = None
    best_payload: Dict[str, Any] = {}
    patience_counter = 0

    for run_idx, overrides in enumerate(grid):
        run_name = f"run_{run_idx:03d}"
        cfg = _apply_overrides(base_cfg, overrides)
        log(f"[{run_name}] overrides={overrides}")
        run_summary: Dict[str, Any] = {
            "name": run_name,
            "overrides": overrides,
            "folds": [],
        }

        fold_scores: List[Tuple[float, float, float]] = []
        for dataset_name in dataset_names:
            images, masks, _ = load_dataset(
                dataset_name,
                target_long_edge=cfg.dataset.target_long_edge,
                return_paths=True,
            )
            if args.max_samples:
                images = images[: args.max_samples]
                masks = masks[: args.max_samples]

            folds = _make_folds(len(images), args.folds, args.seed)
            for fold_idx, val_indices in enumerate(folds):
                fold_cfg = replace(cfg, dataset=replace(cfg.dataset, name=dataset_name))
                miou, dice, hd95 = _evaluate_images(fold_cfg, predictor, images, masks, val_indices)
                fold_scores.append((miou, dice, hd95))
                log(
                    f"[{run_name}] {dataset_name} fold={fold_idx} "
                    f"count={len(val_indices)} mIoU={miou:.4f} Dice={dice:.4f} HD95={hd95:.4f}"
                )
                run_summary["folds"].append(
                    {
                        "dataset": dataset_name,
                        "fold": fold_idx,
                        "count": int(len(val_indices)),
                        "miou": miou,
                        "dice": dice,
                        "hd95": hd95,
                    }
                )

        if fold_scores:
            mean_miou = float(np.mean([s[0] for s in fold_scores]))
            mean_dice = float(np.mean([s[1] for s in fold_scores]))
            mean_hd95 = float(np.mean([s[2] for s in fold_scores]))
        else:
            mean_miou = 0.0
            mean_dice = 0.0
            mean_hd95 = 0.0

        run_summary["mean_miou"] = mean_miou
        run_summary["mean_dice"] = mean_dice
        run_summary["mean_hd95"] = mean_hd95
        run_summary["per_dataset"] = _aggregate_dataset_metrics(run_summary["folds"])
        log(f"[{run_name}] mean mIoU={mean_miou:.4f} Dice={mean_dice:.4f} HD95={mean_hd95:.4f}")
        all_results.append(run_summary)

        current_rank = _rank_tuple(
            run_summary,
            primary_dataset=args.primary_dataset,
            primary_threshold=args.primary_threshold,
            primary_target=args.primary_target,
        )
        if best_rank is None or current_rank > best_rank:
            best_rank = current_rank
            patience_counter = 0
            best_payload = {
                "name": run_name,
                "mean_miou": mean_miou,
                "mean_dice": mean_dice,
                "mean_hd95": mean_hd95,
                "per_dataset": run_summary["per_dataset"],
                "rank_key": list(current_rank),
                "primary_dataset": args.primary_dataset,
                "primary_threshold": args.primary_threshold,
                "primary_target": args.primary_target,
                "overrides": overrides,
            }
            (output_dir / "best_so_far.json").write_text(
                json.dumps(best_payload, indent=2),
                encoding="utf-8",
            )
        else:
            patience_counter += 1

        if args.early_stop_patience is not None and patience_counter >= int(args.early_stop_patience):
            log(f"Early stop triggered: no improvement for {patience_counter} runs.")
            break

    all_results.sort(
        key=lambda r: _rank_tuple(
            r,
            primary_dataset=args.primary_dataset,
            primary_threshold=args.primary_threshold,
            primary_target=args.primary_target,
        ),
        reverse=True,
    )
    (output_dir / "cv_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    _write_leaderboard(
        output_dir,
        all_results,
        dataset_names=dataset_names,
        primary_dataset=args.primary_dataset,
        primary_threshold=args.primary_threshold,
        primary_target=args.primary_target,
    )

    top = all_results[0] if all_results else None
    (output_dir / "cv_best.json").write_text(json.dumps(top, indent=2), encoding="utf-8")
    if top:
        primary_metrics = top.get("per_dataset", {}).get(args.primary_dataset, {})
        log(
            f"Best run: {top['name']} "
            f"{args.primary_dataset}_mIoU={primary_metrics.get('mean_miou', 0.0):.4f} "
            f"mean_mIoU={top['mean_miou']:.4f} "
            f"Dice={top['mean_dice']:.4f} HD95={top.get('mean_hd95', 0.0):.4f}"
        )

    csv_path = output_dir / "cv_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        headers = ["name", "mean_miou", "mean_dice", "mean_hd95"]
        for dataset in dataset_names:
            headers.extend([f"{dataset}_miou", f"{dataset}_dice", f"{dataset}_hd95"])
        headers.append("overrides")
        writer.writerow(headers)
        for row in all_results:
            values: List[Any] = [row["name"], row["mean_miou"], row["mean_dice"], row.get("mean_hd95", 0.0)]
            for dataset in dataset_names:
                metrics = row.get("per_dataset", {}).get(dataset, {})
                values.extend(
                    [
                        metrics.get("mean_miou", 0.0),
                        metrics.get("mean_dice", 0.0),
                        metrics.get("mean_hd95", 0.0),
                    ]
                )
            values.append(json.dumps(row["overrides"], ensure_ascii=False))
            writer.writerow(
                values
            )

    if top and getattr(args, "run_final_inference", True):
        log("Running final inference with best overrides.")
        best_cfg = _apply_overrides(base_cfg, top["overrides"])
        final_dir = output_dir / "final_inference"
        final_dir.mkdir(parents=True, exist_ok=True)
        final_summaries: List[Dict[str, Any]] = []
        for dataset_name in dataset_names:
            images, masks, _ = load_dataset(
                dataset_name,
                target_long_edge=best_cfg.dataset.target_long_edge,
                return_paths=True,
            )
            max_final = getattr(args, "final_inference_max_samples", None)
            if max_final:
                images = images[: int(max_final)]
                masks = masks[: int(max_final)]
            miou, dice, hd95 = _evaluate_images(best_cfg, predictor, images, masks, range(len(images)))
            summary = {
                "dataset": dataset_name,
                "num_samples": len(images),
                "miou": miou,
                "dice": dice,
                "hd95": hd95,
            }
            (final_dir / f"{dataset_name}_summary.json").write_text(
                json.dumps(summary, indent=2),
                encoding="utf-8",
            )
            final_summaries.append(summary)
        (final_dir / "overall_summary.json").write_text(
            json.dumps(final_summaries, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
