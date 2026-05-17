"""Round17 retain-k sweep for unified heuristic-filtered cluster selection."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SAM2_DIR = ROOT_DIR.parent / "sam2"
if SAM2_DIR.exists() and str(SAM2_DIR) not in sys.path:
    sys.path.insert(0, str(SAM2_DIR))

from configs.pipeline_config import load_pipeline_config
from debug_tests.debug_test import _load_constants
from experiments.round10_foreground_update_ablation import (
    _prepare_predictor,
    _resolve_device,
    _run_policy_dataset,
    _summarise,
    _write_csv,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "assets" / "history" / "experiment_20251008_181323" / "pipeline.json",
        help="Base pipeline config. Defaults to the current recent-best historical config.",
    )
    parser.add_argument("--datasets", nargs="+", default=["cropped", "dataset_v0"])
    parser.add_argument("--retain-k", nargs="+", type=int, default=[1, 2, 3, 5, 8, 10, 15])
    parser.add_argument("--policy", default="global_single_top_logit")
    parser.add_argument("--cluster-n", type=int, default=3)
    parser.add_argument(
        "--cluster-pick",
        choices=["heuristic", "sam", "area_center"],
        default="heuristic",
    )
    parser.add_argument("--limit", type=int, default=0, help="Samples per dataset. Use 0 for full datasets.")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT_DIR / "assets" / "round17_retain_k_sweep",
    )
    return parser.parse_args()


def _mean_for_dataset(summaries: List[Dict[str, Any]], dataset: str, key: str) -> float:
    for item in summaries:
        if str(item["dataset"]) == dataset:
            return float(item[key])
    return float("nan")


def _write_aggregate_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: List[Dict[str, Any]], datasets: List[str]) -> None:
    metric_cols = []
    for dataset in datasets:
        metric_cols.extend([f"{dataset}_mean_iou", f"{dataset}_mean_dice", f"{dataset}_mean_hd95"])
    header = ["retain_k", "mean_iou"] + metric_cols
    lines = [
        "# Round17 Retain-k Sweep",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---:"] * len(header)) + " |",
    ]
    for row in rows:
        values = [str(row["retain_k"]), f"{float(row['mean_iou']):.6f}"]
        for col in metric_cols:
            values.append(f"{float(row[col]):.6f}")
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    if any(k < 1 for k in args.retain_k):
        raise ValueError("--retain-k values must be positive integers")

    timestamp = datetime.now().isoformat()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    constants = _load_constants()
    base_config = load_pipeline_config(args.config)
    device = _resolve_device(args.device)
    predictor = _prepare_predictor(constants, device=device)

    aggregate_rows: List[Dict[str, Any]] = []
    for retain_k in args.retain_k:
        run_name = f"retain_k_{retain_k}"
        output_dir = output_root / run_name
        output_dir.mkdir(parents=True, exist_ok=True)

        overrides: Dict[str, Any] = {
            "algorithm.selection_strategy": "heuristic_filter_cluster_middle",
            "algorithm.heuristic_filter_top_k": int(retain_k),
            "algorithm.heuristic_filter_min_keep": 1,
            "algorithm.heuristic_filter_cluster_n": int(args.cluster_n),
            "algorithm.heuristic_filter_cluster_pick": args.cluster_pick,
        }

        rows: List[Dict[str, Any]] = []
        for dataset in args.datasets:
            rows.extend(
                _run_policy_dataset(
                    base_config=base_config,
                    base_overrides=overrides,
                    policy=args.policy,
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
            "retain_k": int(retain_k),
            "base_overrides": overrides,
            "policy": args.policy,
            "datasets": list(args.datasets),
            "pipeline_config": asdict(base_config),
            "summary": summaries,
        }
        (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (output_dir / "per_sample.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        _write_csv(output_dir / "per_sample.csv", rows)

        aggregate_row: Dict[str, Any] = {
            "retain_k": int(retain_k),
            "num_datasets": len(args.datasets),
            "mean_iou": float(np.mean([float(item["mean_iou"]) for item in summaries])),
            "mean_dice": float(np.mean([float(item["mean_dice"]) for item in summaries])),
            "mean_hd95": float(np.mean([float(item["mean_hd95"]) for item in summaries])),
            "output_dir": str(output_dir),
        }
        for dataset in args.datasets:
            aggregate_row[f"{dataset}_mean_iou"] = _mean_for_dataset(summaries, dataset, "mean_iou")
            aggregate_row[f"{dataset}_mean_dice"] = _mean_for_dataset(summaries, dataset, "mean_dice")
            aggregate_row[f"{dataset}_mean_hd95"] = _mean_for_dataset(summaries, dataset, "mean_hd95")
            aggregate_row[f"{dataset}_fail_iou_lt_075"] = int(
                _mean_for_dataset(summaries, dataset, "fail_iou_lt_075")
            )
            aggregate_row[f"{dataset}_severe_iou_lt_050"] = int(
                _mean_for_dataset(summaries, dataset, "severe_iou_lt_050")
            )
        aggregate_rows.append(aggregate_row)

        _write_aggregate_csv(output_root / "aggregate_results.csv", aggregate_rows)
        _write_markdown(output_root / "aggregate_results.md", aggregate_rows, list(args.datasets))
        print(json.dumps({"completed": run_name, "summary": summaries}, indent=2), flush=True)

    best = max(aggregate_rows, key=lambda row: float(row["mean_iou"])) if aggregate_rows else None
    (output_root / "run_metadata.json").write_text(
        json.dumps(
            {
                "timestamp": timestamp,
                "config": str(args.config),
                "limit": int(args.limit),
                "device": device,
                "policy": args.policy,
                "datasets": list(args.datasets),
                "retain_k": list(args.retain_k),
                "best_by_mean_iou": best,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"best_by_mean_iou": best, "output_root": str(output_root)}, indent=2))


if __name__ == "__main__":
    main()
