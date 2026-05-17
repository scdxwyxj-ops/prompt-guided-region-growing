"""Utilities for loading and validating the segmentation pipeline configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    target_long_edge: Optional[int] = None


@dataclass(frozen=True)
class SLICConfig:
    method: str
    compactness: float
    sigma: float
    min_size_factor: float
    max_size_factor: float
    slic_zero: bool = False
    felzenszwalb_scale: float = 100.0
    felzenszwalb_sigma: float = 0.8
    felzenszwalb_min_size: int = 20


@dataclass(frozen=True)
class PreprocessConfig:
    image_size: int
    num_graph_nodes: int
    slic: SLICConfig


@dataclass(frozen=True)
class ThresholdConfig:
    mode: str
    value: float


@dataclass(frozen=True)
class AlgorithmConfig:
    negative_pct: float
    score_lower_bound: float
    threshold: ThresholdConfig
    seed: Optional[int]
    candidate_top_k: int
    max_iterations: int
    augment_positive_points: bool
    persist_augmented_points: bool
    use_subset_points: bool
    center_range: Tuple[float, float]
    min_point_distance: float
    use_convex_hull: bool
    convex_hull_threshold: float
    deduplicate_mask_pool: bool
    mask_pool_iou_threshold: float
    target_area_ratio: float
    initial_color_mode: str
    initial_positive_count: int
    initial_center_range: Tuple[float, float] = (0.3, 0.7)
    initial_positive_exclude_edge: bool = True
    initial_negative_color_order: str = "descending"
    foreground_update_policy: str = "global_single_top_logit"
    selection_strategy: str = "heuristic"
    heuristic_filter_top_k: int = 0
    heuristic_filter_top_fraction: float = 0.5
    heuristic_filter_min_keep: int = 3
    heuristic_filter_cluster_n: int = 3
    heuristic_filter_cluster_pick: str = "heuristic"


@dataclass(frozen=True)
class SAMConfig:
    multimask_output: bool
    mask_prompt_source: str
    refine_with_previous_low_res: bool
    refine_rounds: int
    post_selection_refine: bool = False
    post_selection_refine_rounds: int = 1


@dataclass(frozen=True)
class PipelineConfig:
    dataset: DatasetConfig
    preprocessing: PreprocessConfig
    algorithm: AlgorithmConfig
    sam: SAMConfig


def _as_tuple(value: Any, *, length: int, name: str) -> Tuple[float, ...]:
    if isinstance(value, (list, tuple)) and len(value) == length:
        return tuple(float(v) for v in value)
    raise ValueError(f"`{name}` must be a sequence of length {length}.")


def load_pipeline_config(path: Path) -> PipelineConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    dataset_cfg = DatasetConfig(
        name=data["dataset"]["name"],
        target_long_edge=data["dataset"].get("target_long_edge"),
    )

    slic_cfg = SLICConfig(
        method=str(data["preprocessing"]["slic"].get("method", "slic")),
        compactness=float(data["preprocessing"]["slic"]["compactness"]),
        sigma=float(data["preprocessing"]["slic"]["sigma"]),
        min_size_factor=float(data["preprocessing"]["slic"]["min_size_factor"]),
        max_size_factor=float(data["preprocessing"]["slic"]["max_size_factor"]),
        slic_zero=bool(data["preprocessing"]["slic"].get("slic_zero", False)),
        felzenszwalb_scale=float(data["preprocessing"]["slic"].get("felzenszwalb_scale", 100.0)),
        felzenszwalb_sigma=float(data["preprocessing"]["slic"].get("felzenszwalb_sigma", 0.8)),
        felzenszwalb_min_size=int(data["preprocessing"]["slic"].get("felzenszwalb_min_size", 20)),
    )

    preprocess_cfg = PreprocessConfig(
        image_size=int(data["preprocessing"]["image_size"]),
        num_graph_nodes=int(data["preprocessing"]["num_graph_nodes"]),
        slic=slic_cfg,
    )

    threshold_cfg = ThresholdConfig(
        mode=str(data["algorithm"]["threshold"]["mode"]),
        value=float(data["algorithm"]["threshold"]["value"]),
    )

    algorithm_cfg = AlgorithmConfig(
        negative_pct=float(data["algorithm"]["negative_pct"]),
        score_lower_bound=float(data["algorithm"]["score_lower_bound"]),
        threshold=threshold_cfg,
        seed=data["algorithm"].get("seed"),
        candidate_top_k=int(data["algorithm"]["candidate_top_k"]),
        max_iterations=int(data["algorithm"]["max_iterations"]),
        augment_positive_points=bool(data["algorithm"]["augment_positive_points"]),
        persist_augmented_points=bool(data["algorithm"].get("persist_augmented_points", False)),
        use_subset_points=bool(data["algorithm"]["use_subset_points"]),
        center_range=_as_tuple(data["algorithm"]["center_range"], length=2, name="center_range"),
        min_point_distance=float(data["algorithm"]["min_point_distance"]),
        use_convex_hull=bool(data["algorithm"]["use_convex_hull"]),
        convex_hull_threshold=float(data["algorithm"]["convex_hull_threshold"]),
        deduplicate_mask_pool=bool(data["algorithm"].get("deduplicate_mask_pool", True)),
        mask_pool_iou_threshold=float(data["algorithm"]["mask_pool_iou_threshold"]),
        target_area_ratio=float(data["algorithm"]["target_area_ratio"]),
        initial_color_mode=str(data["algorithm"].get("initial_color_mode", "dark")),
        initial_positive_count=int(data["algorithm"].get("initial_positive_count", 1)),
        initial_center_range=_as_tuple(
            data["algorithm"].get("initial_center_range", [0.3, 0.7]),
            length=2,
            name="initial_center_range",
        ),
        initial_positive_exclude_edge=bool(data["algorithm"].get("initial_positive_exclude_edge", True)),
        initial_negative_color_order=str(data["algorithm"].get("initial_negative_color_order", "descending")),
        foreground_update_policy=str(data["algorithm"].get("foreground_update_policy", "global_single_top_logit")),
        selection_strategy=str(data["algorithm"].get("selection_strategy", "heuristic")),
        heuristic_filter_top_k=int(data["algorithm"].get("heuristic_filter_top_k", 0)),
        heuristic_filter_top_fraction=float(data["algorithm"].get("heuristic_filter_top_fraction", 0.5)),
        heuristic_filter_min_keep=int(data["algorithm"].get("heuristic_filter_min_keep", 3)),
        heuristic_filter_cluster_n=int(data["algorithm"].get("heuristic_filter_cluster_n", 3)),
        heuristic_filter_cluster_pick=str(data["algorithm"].get("heuristic_filter_cluster_pick", "heuristic")),
    )

    sam_cfg = SAMConfig(
        multimask_output=bool(data["sam"]["multimask_output"]),
        mask_prompt_source=str(data["sam"].get("mask_prompt_source", data["sam"].get("mask_prompt_strategy", "none"))),
        refine_with_previous_low_res=bool(data["sam"]["refine_with_previous_low_res"]),
        refine_rounds=int(data["sam"]["refine_rounds"]),
        post_selection_refine=bool(data["sam"].get("post_selection_refine", False)),
        post_selection_refine_rounds=int(data["sam"].get("post_selection_refine_rounds", 1)),
    )

    return PipelineConfig(
        dataset=dataset_cfg,
        preprocessing=preprocess_cfg,
        algorithm=algorithm_cfg,
        sam=sam_cfg,
    )


def apply_pipeline_overrides(cfg: PipelineConfig, overrides: Dict[str, Any]) -> PipelineConfig:
    """Apply a flat override dict (dot-separated keys) to a PipelineConfig."""
    dataset = cfg.dataset
    preprocessing = cfg.preprocessing
    slic = preprocessing.slic
    algorithm = cfg.algorithm
    threshold = algorithm.threshold
    sam_cfg = cfg.sam

    for key, value in overrides.items():
        if key == "dataset.name":
            dataset = replace(dataset, name=str(value))
        elif key == "dataset.target_long_edge":
            dataset = replace(dataset, target_long_edge=int(value) if value is not None else None)
        elif key == "preprocessing.image_size":
            preprocessing = replace(preprocessing, image_size=int(value))
        elif key == "preprocessing.num_graph_nodes":
            preprocessing = replace(preprocessing, num_graph_nodes=int(value))
        elif key == "preprocessing.slic.method":
            slic = replace(slic, method=str(value))
        elif key == "preprocessing.slic.compactness":
            slic = replace(slic, compactness=float(value))
        elif key == "preprocessing.slic.sigma":
            slic = replace(slic, sigma=float(value))
        elif key == "preprocessing.slic.min_size_factor":
            slic = replace(slic, min_size_factor=float(value))
        elif key == "preprocessing.slic.max_size_factor":
            slic = replace(slic, max_size_factor=float(value))
        elif key == "preprocessing.slic.slic_zero":
            slic = replace(slic, slic_zero=bool(value))
        elif key == "preprocessing.slic.felzenszwalb_scale":
            slic = replace(slic, felzenszwalb_scale=float(value))
        elif key == "preprocessing.slic.felzenszwalb_sigma":
            slic = replace(slic, felzenszwalb_sigma=float(value))
        elif key == "preprocessing.slic.felzenszwalb_min_size":
            slic = replace(slic, felzenszwalb_min_size=int(value))
        elif key == "algorithm.threshold.value":
            threshold = replace(threshold, value=float(value))
        elif key == "algorithm.threshold.mode":
            threshold = replace(threshold, mode=str(value))
        elif key == "algorithm.negative_pct":
            algorithm = replace(algorithm, negative_pct=float(value))
        elif key == "algorithm.score_lower_bound":
            algorithm = replace(algorithm, score_lower_bound=float(value))
        elif key == "algorithm.seed":
            algorithm = replace(algorithm, seed=None if value is None else int(value))
        elif key == "algorithm.candidate_top_k":
            algorithm = replace(algorithm, candidate_top_k=int(value))
        elif key == "algorithm.max_iterations":
            algorithm = replace(algorithm, max_iterations=int(value))
        elif key == "algorithm.augment_positive_points":
            algorithm = replace(algorithm, augment_positive_points=bool(value))
        elif key == "algorithm.persist_augmented_points":
            algorithm = replace(algorithm, persist_augmented_points=bool(value))
        elif key == "algorithm.use_subset_points":
            algorithm = replace(algorithm, use_subset_points=bool(value))
        elif key == "algorithm.center_range":
            algorithm = replace(algorithm, center_range=_as_tuple(value, length=2, name="center_range"))
        elif key == "algorithm.min_point_distance":
            algorithm = replace(algorithm, min_point_distance=float(value))
        elif key == "algorithm.use_convex_hull":
            algorithm = replace(algorithm, use_convex_hull=bool(value))
        elif key == "algorithm.convex_hull_threshold":
            algorithm = replace(algorithm, convex_hull_threshold=float(value))
        elif key == "algorithm.deduplicate_mask_pool":
            algorithm = replace(algorithm, deduplicate_mask_pool=bool(value))
        elif key == "algorithm.mask_pool_iou_threshold":
            algorithm = replace(algorithm, mask_pool_iou_threshold=float(value))
        elif key == "algorithm.target_area_ratio":
            algorithm = replace(algorithm, target_area_ratio=float(value))
        elif key == "algorithm.initial_color_mode":
            algorithm = replace(algorithm, initial_color_mode=str(value))
        elif key == "algorithm.initial_positive_count":
            algorithm = replace(algorithm, initial_positive_count=int(value))
        elif key == "algorithm.initial_center_range":
            algorithm = replace(algorithm, initial_center_range=_as_tuple(value, length=2, name="initial_center_range"))
        elif key == "algorithm.initial_positive_exclude_edge":
            algorithm = replace(algorithm, initial_positive_exclude_edge=bool(value))
        elif key == "algorithm.initial_negative_color_order":
            algorithm = replace(algorithm, initial_negative_color_order=str(value))
        elif key == "algorithm.foreground_update_policy":
            algorithm = replace(algorithm, foreground_update_policy=str(value))
        elif key == "algorithm.selection_strategy":
            algorithm = replace(algorithm, selection_strategy=str(value))
        elif key == "algorithm.heuristic_filter_top_k":
            algorithm = replace(algorithm, heuristic_filter_top_k=int(value))
        elif key == "algorithm.heuristic_filter_top_fraction":
            algorithm = replace(algorithm, heuristic_filter_top_fraction=float(value))
        elif key == "algorithm.heuristic_filter_min_keep":
            algorithm = replace(algorithm, heuristic_filter_min_keep=int(value))
        elif key == "algorithm.heuristic_filter_cluster_n":
            algorithm = replace(algorithm, heuristic_filter_cluster_n=int(value))
        elif key == "algorithm.heuristic_filter_cluster_pick":
            algorithm = replace(algorithm, heuristic_filter_cluster_pick=str(value))
        elif key == "sam.multimask_output":
            sam_cfg = replace(sam_cfg, multimask_output=bool(value))
        elif key == "sam.mask_prompt_source":
            sam_cfg = replace(sam_cfg, mask_prompt_source=str(value))
        elif key == "sam.refine_with_previous_low_res":
            sam_cfg = replace(sam_cfg, refine_with_previous_low_res=bool(value))
        elif key == "sam.refine_rounds":
            sam_cfg = replace(sam_cfg, refine_rounds=int(value))
        elif key == "sam.post_selection_refine":
            sam_cfg = replace(sam_cfg, post_selection_refine=bool(value))
        elif key == "sam.post_selection_refine_rounds":
            sam_cfg = replace(sam_cfg, post_selection_refine_rounds=int(value))
        else:
            raise ValueError(f"Unsupported override key: {key}")

    preprocessing = replace(preprocessing, slic=slic)
    algorithm = replace(algorithm, threshold=threshold)
    return replace(cfg, dataset=dataset, preprocessing=preprocessing, algorithm=algorithm, sam=sam_cfg)
