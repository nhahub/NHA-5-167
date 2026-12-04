"""Configuration loading and strict validation for Traffic Vision."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when configuration file or settings are invalid."""


@dataclass(frozen=True)
class ProjectConfig:
    name: str = "Traffic & Safety Vision"
    version: str = "0.1.0"
    random_seed: int = 42


@dataclass(frozen=True)
class ModelConfig:
    weights: str = "yolo11n.pt"
    fallback_weights: str = "yolov8n.pt"
    device: str = "auto"
    imgsz: int = 640
    confidence: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 300
    half_precision: bool = False


@dataclass(frozen=True)
class ClassesConfig:
    selected_coco_ids: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 5, 7, 9, 11])
    coco_to_traffic_name: dict[int, str] = field(
        default_factory=lambda: {
            0: "person",
            1: "bicycle",
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck",
            9: "traffic light",
            11: "stop sign",
        }
    )
    safety_critical_classes: list[str] = field(
        default_factory=lambda: ["person", "bicycle", "motorcycle", "traffic light", "stop sign"]
    )
    colors_bgr: dict[str, list[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class VideoConfig:
    frame_stride: int = 1
    max_frames: int = 600
    output_codec: str = "mp4v"
    max_upload_mb: int = 200


@dataclass(frozen=True)
class DatasetConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_seed: int = 42
    allowed_extensions: list[str] = field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    )


@dataclass(frozen=True)
class EvaluationConfig:
    outputs_dir: str = "outputs/evaluations"
    benchmarks_dir: str = "outputs/benchmarks"
    reports_dir: str = "docs"
    iou_match_threshold: float = 0.50
    benchmark_warmup_runs: int = 5
    benchmark_timed_runs: int = 30


@dataclass(frozen=True)
class PathsConfig:
    models_dir: str = "models"
    samples_dir: str = "outputs/samples"
    temp_dir: str = "tmp"


@dataclass(frozen=True)
class AppConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    classes: ClassesConfig = field(default_factory=ClassesConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


_DEVICE_RE = re.compile(r"^(auto|cpu|mps|cuda(:\d+)?)$")


def validate_config(cfg: AppConfig) -> AppConfig:
    """Validate all configuration fields and raise ConfigError on invalid values."""
    if not cfg.project.name.strip():
        raise ConfigError("project.name must be non-empty.")

    if not cfg.model.weights.strip():
        raise ConfigError("model.weights must be non-empty.")
    if not _DEVICE_RE.match(cfg.model.device):
        raise ConfigError(
            f"Invalid model.device '{cfg.model.device}'. Expected 'auto', 'cpu', 'mps', or 'cuda[:idx]'."
        )
    if cfg.model.imgsz < 32 or cfg.model.imgsz % 32 != 0:
        raise ConfigError(
            f"Invalid model.imgsz={cfg.model.imgsz}. Must be >= 32 and divisible by 32."
        )
    if not (0.0 < cfg.model.confidence <= 1.0):
        raise ConfigError(
            f"Invalid model.confidence={cfg.model.confidence}. Must be in (0.0, 1.0]."
        )
    if not (0.0 < cfg.model.iou_threshold <= 1.0):
        raise ConfigError(
            f"Invalid model.iou_threshold={cfg.model.iou_threshold}. Must be in (0.0, 1.0]."
        )
    if cfg.model.max_detections < 1:
        raise ConfigError("model.max_detections must be >= 1.")

    if not cfg.classes.selected_coco_ids:
        raise ConfigError("classes.selected_coco_ids cannot be empty.")
    for cid in cfg.classes.selected_coco_ids:
        if cid not in cfg.classes.coco_to_traffic_name:
            raise ConfigError(
                f"COCO class ID {cid} in selected_coco_ids is missing from coco_to_traffic_name."
            )
    for name, bgr in cfg.classes.colors_bgr.items():
        if len(bgr) != 3 or any(not (0 <= int(c) <= 255) for c in bgr):
            raise ConfigError(f"Invalid BGR color for class '{name}': {bgr}")

    if cfg.video.frame_stride < 1:
        raise ConfigError("video.frame_stride must be >= 1.")
    if cfg.video.max_frames < 1:
        raise ConfigError("video.max_frames must be >= 1.")
    if cfg.video.max_upload_mb < 1:
        raise ConfigError("video.max_upload_mb must be >= 1.")

    ratios = (cfg.dataset.train_ratio, cfg.dataset.val_ratio, cfg.dataset.test_ratio)
    if any(r < 0.0 or r > 1.0 for r in ratios) or cfg.dataset.train_ratio <= 0.0:
        raise ConfigError(
            f"Invalid dataset split ratios {ratios}. train_ratio must be > 0 and all ratios in [0, 1]."
        )
    if abs(sum(ratios) - 1.0) > 1e-5:
        raise ConfigError(
            f"Dataset split ratios {ratios} must sum to 1.0 (got {sum(ratios):.6f})."
        )

    if not (0.0 < cfg.evaluation.iou_match_threshold <= 1.0):
        raise ConfigError("evaluation.iou_match_threshold must be in (0.0, 1.0].")
    if cfg.evaluation.benchmark_warmup_runs < 0:
        raise ConfigError("evaluation.benchmark_warmup_runs must be >= 0.")
    if cfg.evaluation.benchmark_timed_runs < 1:
        raise ConfigError("evaluation.benchmark_timed_runs must be >= 1.")

    return cfg


def _coerce_int_keys(mapping: dict[Any, Any]) -> dict[int, str]:
    out: dict[int, str] = {}
    for k, v in mapping.items():
        try:
            out[int(k)] = str(v)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid integer class ID key in coco_to_traffic_name: {k!r}") from exc
    return out


def load_config(path: str | Path = "configs/default.yaml") -> AppConfig:
    """Load YAML configuration from disk and validate all parameters."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise ConfigError(f"Configuration file not found: {cfg_path}")

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML configuration {cfg_path}: {exc}") from exc

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration root in {cfg_path} must be a YAML mapping.")

    known_sections = {
        "project",
        "model",
        "classes",
        "video",
        "dataset",
        "evaluation",
        "paths",
    }
    unknown = set(raw.keys()) - known_sections
    if unknown:
        raise ConfigError(f"Unknown top-level config sections: {sorted(unknown)}")

    project_raw = raw.get("project", {}) or {}
    model_raw = raw.get("model", {}) or {}
    classes_raw = raw.get("classes", {}) or {}
    video_raw = raw.get("video", {}) or {}
    dataset_raw = raw.get("dataset", {}) or {}
    eval_raw = raw.get("evaluation", {}) or {}
    paths_raw = raw.get("paths", {}) or {}

    try:
        project_cfg = ProjectConfig(**project_raw)
        model_cfg = ModelConfig(**model_raw)
        classes_kwargs = dict(classes_raw)
        if "coco_to_traffic_name" in classes_kwargs:
            classes_kwargs["coco_to_traffic_name"] = _coerce_int_keys(
                classes_kwargs["coco_to_traffic_name"]
            )
        classes_cfg = ClassesConfig(**classes_kwargs)
        video_cfg = VideoConfig(**video_raw)
        dataset_cfg = DatasetConfig(**dataset_raw)
        eval_cfg = EvaluationConfig(**eval_raw)
        paths_cfg = PathsConfig(**paths_raw)
    except TypeError as exc:
        raise ConfigError(f"Invalid configuration key or type in {cfg_path}: {exc}") from exc

    app_cfg = AppConfig(
        project=project_cfg,
        model=model_cfg,
        classes=classes_cfg,
        video=video_cfg,
        dataset=dataset_cfg,
        evaluation=eval_cfg,
        paths=paths_cfg,
    )
    return validate_config(app_cfg)
