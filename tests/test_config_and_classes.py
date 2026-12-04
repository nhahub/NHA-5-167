"""Tests for configuration loading, validation, and class mapping."""

from pathlib import Path
import pytest

from traffic_vision.classes import ClassMapping
from traffic_vision.config import ConfigError, load_config


def test_load_default_config() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.project.random_seed == 42
    assert cfg.model.imgsz == 640
    assert 0.0 < cfg.model.confidence <= 1.0
    assert len(cfg.classes.selected_coco_ids) == 8


def test_invalid_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "override_line, error_match",
    [
        ("  confidence: 1.5", "model.confidence"),
        ("  confidence: 0.0", "model.confidence"),
        ("  imgsz: 641", "divisible by 32"),
        ("  device: invalid_gpu", "Invalid model.device"),
        ("  iou_threshold: -0.1", "model.iou_threshold"),
    ],
)
def test_invalid_model_settings_raise_config_error(
    tmp_path: Path, override_line: str, error_match: str
) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(f"model:\n{override_line}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=error_match):
        load_config(bad_yaml)


def test_invalid_split_ratios_raise_config_error(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_split.yaml"
    bad_yaml.write_text(
        "dataset:\n  train_ratio: 0.8\n  val_ratio: 0.2\n  test_ratio: 0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="sum to 1.0"):
        load_config(bad_yaml)


def test_class_mapping_roundtrip_and_filtering() -> None:
    cfg = load_config("configs/default.yaml")
    mapping = ClassMapping.from_config(cfg.classes)
    assert mapping.names == [
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
        "traffic light",
        "stop sign",
    ]
    assert mapping.get_by_source_id(9).name == "traffic light"
    assert mapping.get_by_source_id(11).is_safety_critical is True
    assert mapping.get_by_source_id(2).is_safety_critical is False
    assert mapping.filter_source_ids(["car", "person"]) == [0, 2]
    assert mapping.filter_source_ids([]) == []
