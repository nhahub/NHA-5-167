"""Tests for YOLO dataset validation, splitting, and leakage prevention."""

from pathlib import Path
import numpy as np
import cv2
import pytest

from traffic_vision.dataset import (
    DatasetValidationError,
    prepare_yolo_dataset,
    split_records_leakage_aware,
    validate_yolo_dataset,
    verify_no_split_leakage,
)


def _write_dummy_image(path: Path, color: int = 128, w: int = 160, h: int = 120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), color, dtype=np.uint8)
    # Add unique pixel pattern based on color to distinguish hashes
    img[0, 0] = [color % 255, (color * 3) % 255, (color * 7) % 255]
    cv2.imwrite(str(path), img)


def test_dataset_validation_catches_errors(tmp_path: Path) -> None:
    class_names = ["person", "car"]
    raw = tmp_path / "raw"
    _write_dummy_image(raw / "images" / "valid.jpg", color=10)
    (raw / "labels").mkdir(parents=True, exist_ok=True)
    (raw / "labels" / "valid.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Missing label
    _write_dummy_image(raw / "images" / "missing_lbl.jpg", color=20)

    # Invalid class ID & out-of-range box
    _write_dummy_image(raw / "images" / "bad_lbl.jpg", color=30)
    (raw / "labels" / "bad_lbl.txt").write_text("5 0.5 0.5 0.2 0.2\n0 0.99 0.5 0.5 0.2\n", encoding="utf-8")

    report, records = validate_yolo_dataset(raw, class_names=class_names)
    assert report.is_valid is False
    assert report.error_count >= 3
    categories = {i.category for i in report.issues}
    assert "missing_label" in categories
    assert "invalid_class_id" in categories
    assert "out_of_range_box" in categories
    assert len(records) == 1


def test_leakage_aware_split_keeps_camera_session_frames_together(tmp_path: Path) -> None:
    class_names = ["person", "car"]
    raw = tmp_path / "raw_sessions"
    (raw / "labels").mkdir(parents=True, exist_ok=True)

    # 3 distinct camera sessions with multiple frames each + 1 duplicate image
    for cam in ("camA", "camB", "camC", "camD"):
        for f in range(3):
            stem = f"{cam}_frame{f:03d}"
            _write_dummy_image(raw / "images" / f"{stem}.png", color=hash(stem) % 200 + 1)
            (raw / "labels" / f"{stem}.txt").write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    report, records = validate_yolo_dataset(raw, class_names=class_names)
    assert report.is_valid is True
    assert report.unique_source_groups == 4

    splits = split_records_leakage_aware(records, 0.5, 0.25, 0.25, seed=42)
    assert verify_no_split_leakage(splits) == []

    # Determinism check
    splits_repeat = split_records_leakage_aware(records, 0.5, 0.25, 0.25, seed=42)
    assert [r.image_path.name for r in splits["train"]] == [
        r.image_path.name for r in splits_repeat["train"]
    ]


def test_stratified_split_distributes_scarce_classes(tmp_path: Path) -> None:
    class_names = ["person", "stop sign"]
    raw = tmp_path / "raw_strat"
    (raw / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(12):
        stem = f"scene_{i:02d}"
        _write_dummy_image(raw / "images" / f"{stem}.png", color=i * 15 + 10)
        # Put scarce 'stop sign' (class 1) in 4 scenes, 'person' (class 0) in all 12
        lines = ["0 0.5 0.5 0.2 0.2"]
        if i < 4:
            lines.append("1 0.2 0.2 0.1 0.1")
        (raw / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _, records = validate_yolo_dataset(raw, class_names=class_names)
    splits = split_records_leakage_aware(records, 0.5, 0.25, 0.25, seed=42)
    assert verify_no_split_leakage(splits) == []
    # Every split should receive at least one 'stop sign' instance
    for split_name in ("train", "val", "test"):
        cls1_count = sum(1 for r in splits[split_name] for b in r.boxes if b[0] == 1)
        assert cls1_count >= 1, f"Expected scarce class 1 in {split_name}"


def test_prepare_yolo_dataset_materializes_files(tmp_path: Path) -> None:
    class_names = ["person", "car"]
    raw = tmp_path / "raw"
    out = tmp_path / "processed"
    (raw / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(10):
        stem = f"scene_{i:02d}"
        _write_dummy_image(raw / "images" / f"{stem}.png", color=i * 20 + 5)
        (raw / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")

    manifest = prepare_yolo_dataset(raw, out, class_names, 0.6, 0.2, 0.2, seed=42)
    assert manifest["leakage_verified"] is True
    assert (out / "dataset.yaml").exists()
    assert (out / "manifest.json").exists()
    assert sum(s["images"] for s in manifest["splits"].values()) == 10

    with pytest.raises(DatasetValidationError):
        prepare_yolo_dataset(tmp_path / "nonexistent", out, class_names)
