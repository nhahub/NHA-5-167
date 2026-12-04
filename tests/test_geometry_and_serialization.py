"""Tests for bounding box geometry conversion, validation, and result serialization."""

import json
import pytest

from traffic_vision.serialization import (
    BoundingBox,
    Detection,
    GeometryError,
    ImageInferenceResult,
    validate_normalized_yolo_box,
)


def test_bbox_conversions_roundtrip() -> None:
    box = BoundingBox(x1=100.0, y1=50.0, x2=300.0, y2=250.0)
    assert box.to_xywh() == (100.0, 50.0, 200.0, 200.0)
    cx, cy, w, h = box.to_normalized_cxcywh(image_width=1000, image_height=500)
    assert cx == pytest.approx(0.20)
    assert cy == pytest.approx(0.30)
    assert w == pytest.approx(0.20)
    assert h == pytest.approx(0.40)

    reconstructed = BoundingBox.from_normalized_cxcywh(cx, cy, w, h, 1000, 500)
    assert reconstructed.x1 == pytest.approx(100.0)
    assert reconstructed.y1 == pytest.approx(50.0)
    assert reconstructed.x2 == pytest.approx(300.0)
    assert reconstructed.y2 == pytest.approx(250.0)


def test_bbox_invalid_corners_and_range_validation() -> None:
    with pytest.raises(GeometryError):
        BoundingBox(x1=50.0, y1=10.0, x2=20.0, y2=40.0)

    issues = validate_normalized_yolo_box(cx=0.95, cy=0.5, w=0.2, h=0.2)
    assert any("extend outside" in msg for msg in issues)

    issues_neg = validate_normalized_yolo_box(cx=0.5, cy=0.5, w=0.0, h=0.2)
    assert any("out of (0, 1]" in msg for msg in issues_neg)

    with pytest.raises(GeometryError):
        BoundingBox.from_normalized_cxcywh(1.2, 0.5, 0.1, 0.1, 640, 480)


def test_bbox_iou_and_clip() -> None:
    a = BoundingBox(0, 0, 100, 100)
    b = BoundingBox(50, 0, 150, 100)
    assert a.iou(b) == pytest.approx(1.0 / 3.0)
    clipped = BoundingBox(-10, -5, 700, 500).clip(640, 480)
    assert clipped.to_xyxy() == (0.0, 0.0, 640.0, 480.0)


def test_detection_serialization_json_and_csv() -> None:
    det = Detection(
        class_id=0,
        class_name="person",
        confidence=0.91234,
        bbox=BoundingBox(10.0, 20.0, 60.0, 120.0),
        is_safety_critical=True,
        frame_index=4,
        source_model_class_id=0,
    )
    res = ImageInferenceResult(
        source_name="frame_04.jpg",
        image_width=640,
        image_height=480,
        inference_ms=12.345,
        model_weights="yolo11n.pt",
        device="cpu",
        confidence_threshold=0.25,
        imgsz=640,
        detections=[det],
    )
    payload = json.loads(res.to_json())
    assert payload["total_detections"] == 1
    assert payload["class_counts"] == {"person": 1}
    assert payload["detections"][0]["confidence"] == pytest.approx(0.9123)
    csv_text = res.to_csv()
    assert "class_name,confidence,safety_critical" in csv_text
    assert "person,0.9123,True" in csv_text
