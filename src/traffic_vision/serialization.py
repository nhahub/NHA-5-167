"""Bounding box geometry conversions and structured detection serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import io
import json
from typing import Any


class GeometryError(ValueError):
    """Raised when bounding box coordinates or dimensions are invalid."""


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise GeometryError(
                f"Invalid bounding box corners: x1={self.x1}, y1={self.y1}, x2={self.x2}, y2={self.y2}"
            )

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def to_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def to_xywh(self) -> tuple[float, float, float, float]:
        """Convert to top-left (x, y, width, height) in pixels."""
        return (self.x1, self.y1, self.width, self.height)

    def to_normalized_cxcywh(
        self, image_width: int, image_height: int
    ) -> tuple[float, float, float, float]:
        """Convert to YOLO normalized (cx, cy, w, h) in [0, 1]."""
        if image_width <= 0 or image_height <= 0:
            raise GeometryError(
                f"Image dimensions must be positive, got ({image_width}, {image_height})."
            )
        cx = ((self.x1 + self.x2) / 2.0) / image_width
        cy = ((self.y1 + self.y2) / 2.0) / image_height
        w = self.width / image_width
        h = self.height / image_height
        return (cx, cy, w, h)

    @classmethod
    def from_normalized_cxcywh(
        cls,
        cx: float,
        cy: float,
        w: float,
        h: float,
        image_width: int,
        image_height: int,
        validate_bounds: bool = True,
    ) -> "BoundingBox":
        """Create pixel BoundingBox from YOLO normalized (cx, cy, w, h)."""
        if image_width <= 0 or image_height <= 0:
            raise GeometryError(
                f"Image dimensions must be positive, got ({image_width}, {image_height})."
            )
        if validate_bounds:
            issues = validate_normalized_yolo_box(cx, cy, w, h)
            if issues:
                raise GeometryError("; ".join(issues))

        half_w = (w * image_width) / 2.0
        half_h = (h * image_height) / 2.0
        center_x = cx * image_width
        center_y = cy * image_height
        return cls(
            x1=center_x - half_w,
            y1=center_y - half_h,
            x2=center_x + half_w,
            y2=center_y + half_h,
        )

    def clip(self, image_width: int, image_height: int) -> "BoundingBox":
        if image_width <= 0 or image_height <= 0:
            raise GeometryError("Image dimensions must be positive.")
        x1 = min(max(0.0, self.x1), float(image_width))
        y1 = min(max(0.0, self.y1), float(image_height))
        x2 = min(max(0.0, self.x2), float(image_width))
        y2 = min(max(0.0, self.y2), float(image_height))
        if x2 < x1:
            x2 = x1
        if y2 < y1:
            y2 = y1
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def iou(self, other: "BoundingBox") -> float:
        inter_x1 = max(self.x1, other.x1)
        inter_y1 = max(self.y1, other.y1)
        inter_x2 = min(self.x2, other.x2)
        inter_y2 = min(self.y2, other.y2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        union_area = self.area + other.area - inter_area
        if union_area <= 0.0:
            return 0.0
        return inter_area / union_area


def validate_normalized_yolo_box(
    cx: float,
    cy: float,
    w: float,
    h: float,
    tolerance: float = 1e-4,
) -> list[str]:
    """Validate normalized YOLO (cx, cy, w, h) coordinates and bounds."""
    issues: list[str] = []
    for name, val in (("cx", cx), ("cy", cy), ("w", w), ("h", h)):
        if val != val:  # NaN check
            issues.append(f"{name} is NaN")
    if issues:
        return issues

    if not (-tolerance <= cx <= 1.0 + tolerance):
        issues.append(f"cx={cx:.6f} out of [0, 1]")
    if not (-tolerance <= cy <= 1.0 + tolerance):
        issues.append(f"cy={cy:.6f} out of [0, 1]")
    if w <= 0.0 or w > 1.0 + tolerance:
        issues.append(f"w={w:.6f} out of (0, 1]")
    if h <= 0.0 or h > 1.0 + tolerance:
        issues.append(f"h={h:.6f} out of (0, 1]")

    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    if x1 < -tolerance or y1 < -tolerance or x2 > 1.0 + tolerance or y2 > 1.0 + tolerance:
        issues.append(
            f"box edges ({x1:.4f}, {y1:.4f}, {x2:.4f}, {y2:.4f}) extend outside [0, 1]"
        )
    return issues


@dataclass(frozen=True)
class Detection:
    """Single detected object."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    is_safety_critical: bool = False
    frame_index: int | None = None
    source_model_class_id: int | None = None

    def to_flat_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "class_id": self.class_id,
            "source_model_class_id": self.source_model_class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "safety_critical": self.is_safety_critical,
            "x1": round(float(self.bbox.x1), 2),
            "y1": round(float(self.bbox.y1), 2),
            "x2": round(float(self.bbox.x2), 2),
            "y2": round(float(self.bbox.y2), 2),
            "width": round(float(self.bbox.width), 2),
            "height": round(float(self.bbox.height), 2),
        }


@dataclass
class ImageInferenceResult:
    source_name: str
    image_width: int
    image_height: int
    inference_ms: float
    model_weights: str
    device: str
    confidence_threshold: float
    imgsz: int
    detections: list[Detection] = field(default_factory=list)
    annotated_image_path: str | None = None

    @property
    def total_detections(self) -> int:
        return len(self.detections)

    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for det in self.detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts

    def to_records(self) -> list[dict[str, Any]]:
        return [d.to_flat_dict() for d in self.detections]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "inference_ms": round(float(self.inference_ms), 3),
            "model_weights": self.model_weights,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "imgsz": self.imgsz,
            "total_detections": self.total_detections,
            "class_counts": self.class_counts(),
            "annotated_image_path": self.annotated_image_path,
            "detections": self.to_records(),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_csv(self) -> str:
        return records_to_csv(self.to_records())


@dataclass
class VideoInferenceResult:
    source_name: str
    frame_width: int
    frame_height: int
    source_fps: float
    total_source_frames: int
    processed_frames: int
    frame_stride: int
    total_processing_ms: float
    mean_frame_inference_ms: float
    processed_fps: float
    model_weights: str
    device: str
    confidence_threshold: float
    imgsz: int
    detections: list[Detection] = field(default_factory=list)
    annotated_video_path: str | None = None
    truncated: bool = False

    @property
    def total_detections(self) -> int:
        return len(self.detections)

    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for det in self.detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts

    def to_records(self) -> list[dict[str, Any]]:
        return [d.to_flat_dict() for d in self.detections]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "source_fps": round(float(self.source_fps), 3),
            "total_source_frames": self.total_source_frames,
            "processed_frames": self.processed_frames,
            "frame_stride": self.frame_stride,
            "total_processing_ms": round(float(self.total_processing_ms), 3),
            "mean_frame_inference_ms": round(float(self.mean_frame_inference_ms), 3),
            "processed_fps": round(float(self.processed_fps), 3),
            "model_weights": self.model_weights,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "imgsz": self.imgsz,
            "truncated": self.truncated,
            "total_detections": self.total_detections,
            "class_counts": self.class_counts(),
            "annotated_video_path": self.annotated_video_path,
            "detections": self.to_records(),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_csv(self) -> str:
        return records_to_csv(self.to_records())


@dataclass
class BatchInferenceResult:
    input_dir: str
    total_images: int
    total_inference_ms: float
    model_weights: str
    device: str
    results: list[ImageInferenceResult] = field(default_factory=list)

    @property
    def total_detections(self) -> int:
        return sum(r.total_detections for r in self.results)

    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.results:
            for k, v in r.class_counts().items():
                counts[k] = counts.get(k, 0) + v
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dir": self.input_dir,
            "total_images": self.total_images,
            "total_detections": self.total_detections,
            "total_inference_ms": round(float(self.total_inference_ms), 3),
            "model_weights": self.model_weights,
            "device": self.device,
            "class_counts": self.class_counts(),
            "images": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def records_to_csv(records: list[dict[str, Any]]) -> str:
    if not records:
        return "frame_index,class_id,source_model_class_id,class_name,confidence,safety_critical,x1,y1,x2,y2,width,height\n"
    buf = io.StringIO()
    fieldnames = list(asdict_keys(records[0]))
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def asdict_keys(record: dict[str, Any]) -> list[str]:
    return list(record.keys())
