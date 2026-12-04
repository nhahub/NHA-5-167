"""Modular YOLO object-detection pipeline for images, batches, and videos."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import time
from typing import Any, Callable, Iterable

import cv2
import numpy as np
from PIL import Image
import torch

from traffic_vision.classes import ClassMapping, TrafficClass
from traffic_vision.config import AppConfig, load_config
from traffic_vision.serialization import (
    BatchInferenceResult,
    BoundingBox,
    Detection,
    ImageInferenceResult,
    VideoInferenceResult,
)

# Ensure Ultralytics writes settings inside workspace/temp rather than failing in locked HOME dirs.
_DEFAULT_YOLO_CFG_DIR = Path.cwd() / ".ultralytics"
if "YOLO_CONFIG_DIR" not in os.environ:
    try:
        _DEFAULT_YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(_DEFAULT_YOLO_CFG_DIR)
    except OSError:
        pass

from ultralytics import YOLO  # noqa: E402


class InferenceInputError(ValueError):
    """Raised when an input image, directory, or video is invalid or unreadable."""


def resolve_device(requested_device: str = "auto") -> str:
    """Resolve runtime device ('auto', 'cpu', 'cuda:0', etc.)."""
    req = requested_device.strip().lower()
    if req == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested_device


def get_hardware_summary() -> dict[str, Any]:
    """Return actual hardware and runtime library details."""
    gpu_name = None
    vram_mb = None
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_mb = round(props.total_memory / (1024 * 1024), 1)
        except Exception:
            gpu_name = "CUDA GPU"
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "gpu_vram_mb": vram_mb,
    }


def resolve_weights_path(weights: str, models_dir: str | Path = "models") -> str:
    """Resolve weights file from explicit path, models_dir, or Ultralytics hub name."""
    w_path = Path(weights)
    if w_path.exists():
        return str(w_path)
    candidate = Path(models_dir) / weights
    if candidate.exists():
        return str(candidate)
    return weights


def _load_bgr_image(image_input: str | Path | np.ndarray | Image.Image | bytes) -> tuple[np.ndarray, str]:
    """Convert supported image inputs to an OpenCV BGR uint8 array."""
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists() or not path.is_file():
            raise InferenceInputError(f"Image file not found: {path}")
        if path.stat().st_size == 0:
            raise InferenceInputError(f"Image file is empty: {path}")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise InferenceInputError(f"Unable to decode image file: {path}")
        return img, path.name

    if isinstance(image_input, bytes):
        if not image_input:
            raise InferenceInputError("Empty image bytes provided.")
        arr = np.frombuffer(image_input, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise InferenceInputError("Unable to decode image from provided bytes.")
        return img, "uploaded_image"

    if isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr, getattr(image_input, "filename", None) or "pil_image"

    if isinstance(image_input, np.ndarray):
        if image_input.size == 0 or image_input.ndim not in (2, 3):
            raise InferenceInputError("NumPy image must be non-empty 2D or 3D array.")
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR), "ndarray_image"
        if image_input.shape[2] == 4:
            return cv2.cvtColor(image_input, cv2.COLOR_BGRA2BGR), "ndarray_image"
        return image_input.copy(), "ndarray_image"

    raise InferenceInputError(f"Unsupported image input type: {type(image_input).__name__}")


def draw_annotations(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    class_mapping: ClassMapping,
    show_labels: bool = True,
    show_confidence: bool = True,
    highlight_safety: bool = True,
) -> np.ndarray:
    """Draw crisp bounding boxes and readable class labels onto a BGR frame."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    scale = max(0.45, min(1.0, w / 1280.0))
    thickness = max(2, int(round(2.5 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        cls_info = class_mapping.get_by_canonical_id(det.class_id)
        color = cls_info.bgr_color if cls_info else (56, 204, 113)

        x1 = int(round(max(0, min(w - 1, det.bbox.x1))))
        y1 = int(round(max(0, min(h - 1, det.bbox.y1))))
        x2 = int(round(max(0, min(w - 1, det.bbox.x2))))
        y2 = int(round(max(0, min(h - 1, det.bbox.y2))))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        if highlight_safety and det.is_safety_critical:
            # Draw subtle corner ticks for safety-critical detections (pedestrians, signals, cyclists)
            tick = max(8, int(round(min(x2 - x1, y2 - y1) * 0.18)))
            tick = min(tick, 22)
            cv2.line(annotated, (x1, y1), (x1 + tick, y1), (255, 255, 255), thickness + 1)
            cv2.line(annotated, (x1, y1), (x1, y1 + tick), (255, 255, 255), thickness + 1)

        if not show_labels:
            continue

        label = det.class_name
        if show_confidence:
            label = f"{label} {det.confidence:.2f}"
        if highlight_safety and det.is_safety_critical:
            label = f"! {label}"

        (tw, th), baseline = cv2.getTextSize(label, font, scale, max(1, thickness - 1))
        pad_x = 6
        pad_y = 4
        box_y1 = max(0, y1 - th - baseline - 2 * pad_y)
        box_y2 = box_y1 + th + baseline + 2 * pad_y
        if y1 < th + baseline + 2 * pad_y:
            box_y1 = y1
            box_y2 = min(h, y1 + th + baseline + 2 * pad_y)
        box_x2 = min(w, x1 + tw + 2 * pad_x)

        cv2.rectangle(annotated, (x1, box_y1), (box_x2, box_y2), color, -1)
        # Choose dark or light text based on perceived luminance of BGR box color
        luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        text_color = (15, 23, 42) if luminance > 145 else (248, 250, 252)
        cv2.putText(
            annotated,
            label,
            (x1 + pad_x, box_y2 - baseline - pad_y),
            font,
            scale,
            text_color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return annotated


def _open_video_writer(
    output_path: Path, width: int, height: int, fps: float, preferred_codec: str = "mp4v"
) -> cv2.VideoWriter:
    """Create a VideoWriter, trying browser-friendly H.264 codecs before mp4v fallback."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if fps and fps > 1.0 and fps <= 120.0 else 25.0
    codecs = []
    for c in (preferred_codec, "avc1", "H264", "mp4v"):
        if c and c not in codecs:
            codecs.append(c)

    for codec in codecs:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, safe_fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Failed to open VideoWriter for {output_path} with codecs {codecs}")


@dataclass
class DetectorMetadata:
    weights_name: str
    resolved_weights_path: str
    device: str
    is_custom_dataset_model: bool
    supported_classes: list[str]
    model_raw_class_count: int


class YOLODetector:
    """Reusable YOLO detector separated from UI state."""

    def __init__(
        self,
        config: AppConfig,
        weights: str | None = None,
        device: str | None = None,
        class_mapping: ClassMapping | None = None,
    ) -> None:
        self.config = config
        requested_weights = weights or config.model.weights
        self.resolved_weights = resolve_weights_path(requested_weights, config.paths.models_dir)
        self.device = resolve_device(device or config.model.device)
        self.model = YOLO(self.resolved_weights)

        raw_names = getattr(self.model, "names", {}) or {}
        if isinstance(raw_names, list):
            raw_names = {i: n for i, n in enumerate(raw_names)}
        self.raw_names: dict[int, str] = {int(k): str(v) for k, v in raw_names.items()}

        if class_mapping is not None:
            self.class_mapping = class_mapping
            self.is_custom_model = False
        elif len(self.raw_names) == 80 and 0 in self.raw_names and self.raw_names[0] == "person":
            self.class_mapping = ClassMapping.from_config(config.classes)
            self.is_custom_model = False
        else:
            # Fine-tuned or custom-class weights: map directly from model's native names
            from traffic_vision.classes import DEFAULT_BGR_COLORS, bgr_to_hex

            safety_set = {s.lower() for s in config.classes.safety_critical_classes}
            items = []
            for idx, (cid, name) in enumerate(sorted(self.raw_names.items())):
                bgr = DEFAULT_BGR_COLORS[idx % len(DEFAULT_BGR_COLORS)]
                items.append(
                    TrafficClass(
                        canonical_id=cid,
                        name=name,
                        source_id=cid,
                        bgr_color=bgr,
                        hex_color=bgr_to_hex(bgr),
                        is_safety_critical=name.lower() in safety_set,
                    )
                )
            self.class_mapping = ClassMapping(items)
            self.is_custom_model = True

    @property
    def metadata(self) -> DetectorMetadata:
        return DetectorMetadata(
            weights_name=Path(self.resolved_weights).name,
            resolved_weights_path=self.resolved_weights,
            device=self.device,
            is_custom_dataset_model=self.is_custom_model,
            supported_classes=self.class_mapping.names,
            model_raw_class_count=len(self.raw_names),
        )

    def _parse_ultralytics_boxes(
        self,
        result: Any,
        frame_index: int | None = None,
    ) -> list[Detection]:
        detections: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for coords, conf, src_cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            cls_info = self.class_mapping.get_by_source_id(int(src_cls_id))
            if cls_info is None:
                continue
            x1, y1, x2, y2 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
            if x2 < x1 or y2 < y1:
                continue
            detections.append(
                Detection(
                    class_id=cls_info.canonical_id,
                    class_name=cls_info.name,
                    confidence=float(conf),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    is_safety_critical=cls_info.is_safety_critical,
                    frame_index=frame_index,
                    source_model_class_id=int(src_cls_id),
                )
            )
        return detections

    def predict_image(
        self,
        image_input: str | Path | np.ndarray | Image.Image | bytes,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        selected_classes: Iterable[str] | None = None,
        draw_boxes: bool = True,
        show_labels: bool = True,
        show_confidence: bool = True,
        save_annotated_path: str | Path | None = None,
    ) -> tuple[ImageInferenceResult, np.ndarray | None]:
        """Run object detection on a single image."""
        bgr, source_name = _load_bgr_image(image_input)
        h, w = bgr.shape[:2]

        conf_val = float(conf if conf is not None else self.config.model.confidence)
        iou_val = float(iou if iou is not None else self.config.model.iou_threshold)
        imgsz_val = int(imgsz if imgsz is not None else self.config.model.imgsz)
        filter_ids = self.class_mapping.filter_source_ids(selected_classes)
        if not filter_ids:
            # No classes selected -> return zero detections cleanly without error
            annotated = bgr.copy() if draw_boxes else None
            res = ImageInferenceResult(
                source_name=source_name,
                image_width=w,
                image_height=h,
                inference_ms=0.0,
                model_weights=Path(self.resolved_weights).name,
                device=self.device,
                confidence_threshold=conf_val,
                imgsz=imgsz_val,
                detections=[],
            )
            return res, annotated

        t0 = time.perf_counter()
        predict_kwargs: dict[str, Any] = {
            "source": bgr,
            "conf": conf_val,
            "iou": iou_val,
            "imgsz": imgsz_val,
            "classes": filter_ids,
            "max_det": self.config.model.max_detections,
            "device": self.device,
            "verbose": False,
        }
        if self.config.model.half_precision and self.device.startswith("cuda"):
            predict_kwargs["half"] = True
        raw_results = self.model.predict(**predict_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detections = self._parse_ultralytics_boxes(raw_results[0]) if raw_results else []

        annotated = None
        annotated_path_str = None
        if draw_boxes:
            annotated = draw_annotations(
                bgr,
                detections,
                self.class_mapping,
                show_labels=show_labels,
                show_confidence=show_confidence,
            )
            if save_annotated_path is not None:
                out_path = Path(save_annotated_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_path), annotated)
                annotated_path_str = str(out_path)

        result = ImageInferenceResult(
            source_name=source_name,
            image_width=w,
            image_height=h,
            inference_ms=elapsed_ms,
            model_weights=Path(self.resolved_weights).name,
            device=self.device,
            confidence_threshold=conf_val,
            imgsz=imgsz_val,
            detections=detections,
            annotated_image_path=annotated_path_str,
        )
        return result, annotated

    def predict_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path | None = None,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        selected_classes: Iterable[str] | None = None,
    ) -> BatchInferenceResult:
        """Run inference across all valid images in a directory."""
        dir_path = Path(input_dir)
        if not dir_path.exists() or not dir_path.is_dir():
            raise InferenceInputError(f"Batch input directory does not exist: {dir_path}")

        exts = {e.lower() for e in self.config.dataset.allowed_extensions}
        image_paths = sorted(
            p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
        if not image_paths:
            raise InferenceInputError(
                f"No supported images ({sorted(exts)}) found in {dir_path}."
            )

        out_path = Path(output_dir) if output_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        results: list[ImageInferenceResult] = []
        total_ms = 0.0
        for img_path in image_paths:
            save_img = (out_path / f"annotated_{img_path.name}") if out_path else None
            res, _ = self.predict_image(
                img_path,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                selected_classes=selected_classes,
                draw_boxes=out_path is not None,
                save_annotated_path=save_img,
            )
            results.append(res)
            total_ms += res.inference_ms

        batch_res = BatchInferenceResult(
            input_dir=str(dir_path),
            total_images=len(results),
            total_inference_ms=total_ms,
            model_weights=Path(self.resolved_weights).name,
            device=self.device,
            results=results,
        )
        if out_path is not None:
            (out_path / "batch_results.json").write_text(batch_res.to_json(), encoding="utf-8")
        return batch_res

    def predict_video(
        self,
        video_path: str | Path,
        output_video_path: str | Path | None = None,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        selected_classes: Iterable[str] | None = None,
        frame_stride: int | None = None,
        max_frames: int | None = None,
        show_labels: bool = True,
        show_confidence: bool = True,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VideoInferenceResult:
        """Process a video file frame-by-frame and optionally export an annotated MP4."""
        src_path = Path(video_path)
        if not src_path.exists() or not src_path.is_file():
            raise InferenceInputError(f"Video file not found: {src_path}")
        size_mb = src_path.stat().st_size / (1024 * 1024)
        if size_mb == 0:
            raise InferenceInputError(f"Video file is empty: {src_path}")
        if size_mb > self.config.video.max_upload_mb:
            raise InferenceInputError(
                f"Video file {src_path.name} ({size_mb:.1f} MB) exceeds limit of "
                f"{self.config.video.max_upload_mb} MB."
            )

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise InferenceInputError(f"Unable to open video stream: {src_path}")

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            stride = max(1, int(frame_stride or self.config.video.frame_stride))
            frame_limit = max(1, int(max_frames or self.config.video.max_frames))
            conf_val = float(conf if conf is not None else self.config.model.confidence)
            iou_val = float(iou if iou is not None else self.config.model.iou_threshold)
            imgsz_val = int(imgsz if imgsz is not None else self.config.model.imgsz)
            filter_ids = self.class_mapping.filter_source_ids(selected_classes)

            writer = None
            out_path_obj = Path(output_video_path) if output_video_path else None
            if out_path_obj is not None:
                effective_fps = max(1.0, (src_fps if src_fps > 0 else 25.0) / stride)
                writer = _open_video_writer(
                    out_path_obj,
                    width,
                    height,
                    effective_fps,
                    preferred_codec=self.config.video.output_codec,
                )

            all_detections: list[Detection] = []
            processed_count = 0
            source_idx = 0
            inference_times_ms: list[float] = []
            truncated = False
            t_start = time.perf_counter()

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if source_idx % stride == 0:
                    if processed_count >= frame_limit:
                        truncated = True
                        break
                    if filter_ids:
                        t0 = time.perf_counter()
                        vid_predict_kwargs: dict[str, Any] = {
                            "source": frame,
                            "conf": conf_val,
                            "iou": iou_val,
                            "imgsz": imgsz_val,
                            "classes": filter_ids,
                            "max_det": self.config.model.max_detections,
                            "device": self.device,
                            "verbose": False,
                        }
                        if self.config.model.half_precision and self.device.startswith("cuda"):
                            vid_predict_kwargs["half"] = True
                        raw_res = self.model.predict(**vid_predict_kwargs)
                        inference_times_ms.append((time.perf_counter() - t0) * 1000.0)
                        frame_dets = (
                            self._parse_ultralytics_boxes(raw_res[0], frame_index=source_idx)
                            if raw_res
                            else []
                        )
                    else:
                        frame_dets = []
                        inference_times_ms.append(0.0)

                    all_detections.extend(frame_dets)
                    if writer is not None:
                        annotated = draw_annotations(
                            frame,
                            frame_dets,
                            self.class_mapping,
                            show_labels=show_labels,
                            show_confidence=show_confidence,
                        )
                        writer.write(annotated)

                    processed_count += 1
                    if progress_callback is not None:
                        progress_callback(processed_count, min(total_frames // stride or frame_limit, frame_limit))
                source_idx += 1

            if writer is not None:
                writer.release()

            total_ms = (time.perf_counter() - t_start) * 1000.0
            mean_inf_ms = float(np.mean(inference_times_ms)) if inference_times_ms else 0.0
            processed_fps = (processed_count / (total_ms / 1000.0)) if total_ms > 0 and processed_count > 0 else 0.0

            return VideoInferenceResult(
                source_name=src_path.name,
                frame_width=width,
                frame_height=height,
                source_fps=src_fps,
                total_source_frames=total_frames or source_idx,
                processed_frames=processed_count,
                frame_stride=stride,
                total_processing_ms=total_ms,
                mean_frame_inference_ms=mean_inf_ms,
                processed_fps=processed_fps,
                model_weights=Path(self.resolved_weights).name,
                device=self.device,
                confidence_threshold=conf_val,
                imgsz=imgsz_val,
                detections=all_detections,
                annotated_video_path=str(out_path_obj) if out_path_obj else None,
                truncated=truncated,
            )
        finally:
            cap.release()

    def benchmark_speed(
        self,
        image_input: str | Path | np.ndarray,
        warmup_runs: int = 5,
        timed_runs: int = 30,
        imgsz: int | None = None,
        conf: float | None = None,
    ) -> dict[str, Any]:
        """Measure genuine inference latency (p50, p95, mean) and throughput FPS."""
        bgr, source_name = _load_bgr_image(image_input)
        imgsz_val = int(imgsz if imgsz is not None else self.config.model.imgsz)
        conf_val = float(conf if conf is not None else self.config.model.confidence)
        filter_ids = self.class_mapping.source_ids

        for _ in range(max(0, warmup_runs)):
            self.model.predict(
                source=bgr,
                conf=conf_val,
                imgsz=imgsz_val,
                classes=filter_ids,
                device=self.device,
                verbose=False,
            )
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()

        latencies_ms: list[float] = []
        for _ in range(max(1, timed_runs)):
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.model.predict(
                source=bgr,
                conf=conf_val,
                imgsz=imgsz_val,
                classes=filter_ids,
                device=self.device,
                verbose=False,
            )
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.array(latencies_ms, dtype=float)
        mean_ms = float(np.mean(arr))
        return {
            "weights": Path(self.resolved_weights).name,
            "device": self.device,
            "imgsz": imgsz_val,
            "confidence": conf_val,
            "warmup_runs": warmup_runs,
            "timed_runs": len(latencies_ms),
            "sample_image": source_name,
            "mean_latency_ms": round(mean_ms, 3),
            "p50_latency_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
            "min_latency_ms": round(float(np.min(arr)), 3),
            "max_latency_ms": round(float(np.max(arr)), 3),
            "processed_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
            "hardware": get_hardware_summary(),
        }


def load_detector(
    config_path: str | Path = "configs/default.yaml",
    weights: str | None = None,
    device: str | None = None,
    class_mapping: ClassMapping | None = None,
) -> YOLODetector:
    """Convenience factory to load configuration and initialize YOLODetector."""
    cfg = load_config(config_path)
    return YOLODetector(config=cfg, weights=weights, device=device, class_mapping=class_mapping)
