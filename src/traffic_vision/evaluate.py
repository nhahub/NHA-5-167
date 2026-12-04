"""Genuine model evaluation, confusion matrix, FP/FN error analysis, and reporting."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from traffic_vision.detector import YOLODetector, get_hardware_summary
from traffic_vision.serialization import BoundingBox


@dataclass
class GroundTruthBox:
    class_id: int
    class_name: str
    bbox: BoundingBox


@dataclass
class ErrorExample:
    error_type: str  # "false_positive" | "false_negative"
    image_name: str
    class_name: str
    confidence: float | None
    bbox: list[float]
    max_iou_same_class: float
    likely_cause: str


@dataclass
class ClassMetric:
    class_id: int
    class_name: str
    ground_truth_count: int
    prediction_count: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    ap50: float
    ap50_95: float


@dataclass
class EvaluationReport:
    run_id: str
    timestamp_utc: str
    dataset_dir: str
    split: str
    model_weights: str
    device: str
    imgsz: int
    confidence_threshold: float
    iou_nms_threshold: float
    iou_match_threshold: float
    images_evaluated: int
    total_ground_truths: int
    total_predictions: int
    precision: float
    recall: float
    f1: float
    map50: float
    map50_95: float
    per_class: list[ClassMetric]
    confusion_matrix_labels: list[str]
    confusion_matrix: list[list[int]]
    fp_cause_breakdown: dict[str, int]
    fn_cause_breakdown: dict[str, int]
    classes_with_gt: list[str] = field(default_factory=list)
    classes_without_gt: list[str] = field(default_factory=list)
    error_examples: list[ErrorExample] = field(default_factory=list)
    hardware: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp_utc": self.timestamp_utc,
            "dataset_dir": self.dataset_dir,
            "split": self.split,
            "model_weights": self.model_weights,
            "device": self.device,
            "imgsz": self.imgsz,
            "confidence_threshold": self.confidence_threshold,
            "iou_nms_threshold": self.iou_nms_threshold,
            "iou_match_threshold": self.iou_match_threshold,
            "images_evaluated": self.images_evaluated,
            "total_ground_truths": self.total_ground_truths,
            "total_predictions": self.total_predictions,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "map50": round(self.map50, 4),
            "map50_95": round(self.map50_95, 4),
            "classes_with_gt": self.classes_with_gt,
            "classes_without_gt": self.classes_without_gt,
            "per_class": [asdict(c) for c in self.per_class],
            "confusion_matrix_labels": self.confusion_matrix_labels,
            "confusion_matrix": self.confusion_matrix,
            "fp_cause_breakdown": self.fp_cause_breakdown,
            "fn_cause_breakdown": self.fn_cause_breakdown,
            "error_examples": [asdict(e) for e in self.error_examples],
            "hardware": self.hardware,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using continuous all-point interpolation (COCO/VOC2010+)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _load_ground_truth_for_image(
    label_path: Path,
    img_w: int,
    img_h: int,
    class_names: list[str],
) -> list[GroundTruthBox]:
    if not label_path.exists():
        return []
    gts: list[GroundTruthBox] = []
    for raw_line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        if not (0 <= cid < len(class_names)):
            continue
        cx, cy, w, h = map(float, parts[1:])
        bbox = BoundingBox.from_normalized_cxcywh(
            cx, cy, w, h, img_w, img_h, validate_bounds=False
        ).clip(img_w, img_h)
        gts.append(GroundTruthBox(class_id=cid, class_name=class_names[cid], bbox=bbox))
    return gts


def _classify_fp_cause(
    pred_bbox: BoundingBox,
    img_gts: list[GroundTruthBox],
    pred_class_id: int,
    iou_thresh: float,
) -> tuple[str, float]:
    max_same_iou = 0.0
    max_other_iou = 0.0
    for gt in img_gts:
        iou_val = pred_bbox.iou(gt.bbox)
        if gt.class_id == pred_class_id:
            max_same_iou = max(max_same_iou, iou_val)
        else:
            max_other_iou = max(max_other_iou, iou_val)

    if max_other_iou >= iou_thresh:
        return "class_confusion", max_same_iou
    if max_same_iou >= 0.15:
        return "localization_or_duplicate", max_same_iou
    if pred_bbox.area < 32 * 32:
        return "small_background_false_alarm", max_same_iou
    return "background_false_alarm", max_same_iou


def _classify_fn_cause(
    gt_bbox: BoundingBox,
    img_preds: list[tuple[int, float, BoundingBox]],
    gt_class_id: int,
    img_w: int,
    img_h: int,
    iou_thresh: float,
) -> tuple[str, float]:
    max_same_iou = 0.0
    max_other_iou = 0.0
    for pcid, _, pbox in img_preds:
        iou_val = gt_bbox.iou(pbox)
        if pcid == gt_class_id:
            max_same_iou = max(max_same_iou, iou_val)
        else:
            max_other_iou = max(max_other_iou, iou_val)

    rel_area = gt_bbox.area / max(1.0, float(img_w * img_h))
    if max_other_iou >= iou_thresh:
        return "misclassified_as_other_class", max_same_iou
    if max_same_iou >= 0.15:
        return "poor_localization_below_iou", max_same_iou
    if rel_area < 0.005 or gt_bbox.width < 24 or gt_bbox.height < 24:
        return "small_or_distant_object", max_same_iou
    return "missed_object", max_same_iou


def evaluate_detector_on_split(
    detector: YOLODetector,
    dataset_dir: str | Path,
    split: str = "val",
    conf: float | None = None,
    iou_nms: float | None = None,
    imgsz: int | None = None,
    iou_match_threshold: float = 0.50,
    run_id: str | None = None,
    max_error_examples: int = 25,
    error_vis_dir: str | Path | None = None,
) -> EvaluationReport:
    """Evaluate detector on a labeled YOLO split (train/val/test) and analyze FP/FN."""
    ds_root = Path(dataset_dir)
    img_dir = ds_root / "images" / split
    lbl_dir = ds_root / "labels" / split
    if not img_dir.exists():
        raise FileNotFoundError(f"Split images directory not found: {img_dir}")

    exts = {e.lower() for e in detector.config.dataset.allowed_extensions}
    image_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not image_paths:
        raise ValueError(f"No images found in {img_dir}")

    classes = detector.class_mapping.classes
    class_names = [c.name for c in classes]
    id_to_idx = {c.canonical_id: i for i, c in enumerate(classes)}
    num_classes = len(classes)

    conf_val = float(conf if conf is not None else detector.config.model.confidence)
    iou_val = float(iou_nms if iou_nms is not None else detector.config.model.iou_threshold)
    imgsz_val = int(imgsz if imgsz is not None else detector.config.model.imgsz)

    # Collect per-image GT and predictions
    # For AP calculation we also evaluate at low score floor (0.001) separately from operating threshold!
    gts_by_img: dict[str, list[GroundTruthBox]] = {}
    preds_op_by_img: dict[str, list[tuple[int, float, BoundingBox]]] = {}
    preds_ap_by_class: dict[int, list[tuple[str, float, BoundingBox]]] = defaultdict(list)
    gt_ap_by_class_img: dict[tuple[int, str], list[BoundingBox]] = defaultdict(list)
    img_dims: dict[str, tuple[int, int]] = {}

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        img_name = img_path.name
        img_dims[img_name] = (w, h)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gts = _load_ground_truth_for_image(lbl_path, w, h, class_names)
        gts_by_img[img_name] = gts
        for gt in gts:
            gt_ap_by_class_img[(gt.class_id, img_name)].append(gt.bbox)

        # Operating point predictions (at requested conf)
        op_res, _ = detector.predict_image(
            img,
            conf=conf_val,
            iou=iou_val,
            imgsz=imgsz_val,
            draw_boxes=False,
        )
        preds_op_by_img[img_name] = [
            (d.class_id, d.confidence, d.bbox) for d in op_res.detections
        ]

        # Low-threshold predictions for PR-curve AP50 / AP50-95 (COCO standard 0.001 floor)
        ap_res, _ = detector.predict_image(
            img,
            conf=min(0.001, conf_val),
            iou=iou_val,
            imgsz=imgsz_val,
            draw_boxes=False,
        )
        for d in ap_res.detections:
            preds_ap_by_class[d.class_id].append((img_name, d.confidence, d.bbox))

    # Confusion matrix (rows = GT + background, cols = Pred + background)
    bg_idx = num_classes
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=int)

    tp_per_cls: Counter[int] = Counter()
    fp_per_cls: Counter[int] = Counter()
    fn_per_cls: Counter[int] = Counter()
    gt_per_cls: Counter[int] = Counter()
    pred_per_cls: Counter[int] = Counter()

    fp_causes: Counter[str] = Counter()
    fn_causes: Counter[str] = Counter()
    error_examples: list[ErrorExample] = []

    vis_dir_path = Path(error_vis_dir) if error_vis_dir else None
    if vis_dir_path:
        vis_dir_path.mkdir(parents=True, exist_ok=True)
    saved_vis_count = 0

    for img_path in image_paths:
        img_name = img_path.name
        if img_name not in gts_by_img:
            continue
        w, h = img_dims[img_name]
        gts = gts_by_img[img_name]
        preds = sorted(preds_op_by_img[img_name], key=lambda x: x[1], reverse=True)

        for gt in gts:
            gt_per_cls[gt.class_id] += 1
        for pcid, _, _ in preds:
            pred_per_cls[pcid] += 1

        # Greedy IoU matching: first match same-class GTs, then cross-class for confusion matrix
        matched_gt_indices: set[int] = set()
        matched_pred_indices: set[int] = set()

        for p_idx, (pcid, pconf, pbox) in enumerate(preds):
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, gt in enumerate(gts):
                if g_idx in matched_gt_indices or gt.class_id != pcid:
                    continue
                iou_v = pbox.iou(gt.bbox)
                if iou_v >= iou_match_threshold and iou_v > best_iou:
                    best_iou = iou_v
                    best_gt_idx = g_idx
            if best_gt_idx >= 0:
                matched_gt_indices.add(best_gt_idx)
                matched_pred_indices.add(p_idx)
                tp_per_cls[pcid] += 1
                c_i = id_to_idx[pcid]
                cm[c_i, c_i] += 1

        img_fp_boxes: list[tuple[str, BoundingBox, float]] = []
        img_fn_boxes: list[tuple[str, BoundingBox]] = []

        # Remaining unmatched predictions -> False Positives (check cross-class confusion for CM)
        for p_idx, (pcid, pconf, pbox) in enumerate(preds):
            if p_idx in matched_pred_indices:
                continue
            fp_per_cls[pcid] += 1
            cause, max_same_iou = _classify_fp_cause(pbox, gts, pcid, iou_match_threshold)
            fp_causes[cause] += 1

            best_other_iou = 0.0
            best_other_gt_idx = -1
            for g_idx, gt in enumerate(gts):
                if g_idx in matched_gt_indices:
                    continue
                iou_v = pbox.iou(gt.bbox)
                if iou_v >= iou_match_threshold and iou_v > best_other_iou:
                    best_other_iou = iou_v
                    best_other_gt_idx = g_idx
            p_col = id_to_idx[pcid]
            if best_other_gt_idx >= 0:
                gt_row = id_to_idx[gts[best_other_gt_idx].class_id]
                cm[gt_row, p_col] += 1
            else:
                cm[bg_idx, p_col] += 1

            cname = class_names[id_to_idx[pcid]]
            img_fp_boxes.append((cname, pbox, pconf))
            if len(error_examples) < max_error_examples:
                error_examples.append(
                    ErrorExample(
                        error_type="false_positive",
                        image_name=img_name,
                        class_name=cname,
                        confidence=round(pconf, 4),
                        bbox=[round(v, 1) for v in pbox.to_xyxy()],
                        max_iou_same_class=round(max_same_iou, 4),
                        likely_cause=cause,
                    )
                )

        # Remaining unmatched GTs -> False Negatives
        for g_idx, gt in enumerate(gts):
            if g_idx in matched_gt_indices:
                continue
            fn_per_cls[gt.class_id] += 1
            cause, max_same_iou = _classify_fn_cause(
                gt.bbox, preds, gt.class_id, w, h, iou_match_threshold
            )
            fn_causes[cause] += 1
            cm[id_to_idx[gt.class_id], bg_idx] += 1
            img_fn_boxes.append((gt.class_name, gt.bbox))
            if len(error_examples) < max_error_examples:
                error_examples.append(
                    ErrorExample(
                        error_type="false_negative",
                        image_name=img_name,
                        class_name=gt.class_name,
                        confidence=None,
                        bbox=[round(v, 1) for v in gt.bbox.to_xyxy()],
                        max_iou_same_class=round(max_same_iou, 4),
                        likely_cause=cause,
                    )
                )

        if vis_dir_path and (img_fp_boxes or img_fn_boxes) and saved_vis_count < 6:
            vis = cv2.imread(str(img_path))
            if vis is not None:
                for cname, box, pconf in img_fp_boxes:
                    x1, y1, x2, y2 = map(int, box.to_xyxy())
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 235), 2)
                    cv2.putText(
                        vis,
                        f"FP:{cname} {pconf:.2f}",
                        (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 235),
                        2,
                    )
                for cname, box in img_fn_boxes:
                    x1, y1, x2, y2 = map(int, box.to_xyxy())
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
                    cv2.putText(
                        vis,
                        f"FN:{cname}",
                        (x1, min(h - 6, y2 + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 200, 255),
                        2,
                    )
                cv2.imwrite(str(vis_dir_path / f"errors_{img_name}"), vis)
                saved_vis_count += 1

    # Compute per-class AP50 and AP50-95 across IoU thresholds [0.50, ..., 0.95]
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    per_class_metrics: list[ClassMetric] = []
    ap50_values: list[float] = []
    ap50_95_values: list[float] = []

    for cls in classes:
        cid = cls.canonical_id
        gt_total = gt_per_cls[cid]
        pred_total = pred_per_cls[cid]
        tp = tp_per_cls[cid]
        fp = fp_per_cls[cid]
        fn = fn_per_cls[cid]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        aps_by_iou: list[float] = []
        cls_preds = sorted(preds_ap_by_class[cid], key=lambda x: x[1], reverse=True)
        if gt_total > 0 and cls_preds:
            for thr in iou_thresholds:
                used_gt: dict[str, set[int]] = defaultdict(set)
                tp_flags = np.zeros(len(cls_preds), dtype=float)
                fp_flags = np.zeros(len(cls_preds), dtype=float)
                for i, (iname, _, pbox) in enumerate(cls_preds):
                    gt_boxes = gt_ap_by_class_img.get((cid, iname), [])
                    best_iou = 0.0
                    best_j = -1
                    for j, gbox in enumerate(gt_boxes):
                        if j in used_gt[iname]:
                            continue
                        iou_v = pbox.iou(gbox)
                        if iou_v >= thr and iou_v > best_iou:
                            best_iou = iou_v
                            best_j = j
                    if best_j >= 0:
                        used_gt[iname].add(best_j)
                        tp_flags[i] = 1.0
                    else:
                        fp_flags[i] = 1.0
                cum_tp = np.cumsum(tp_flags)
                cum_fp = np.cumsum(fp_flags)
                recalls = cum_tp / float(gt_total)
                precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
                aps_by_iou.append(_compute_ap(recalls, precisions))
        elif gt_total > 0:
            aps_by_iou = [0.0] * len(iou_thresholds)

        ap50 = aps_by_iou[0] if aps_by_iou else 0.0
        ap50_95 = float(np.mean(aps_by_iou)) if aps_by_iou else 0.0
        if gt_total > 0:
            ap50_values.append(ap50)
            ap50_95_values.append(ap50_95)

        per_class_metrics.append(
            ClassMetric(
                class_id=cid,
                class_name=cls.name,
                ground_truth_count=gt_total,
                prediction_count=pred_total,
                tp=tp,
                fp=fp,
                fn=fn,
                precision=round(prec, 4),
                recall=round(rec, 4),
                f1=round(f1, 4),
                ap50=round(ap50, 4),
                ap50_95=round(ap50_95, 4),
            )
        )

    total_tp = sum(tp_per_cls.values())
    total_fp = sum(fp_per_cls.values())
    total_fn = sum(fn_per_cls.values())
    overall_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = (
        (2 * overall_p * overall_r / (overall_p + overall_r))
        if (overall_p + overall_r) > 0
        else 0.0
    )

    rid = run_id or datetime.now(timezone.utc).strftime("eval_%Y%m%d_%H%M%S")
    return EvaluationReport(
        run_id=rid,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        dataset_dir=str(ds_root),
        split=split,
        model_weights=detector.metadata.weights_name,
        device=detector.device,
        imgsz=imgsz_val,
        confidence_threshold=conf_val,
        iou_nms_threshold=iou_val,
        iou_match_threshold=iou_match_threshold,
        images_evaluated=len(gts_by_img),
        total_ground_truths=sum(gt_per_cls.values()),
        total_predictions=sum(pred_per_cls.values()),
        precision=overall_p,
        recall=overall_r,
        f1=overall_f1,
        map50=float(np.mean(ap50_values)) if ap50_values else 0.0,
        map50_95=float(np.mean(ap50_95_values)) if ap50_95_values else 0.0,
        per_class=per_class_metrics,
        confusion_matrix_labels=class_names + ["background"],
        confusion_matrix=cm.tolist(),
        fp_cause_breakdown=dict(fp_causes),
        fn_cause_breakdown=dict(fn_causes),
        classes_with_gt=[m.class_name for m in per_class_metrics if m.ground_truth_count > 0],
        classes_without_gt=[m.class_name for m in per_class_metrics if m.ground_truth_count == 0],
        error_examples=error_examples,
        hardware=get_hardware_summary(),
    )
