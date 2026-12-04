"""YOLO-format dataset validation, leakage-aware splitting, and preparation."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
from typing import Any

import cv2
import yaml

from traffic_vision.serialization import validate_normalized_yolo_box


class DatasetValidationError(ValueError):
    """Raised when a dataset cannot be prepared due to fatal validation issues."""


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    category: str
    file_path: str
    message: str


@dataclass
class ImageRecord:
    image_path: Path
    label_path: Path | None
    width: int
    height: int
    channels: int
    color_space: str
    sha256: str
    source_group: str
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)


@dataclass
class DatasetValidationReport:
    dataset_root: str
    total_images_found: int
    valid_images: int
    total_labels_found: int
    total_boxes: int
    missing_label_files: list[str]
    orphan_label_files: list[str]
    duplicate_image_groups: list[list[str]]
    class_distribution: dict[str, int]
    image_dimensions_summary: dict[str, Any]
    color_spaces: dict[str, int]
    unique_source_groups: int
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def is_valid(self) -> bool:
        return self.error_count == 0 and self.valid_images > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_root": self.dataset_root,
            "is_valid": self.is_valid,
            "total_images_found": self.total_images_found,
            "valid_images": self.valid_images,
            "total_labels_found": self.total_labels_found,
            "total_boxes": self.total_boxes,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "missing_label_files": self.missing_label_files,
            "orphan_label_files": self.orphan_label_files,
            "duplicate_image_groups": self.duplicate_image_groups,
            "class_distribution": self.class_distribution,
            "image_dimensions_summary": self.image_dimensions_summary,
            "color_spaces": self.color_spaces,
            "unique_source_groups": self.unique_source_groups,
            "issues": [asdict(i) for i in self.issues],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


_FRAME_SUFFIX_RE = re.compile(
    r"^(?P<group>.+?)(?:[_\-.](?:frame|frm|seq|f|img)[_\-]?\d+)$", re.IGNORECASE
)


def infer_source_group(image_path: Path) -> str:
    """Infer camera/video session group from filename to prevent temporal frame leakage."""
    stem = image_path.stem
    m = _FRAME_SUFFIX_RE.match(stem)
    if m and len(m.group("group")) >= 2:
        return m.group("group")
    return stem


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_images_and_labels(
    root: Path,
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
) -> tuple[list[Path], list[Path]]:
    exts = {e.lower() for e in allowed_extensions}
    images: list[Path] = []
    labels: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in exts:
            images.append(p)
        elif p.suffix.lower() == ".txt" and p.name.lower() not in {"classes.txt", "readme.txt", "license.txt"}:
            labels.append(p)
    return images, labels


def _resolve_matching_label(image_path: Path, labels_by_rel_or_stem: dict[str, Path]) -> Path | None:
    # Prefer matching parallel images/<split>/x.jpg -> labels/<split>/x.txt
    parts = list(image_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        candidate_parts = list(parts)
        candidate_parts[idx] = "labels"
        candidate = Path(*candidate_parts).with_suffix(".txt")
        if candidate.exists():
            return candidate
    sibling = image_path.with_suffix(".txt")
    if sibling.exists():
        return sibling
    return labels_by_rel_or_stem.get(image_path.stem)


def validate_yolo_dataset(
    dataset_root: str | Path,
    class_names: list[str],
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
    require_labels: bool = True,
) -> tuple[DatasetValidationReport, list[ImageRecord]]:
    """Validate YOLO images, labels, dimensions, duplicates, and box ranges."""
    root = Path(dataset_root)
    if not root.exists() or not root.is_dir():
        raise DatasetValidationError(f"Dataset root does not exist: {root}")

    images, labels = _discover_images_and_labels(root, allowed_extensions)
    labels_by_stem: dict[str, Path] = {}
    for lp in labels:
        labels_by_stem.setdefault(lp.stem, lp)

    issues: list[ValidationIssue] = []
    records: list[ImageRecord] = []
    missing_labels: list[str] = []
    matched_labels: set[Path] = set()
    hashes: dict[str, list[str]] = defaultdict(list)
    class_counts: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    color_spaces: Counter[str] = Counter()
    total_boxes = 0
    num_classes = len(class_names)

    for img_path in images:
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            issues.append(
                ValidationIssue(
                    severity="error",
                    category="corrupt_image",
                    file_path=str(img_path),
                    message="Image could not be decoded or is empty.",
                )
            )
            continue

        h, w = img.shape[:2]
        channels = 1 if img.ndim == 2 else int(img.shape[2])
        color_space = {1: "GRAY", 3: "BGR", 4: "BGRA"}.get(channels, f"{channels}CH")
        widths.append(w)
        heights.append(h)
        color_spaces[color_space] += 1

        digest = file_sha256(img_path)
        hashes[digest].append(str(img_path))

        lbl_path = _resolve_matching_label(img_path, labels_by_stem)
        if lbl_path is None:
            missing_labels.append(str(img_path))
            if require_labels:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="missing_label",
                        file_path=str(img_path),
                        message="No matching YOLO .txt label file found.",
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        category="missing_label",
                        file_path=str(img_path),
                        message="No label file found (treated as background image).",
                    )
                )
                records.append(
                    ImageRecord(
                        image_path=img_path,
                        label_path=None,
                        width=w,
                        height=h,
                        channels=channels,
                        color_space=color_space,
                        sha256=digest,
                        source_group=infer_source_group(img_path),
                        boxes=[],
                    )
                )
            continue

        matched_labels.add(lbl_path)
        parsed_boxes: list[tuple[int, float, float, float, float]] = []
        raw_lines = lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
        img_has_error = False

        for line_no, raw_line in enumerate(raw_lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 5:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="malformed_box",
                        file_path=str(lbl_path),
                        message=f"Line {line_no}: expected 5 fields (class cx cy w h), got {len(parts)}.",
                    )
                )
                img_has_error = True
                continue
            try:
                cls_id = int(parts[0])
                if str(cls_id) != parts[0] and float(parts[0]) != cls_id:
                    raise ValueError("non-integer class id")
                cx, cy, bw, bh = map(float, parts[1:])
            except ValueError:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="malformed_box",
                        file_path=str(lbl_path),
                        message=f"Line {line_no}: invalid numeric values '{stripped}'.",
                    )
                )
                img_has_error = True
                continue

            if not (0 <= cls_id < num_classes):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="invalid_class_id",
                        file_path=str(lbl_path),
                        message=f"Line {line_no}: class_id={cls_id} outside [0, {num_classes - 1}].",
                    )
                )
                img_has_error = True
                continue

            box_issues = validate_normalized_yolo_box(cx, cy, bw, bh)
            if box_issues:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        category="out_of_range_box",
                        file_path=str(lbl_path),
                        message=f"Line {line_no}: {'; '.join(box_issues)}.",
                    )
                )
                img_has_error = True
                continue

            parsed_boxes.append((cls_id, cx, cy, bw, bh))
            class_counts[class_names[cls_id]] += 1
            total_boxes += 1

        if not img_has_error:
            records.append(
                ImageRecord(
                    image_path=img_path,
                    label_path=lbl_path,
                    width=w,
                    height=h,
                    channels=channels,
                    color_space=color_space,
                    sha256=digest,
                    source_group=infer_source_group(img_path),
                    boxes=parsed_boxes,
                )
            )

    orphan_labels = [str(lp) for lp in labels if lp not in matched_labels]
    for olp in orphan_labels:
        issues.append(
            ValidationIssue(
                severity="warning",
                category="orphan_label",
                file_path=olp,
                message="Label file has no matching image file.",
            )
        )

    dup_groups = [paths for paths in hashes.values() if len(paths) > 1]
    for grp in dup_groups:
        issues.append(
            ValidationIssue(
                severity="warning",
                category="duplicate_image",
                file_path=grp[0],
                message=f"Exact duplicate image content found in {len(grp)} files: {grp}",
            )
        )

    dims_summary: dict[str, Any] = {}
    if widths and heights:
        dims_summary = {
            "min_width": min(widths),
            "max_width": max(widths),
            "min_height": min(heights),
            "max_height": max(heights),
            "unique_resolutions": len(set(zip(widths, heights))),
        }

    report = DatasetValidationReport(
        dataset_root=str(root),
        total_images_found=len(images),
        valid_images=len(records),
        total_labels_found=len(labels),
        total_boxes=total_boxes,
        missing_label_files=missing_labels,
        orphan_label_files=orphan_labels,
        duplicate_image_groups=dup_groups,
        class_distribution=dict(sorted(class_counts.items())),
        image_dimensions_summary=dims_summary,
        color_spaces=dict(color_spaces),
        unique_source_groups=len({r.source_group for r in records}),
        issues=issues,
    )
    return report, records


def split_records_leakage_aware(
    records: list[ImageRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    deduplicate: bool = True,
) -> dict[str, list[ImageRecord]]:
    """Deterministically split records into train/val/test with class stratification and zero leakage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise DatasetValidationError("Split ratios must sum to 1.0.")

    working = list(records)
    if deduplicate:
        seen_hashes: set[str] = set()
        deduped: list[ImageRecord] = []
        for rec in sorted(working, key=lambda r: str(r.image_path)):
            if rec.sha256 not in seen_hashes:
                seen_hashes.add(rec.sha256)
                deduped.append(rec)
        working = deduped

    # Group by source_group so frames from the same video/camera stay together
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    global_cls_counts: Counter[int] = Counter()
    for rec in working:
        groups[rec.source_group].append(rec)
        for cls_id, *_ in rec.boxes:
            global_cls_counts[cls_id] += 1

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    # Sort groups by rarest class frequency first so scarce classes distribute across all splits
    def _group_rarity_key(gkey: str) -> tuple[int, int]:
        grp_classes = [cls_id for rec in groups[gkey] for (cls_id, *_) in rec.boxes]
        if not grp_classes:
            return (10**9, 0)
        min_freq = min(global_cls_counts[c] for c in grp_classes)
        return (min_freq, -len(grp_classes))

    ordered_keys = sorted(group_keys, key=_group_rarity_key)

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    active_splits = [name for name, r in ratios.items() if r > 0.0]
    total_imgs = max(1, len(working))
    target_imgs = {name: max(1.0, total_imgs * ratios[name]) for name in active_splits}

    splits: dict[str, list[ImageRecord]] = {"train": [], "val": [], "test": []}
    split_cls_counts: dict[str, Counter[int]] = {name: Counter() for name in active_splits}

    for key in ordered_keys:
        grp_recs = groups[key]
        grp_cls: Counter[int] = Counter()
        for rec in grp_recs:
            for cls_id, *_ in rec.boxes:
                grp_cls[cls_id] += 1

        def _split_score(sname: str) -> tuple[float, float]:
            # Primary score: relative class deficit for classes present in this group
            # Secondary score: image fill ratio so overall split sizes match target ratios
            fill_ratio = len(splits[sname]) / target_imgs[sname]
            if not grp_cls:
                return (0.0, fill_ratio)
            class_fill = sum(
                (split_cls_counts[sname][cid] / max(1.0, global_cls_counts[cid] * ratios[sname]))
                for cid in grp_cls
            ) / len(grp_cls)
            return (0.65 * class_fill + 0.35 * fill_ratio, fill_ratio)

        chosen = min(active_splits, key=_split_score)
        splits[chosen].extend(grp_recs)
        split_cls_counts[chosen].update(grp_cls)

    return splits


def verify_no_split_leakage(splits: dict[str, list[ImageRecord]]) -> list[str]:
    """Verify zero SHA-256 hash or source_group overlap across splits."""
    errors: list[str] = []
    hash_sets = {name: {r.sha256 for r in recs} for name, recs in splits.items()}
    group_sets = {name: {r.source_group for r in recs} for name, recs in splits.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            hash_overlap = hash_sets[a] & hash_sets[b]
            if hash_overlap:
                errors.append(f"Duplicate image hash leakage between {a} and {b}: {len(hash_overlap)} files")
            grp_overlap = group_sets[a] & group_sets[b]
            if grp_overlap:
                errors.append(f"Source group leakage between {a} and {b}: {sorted(grp_overlap)[:5]}")
    return errors


def prepare_yolo_dataset(
    raw_root: str | Path,
    output_root: str | Path,
    class_names: list[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    source_name: str = "custom",
    license_info: str = "User-supplied dataset; verify usage rights before redistribution.",
    strict: bool = True,
) -> dict[str, Any]:
    """Validate, leakage-split, and materialize a clean YOLO-format dataset directory."""
    report, records = validate_yolo_dataset(
        raw_root,
        class_names=class_names,
        require_labels=True,
    )
    if strict and not report.is_valid:
        raise DatasetValidationError(
            f"Dataset validation failed with {report.error_count} errors. "
            f"First issue: {report.issues[0].message if report.issues else 'no valid images'}"
        )
    if not records:
        raise DatasetValidationError("No valid labeled images available to prepare dataset.")

    splits = split_records_leakage_aware(
        records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        deduplicate=True,
    )
    leakage_errors = verify_no_split_leakage(splits)
    if leakage_errors:
        raise DatasetValidationError("; ".join(leakage_errors))

    out_dir = Path(output_root)
    if out_dir.exists():
        for sub in ("images", "labels"):
            target = out_dir / sub
            if target.exists():
                shutil.rmtree(target)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_summary: dict[str, dict[str, int]] = {}
    for split_name, recs in splits.items():
        img_dir = out_dir / "images" / split_name
        lbl_dir = out_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        box_counter = 0
        per_class_counter: Counter[str] = Counter()
        for idx, rec in enumerate(recs):
            # Preserve unique filenames if different subfolders shared a stem
            dest_stem = rec.image_path.stem
            if (img_dir / f"{dest_stem}{rec.image_path.suffix}").exists():
                dest_stem = f"{rec.image_path.stem}_{idx}"
            shutil.copy2(rec.image_path, img_dir / f"{dest_stem}{rec.image_path.suffix}")

            label_lines = [
                f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                for (cls_id, cx, cy, bw, bh) in rec.boxes
            ]
            (lbl_dir / f"{dest_stem}.txt").write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )
            box_counter += len(rec.boxes)
            for cls_id, *_ in rec.boxes:
                per_class_counter[class_names[cls_id]] += 1
        split_summary[split_name] = {
            "images": len(recs),
            "boxes": box_counter,
            "class_boxes": {name: int(per_class_counter[name]) for name in class_names},
        }

    dataset_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")

    manifest = {
        "source": source_name,
        "license": license_info,
        "split_seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "class_names": class_names,
        "splits": split_summary,
        "leakage_verified": True,
        "validation_report": report.to_dict(),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
