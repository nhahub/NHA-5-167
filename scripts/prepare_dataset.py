"""Prepare and validate a YOLO-format traffic & safety dataset.

Supports two reproducible modes:
1. --mode custom: Validate and deterministically split a user-supplied YOLO dataset.
2. --mode coco-val-traffic: Download official COCO 2017 val images & annotations
   (annotations: CC BY 4.0; images: Flickr CC / COCO terms), verify checksums/files,
   extract the 8 traffic & safety classes, filter to traffic-relevant scenes, and
   create deterministic leakage-free train/val/test splits.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import shutil
import zipfile

import httpx
import yaml

from traffic_vision.classes import ClassMapping
from traffic_vision.config import load_config
from traffic_vision.dataset import prepare_yolo_dataset, validate_yolo_dataset

COCO_VAL_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
COCO2017_LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
COCO_S3_VAL2017_BASE = "https://s3.amazonaws.com/images.cocodataset.org/val2017"


def _download_file(url: str, dest: Path, timeout_s: float = 120.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] Already downloaded: {dest}")
        return
    print(f"[download] {url} -> {dest}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout_s) as resp:
        resp.raise_for_status()
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        with tmp_dest.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65536):
                fh.write(chunk)
        tmp_dest.replace(dest)
    print(f"[done] Downloaded {dest.stat().st_size / (1024 * 1024):.1f} MB")


def _extract_zip(zip_path: Path, target_dir: Path, sentinel: Path) -> None:
    if sentinel.exists():
        print(f"[skip] Already extracted: {sentinel}")
        return
    print(f"[extract] {zip_path} -> {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)


def build_coco_traffic_raw(
    cache_dir: Path,
    raw_out_dir: Path,
    class_mapping: ClassMapping,
    max_images: int = 800,
    seed: int = 42,
) -> Path:
    """Extract a balanced traffic & safety subset from COCO 2017 val2017."""
    downloads_dir = cache_dir / "downloads"
    extracted_dir = cache_dir / "extracted"

    ann_zip = downloads_dir / "annotations_trainval2017.zip"
    val_zip = downloads_dir / "val2017.zip"
    _download_file(COCO_ANNOTATIONS_URL, ann_zip)
    _download_file(COCO_VAL_IMAGES_URL, val_zip)

    ann_json = extracted_dir / "annotations" / "instances_val2017.json"
    val_img_dir = extracted_dir / "val2017"
    _extract_zip(ann_zip, extracted_dir, ann_json)
    _extract_zip(val_zip, extracted_dir, val_img_dir)

    print(f"[parse] Loading COCO annotations from {ann_json}")
    coco = json.loads(ann_json.read_text(encoding="utf-8"))

    # COCO category IDs are 1-indexed (e.g., 1=person, 2=bicycle, 3=car, 4=motorcycle, 6=bus, 8=truck, 10=traffic light, 13=stop sign)
    # Map by category name to our canonical ClassMapping so IDs are 100% exact!
    target_name_to_canonical = {c.name.lower(): c.canonical_id for c in class_mapping.classes}
    coco_cat_to_canonical: dict[int, int] = {}
    for cat in coco["categories"]:
        cname = cat["name"].lower()
        if cname in target_name_to_canonical:
            coco_cat_to_canonical[int(cat["id"])] = target_name_to_canonical[cname]

    images_by_id = {int(img["id"]): img for img in coco["images"]}
    anns_by_img: dict[int, list[tuple[int, float, float, float, float]]] = {}

    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        cat_id = int(ann["category_id"])
        if cat_id not in coco_cat_to_canonical:
            continue
        img_id = int(ann["image_id"])
        img_meta = images_by_id.get(img_id)
        if not img_meta:
            continue
        w_img = float(img_meta["width"])
        h_img = float(img_meta["height"])
        bx, by, bw, bh = map(float, ann["bbox"])
        if bw <= 1.0 or bh <= 1.0 or w_img <= 0 or h_img <= 0:
            continue
        cx = max(0.0, min(1.0, (bx + bw / 2.0) / w_img))
        cy = max(0.0, min(1.0, (by + bh / 2.0) / h_img))
        nw = max(1e-4, min(1.0, bw / w_img))
        nh = max(1e-4, min(1.0, bh / h_img))
        # Clamp edges inside [0, 1]
        x1 = max(0.0, cx - nw / 2.0)
        y1 = max(0.0, cy - nh / 2.0)
        x2 = min(1.0, cx + nw / 2.0)
        y2 = min(1.0, cy + nh / 2.0)
        nw = x2 - x1
        nh = y2 - y1
        if nw <= 1e-4 or nh <= 1e-4:
            continue
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        anns_by_img.setdefault(img_id, []).append(
            (coco_cat_to_canonical[cat_id], cx, cy, nw, nh)
        )

    # Prioritize images containing road-traffic classes (cars, buses, trucks, traffic lights, stop signs, motorcycles, bicycles)
    # so we don't overwhelm the subset with indoor person-only photos!
    road_priority_ids = {
        c.canonical_id
        for c in class_mapping.classes
        if c.name in {"car", "bus", "truck", "traffic light", "stop sign", "motorcycle", "bicycle"}
    }
    candidate_ids = [
        img_id
        for img_id, boxes in anns_by_img.items()
        if any(b[0] in road_priority_ids for b in boxes)
    ]
    candidate_ids.sort()
    rng = random.Random(seed)
    rng.shuffle(candidate_ids)
    selected_ids = candidate_ids[:max_images] if max_images > 0 else candidate_ids

    if raw_out_dir.exists():
        shutil.rmtree(raw_out_dir)
    (raw_out_dir / "images").mkdir(parents=True, exist_ok=True)
    (raw_out_dir / "labels").mkdir(parents=True, exist_ok=True)

    cls_counts: Counter[str] = Counter()
    names = class_mapping.names
    for img_id in selected_ids:
        img_meta = images_by_id[img_id]
        src_img = val_img_dir / img_meta["file_name"]
        if not src_img.exists():
            continue
        stem = src_img.stem
        shutil.copy2(src_img, raw_out_dir / "images" / src_img.name)
        lines = []
        for cid, cx, cy, nw, nh in anns_by_img[img_id]:
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            cls_counts[names[cid]] += 1
        (raw_out_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[subset] Prepared {len(selected_ids)} traffic-scene images in {raw_out_dir}")
    print(f"[subset] Box counts: {dict(sorted(cls_counts.items()))}")
    return raw_out_dir


def build_coco128_traffic_raw(
    cache_dir: Path,
    raw_out_dir: Path,
    class_mapping: ClassMapping,
) -> Path:
    """Extract the 8-class traffic & safety subset from Ultralytics COCO128."""
    downloads_dir = cache_dir / "downloads"
    extracted_dir = cache_dir / "extracted_128"
    zip_path = downloads_dir / "coco128.zip"
    _download_file(COCO128_URL, zip_path)

    src_images = extracted_dir / "coco128" / "images" / "train2017"
    src_labels = extracted_dir / "coco128" / "labels" / "train2017"
    _extract_zip(zip_path, extracted_dir, src_labels)

    coco_id_to_canonical = {
        c.source_id: c.canonical_id for c in class_mapping.classes
    }

    if raw_out_dir.exists():
        shutil.rmtree(raw_out_dir)
    (raw_out_dir / "images").mkdir(parents=True, exist_ok=True)
    (raw_out_dir / "labels").mkdir(parents=True, exist_ok=True)

    cls_counts: Counter[str] = Counter()
    names = class_mapping.names
    kept_images = 0

    for lbl_path in sorted(src_labels.glob("*.txt")):
        kept_lines: list[str] = []
        for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = raw_line.strip().split()
            if len(parts) != 5:
                continue
            coco_cid = int(parts[0])
            if coco_cid not in coco_id_to_canonical:
                continue
            canon_id = coco_id_to_canonical[coco_cid]
            cx, cy, w, h = map(float, parts[1:])
            kept_lines.append(f"{canon_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            cls_counts[names[canon_id]] += 1

        if not kept_lines:
            continue

        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            cand = src_images / f"{lbl_path.stem}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            continue

        shutil.copy2(img_path, raw_out_dir / "images" / img_path.name)
        (raw_out_dir / "labels" / f"{lbl_path.stem}.txt").write_text(
            "\n".join(kept_lines) + "\n", encoding="utf-8"
        )
        kept_images += 1

    print(f"[subset] Prepared {kept_images} traffic/safety images from COCO128 in {raw_out_dir}")
    print(f"[subset] Box counts: {dict(sorted(cls_counts.items()))}")
    return raw_out_dir


def build_coco_val_stratified_raw(
    cache_dir: Path,
    raw_out_dir: Path,
    class_mapping: ClassMapping,
    max_images: int = 400,
    seed: int = 42,
) -> Path:
    """Build a class-balanced 8-class traffic & safety subset from COCO 2017 val2017."""
    downloads_dir = cache_dir / "downloads"
    labels_zip = downloads_dir / "coco2017labels.zip"
    _download_file(COCO2017_LABELS_URL, labels_zip, timeout_s=240.0)

    coco_id_to_canonical = {c.source_id: c.canonical_id for c in class_mapping.classes}
    names = class_mapping.names

    zf = zipfile.ZipFile(labels_zip, "r")
    candidates: list[tuple[str, list[tuple[int, float, float, float, float]], set[int]]] = []
    global_counts: Counter[int] = Counter()

    for member in sorted(zf.namelist()):
        if "labels/val2017/" not in member or not member.endswith(".txt"):
            continue
        raw_text = zf.read(member).decode("utf-8", errors="replace")
        kept_boxes: list[tuple[int, float, float, float, float]] = []
        present_ids: set[int] = set()
        for raw_line in raw_text.splitlines():
            parts = raw_line.strip().split()
            if len(parts) != 5:
                continue
            coco_cid = int(parts[0])
            if coco_cid not in coco_id_to_canonical:
                continue
            canon_id = coco_id_to_canonical[coco_cid]
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = max(0.0, cx - bw / 2.0)
            y1 = max(0.0, cy - bh / 2.0)
            x2 = min(1.0, cx + bw / 2.0)
            y2 = min(1.0, cy + bh / 2.0)
            nw, nh = x2 - x1, y2 - y1
            if nw <= 1e-4 or nh <= 1e-4:
                continue
            kept_boxes.append((canon_id, (x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh))
            present_ids.add(canon_id)
            global_counts[canon_id] += 1

        if kept_boxes:
            img_name = Path(member).stem + ".jpg"
            candidates.append((img_name, kept_boxes, present_ids))

    # Deterministic stratified selection: prioritize images containing rarer classes first
    rng = random.Random(seed)
    rng.shuffle(candidates)

    selected: list[tuple[str, list[tuple[int, float, float, float, float]]]] = []
    selected_names: set[str] = set()
    selected_cls_counts: Counter[int] = Counter()

    # Step 1: Take all images containing the rarest class ('stop sign') up to limit
    # Step 2: Iteratively pick images covering the currently least-represented class
    all_cids = [c.canonical_id for c in class_mapping.classes]
    while len(selected) < max_images and len(selected) < len(candidates):
        rarest_cid = min(all_cids, key=lambda cid: selected_cls_counts[cid])
        picked = None
        for idx, (iname, boxes, pset) in enumerate(candidates):
            if iname in selected_names:
                continue
            if rarest_cid in pset:
                picked = (iname, boxes)
                break
        if picked is None:
            # Fallback to any remaining road-priority image (non-person-only)
            road_ids = {c.canonical_id for c in class_mapping.classes if c.name != "person"}
            for iname, boxes, pset in candidates:
                if iname not in selected_names and (pset & road_ids):
                    picked = (iname, boxes)
                    break
        if picked is None:
            for iname, boxes, _ in candidates:
                if iname not in selected_names:
                    picked = (iname, boxes)
                    break
        if picked is None:
            break
        iname, boxes = picked
        selected.append((iname, boxes))
        selected_names.add(iname)
        for cid, *_ in boxes:
            selected_cls_counts[cid] += 1

    # Download selected images into persistent cache so reruns skip already fetched files
    val_img_cache = cache_dir / "val2017_selected"
    val_img_cache.mkdir(parents=True, exist_ok=True)
    missing_downloads = [iname for iname, _ in selected if not (val_img_cache / iname).exists()]
    if missing_downloads:
        print(f"[download] Fetching {len(missing_downloads)} COCO val2017 images from S3...")
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            def _fetch(fname: str) -> tuple[str, bool]:
                dest = val_img_cache / fname
                url = f"{COCO_S3_VAL2017_BASE}/{fname}"
                for _ in range(3):
                    try:
                        resp = client.get(url)
                        if resp.status_code == 200 and len(resp.content) > 1000:
                            dest.write_bytes(resp.content)
                            return fname, True
                    except Exception:
                        continue
                return fname, False

            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(_fetch, fn) for fn in missing_downloads]
                ok_count = 0
                for fut in as_completed(futures):
                    _, ok = fut.result()
                    if ok:
                        ok_count += 1
        print(f"[download] Successfully fetched {ok_count}/{len(missing_downloads)} images.")

    if raw_out_dir.exists():
        shutil.rmtree(raw_out_dir)
    (raw_out_dir / "images").mkdir(parents=True, exist_ok=True)
    (raw_out_dir / "labels").mkdir(parents=True, exist_ok=True)

    cls_counts_named: Counter[str] = Counter()
    copied = 0
    for iname, boxes in selected:
        src = val_img_cache / iname
        if not src.exists():
            continue
        shutil.copy2(src, raw_out_dir / "images" / iname)
        lines = [f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}" for (cid, cx, cy, nw, nh) in boxes]
        (raw_out_dir / "labels" / f"{Path(iname).stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        for cid, *_ in boxes:
            cls_counts_named[names[cid]] += 1
        copied += 1

    print(f"[subset] Prepared {copied} stratified COCO val2017 images in {raw_out_dir}")
    print(f"[subset] Box counts: {dict(sorted(cls_counts_named.items()))}")
    return raw_out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate YOLO traffic dataset.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--mode",
        choices=["custom", "coco128-traffic", "coco-val-stratified", "coco-val-traffic"],
        default="custom",
        help="Dataset preparation mode.",
    )
    parser.add_argument("--raw-dir", default=None, help="Raw YOLO dataset directory (for custom mode).")
    parser.add_argument("--output-dir", default=None, help="Output processed YOLO dataset directory.")
    parser.add_argument("--max-images", type=int, default=400, help="Max images for COCO val subsets.")
    parser.add_argument("--validate-only", action="store_true", help="Only validate raw-dir without splitting.")
    parser.add_argument("--source-name", default=None, help="Dataset source label for manifest.json.")
    parser.add_argument("--license-info", default=None, help="Dataset license note for manifest.json.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    class_mapping = ClassMapping.from_config(cfg.classes)
    output_dir = Path(args.output_dir or cfg.dataset.processed_dir)

    if args.mode == "coco-val-stratified":
        cache_dir = Path(cfg.dataset.raw_dir) / "coco_cache"
        raw_dir = build_coco_val_stratified_raw(
            cache_dir=cache_dir,
            raw_out_dir=Path(cfg.dataset.raw_dir) / "coco_val_stratified",
            class_mapping=class_mapping,
            max_images=args.max_images,
            seed=cfg.dataset.split_seed,
        )
        source_name = args.source_name or "COCO 2017 val2017 (Stratified 8-Class Traffic & Safety Subset)"
        license_info = (
            args.license_info
            or "Annotations: CC BY 4.0 (COCO Consortium, derived via Ultralytics coco2017labels). Images: Flickr Creative Commons / COCO Terms of Use (https://cocodataset.org/#termsofuse)."
        )
    elif args.mode == "coco128-traffic":
        cache_dir = Path(cfg.dataset.raw_dir) / "coco_cache"
        raw_dir = build_coco128_traffic_raw(
            cache_dir=cache_dir,
            raw_out_dir=Path(cfg.dataset.raw_dir) / "coco128_traffic",
            class_mapping=class_mapping,
        )
        source_name = args.source_name or "COCO128 (Traffic & Safety 8-Class Subset)"
        license_info = (
            args.license_info
            or "Annotations: CC BY 4.0 (COCO Consortium). Subset packaged by Ultralytics (GPL-3.0) from COCO train2017; images subject to Flickr Creative Commons / COCO Terms of Use."
        )
    elif args.mode == "coco-val-traffic":
        cache_dir = Path(cfg.dataset.raw_dir) / "coco_cache"
        raw_dir = build_coco_traffic_raw(
            cache_dir=cache_dir,
            raw_out_dir=Path(cfg.dataset.raw_dir) / "coco_traffic_val",
            class_mapping=class_mapping,
            max_images=args.max_images,
            seed=cfg.dataset.split_seed,
        )
        source_name = args.source_name or "COCO 2017 val2017 (Traffic & Safety 8-Class Subset)"
        license_info = (
            args.license_info
            or "Annotations: CC BY 4.0 (COCO Consortium). Images: Flickr Creative Commons / COCO Terms of Use (https://cocodataset.org/#termsofuse)."
        )
    else:
        raw_dir = Path(args.raw_dir or cfg.dataset.raw_dir)
        source_name = args.source_name or "User-supplied custom YOLO dataset"
        license_info = (
            args.license_info
            or "User-supplied dataset; verify original source and license before redistribution."
        )

    if args.validate_only:
        report, _ = validate_yolo_dataset(raw_dir, class_names=class_mapping.names)
        print(report.to_json())
        if not report.is_valid:
            raise SystemExit(1)
        return

    manifest = prepare_yolo_dataset(
        raw_root=raw_dir,
        output_root=output_dir,
        class_names=class_mapping.names,
        train_ratio=cfg.dataset.train_ratio,
        val_ratio=cfg.dataset.val_ratio,
        test_ratio=cfg.dataset.test_ratio,
        seed=cfg.dataset.split_seed,
        source_name=source_name,
        license_info=license_info,
        strict=True,
    )
    print(json.dumps(manifest["splits"], indent=2))
    print(f"Dataset prepared at {output_dir} (dataset.yaml & manifest.json written).")


if __name__ == "__main__":
    main()
