"""Run genuine accuracy evaluation and separate speed benchmarks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from traffic_vision.classes import ClassMapping
from traffic_vision.config import load_config
from traffic_vision.detector import YOLODetector
from traffic_vision.evaluate import evaluate_detector_on_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO detector on labeled dataset split.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset-dir", default=None, help="Processed dataset directory.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--weights", default=None, help="Weights path or model name.")
    parser.add_argument("--device", default=None, help="Device ('auto', 'cpu', 'cuda:0').")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--custom-dataset-yaml", action="store_true", help="Load class mapping from dataset.yaml instead of COCO config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_dir = Path(args.dataset_dir or cfg.dataset.processed_dir)
    class_mapping = (
        ClassMapping.from_dataset_yaml(ds_dir / "dataset.yaml", cfg.classes.safety_critical_classes)
        if args.custom_dataset_yaml
        else None
    )

    detector = YOLODetector(
        config=cfg,
        weights=args.weights,
        device=args.device,
        class_mapping=class_mapping,
    )

    run_id = args.run_id or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    eval_out_dir = Path(cfg.evaluation.outputs_dir)
    bench_out_dir = Path(cfg.evaluation.benchmarks_dir)
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    bench_out_dir.mkdir(parents=True, exist_ok=True)

    if not args.benchmark_only:
        vis_dir = eval_out_dir / f"{run_id}_error_examples"
        report = evaluate_detector_on_split(
            detector=detector,
            dataset_dir=ds_dir,
            split=args.split,
            conf=args.conf,
            iou_nms=args.iou,
            imgsz=args.imgsz,
            iou_match_threshold=cfg.evaluation.iou_match_threshold,
            run_id=run_id,
            error_vis_dir=vis_dir,
        )
        out_json = eval_out_dir / f"{run_id}.json"
        out_json.write_text(report.to_json(), encoding="utf-8")
        print(f"[eval] Saved evaluation metrics to {out_json}")
        print(
            f"[eval] split={report.split} weights={report.model_weights} imgsz={report.imgsz} "
            f"conf={report.confidence_threshold} -> P={report.precision:.4f}, R={report.recall:.4f}, "
            f"F1={report.f1:.4f}, mAP50={report.map50:.4f}, mAP50-95={report.map50_95:.4f}"
        )

    if not args.skip_benchmark:
        split_img_dir = ds_dir / "images" / args.split
        sample_imgs = sorted(
            p for p in split_img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if not sample_imgs:
            raise FileNotFoundError(f"No sample image found in {split_img_dir} for speed benchmark.")
        bench = detector.benchmark_speed(
            image_input=sample_imgs[0],
            warmup_runs=cfg.evaluation.benchmark_warmup_runs,
            timed_runs=cfg.evaluation.benchmark_timed_runs,
            imgsz=args.imgsz,
            conf=args.conf,
        )
        bench["run_id"] = run_id
        bench["split"] = args.split
        bench_json = bench_out_dir / f"{run_id}_bench.json"
        bench_json.write_text(json.dumps(bench, indent=2), encoding="utf-8")
        print(f"[bench] Saved speed benchmark to {bench_json}")
        print(
            f"[bench] device={bench['device']} mean={bench['mean_latency_ms']}ms "
            f"p50={bench['p50_latency_ms']}ms p95={bench['p95_latency_ms']}ms "
            f"FPS={bench['processed_fps']}"
        )


if __name__ == "__main__":
    main()
