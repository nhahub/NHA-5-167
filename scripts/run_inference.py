"""CLI runner for single image, batch directory, or video inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from traffic_vision.detector import load_detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Run traffic & safety object detection inference.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--source", required=True, help="Path to image, directory, or video file.")
    parser.add_argument("--output-dir", default="outputs/samples")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--frame-stride", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    detector = load_detector(args.config, weights=args.weights, device=args.device)
    src = Path(args.source)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    if src.is_dir():
        batch_res = detector.predict_batch(
            src,
            output_dir=out_dir,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
        )
        print(batch_res.to_json())
    elif src.suffix.lower() in video_exts:
        out_vid = out_dir / f"annotated_{src.stem}.mp4"
        vid_res = detector.predict_video(
            src,
            output_video_path=out_vid,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            frame_stride=args.frame_stride,
            max_frames=args.max_frames,
        )
        (out_dir / f"annotated_{src.stem}.json").write_text(vid_res.to_json(), encoding="utf-8")
        print(f"Saved annotated video to {out_vid} ({vid_res.total_detections} detections, {vid_res.processed_fps:.2f} FPS)")
    else:
        out_img = out_dir / f"annotated_{src.name}"
        img_res, _ = detector.predict_image(
            src,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            save_annotated_path=out_img,
        )
        (out_dir / f"annotated_{src.stem}.json").write_text(img_res.to_json(), encoding="utf-8")
        print(img_res.to_json())


if __name__ == "__main__":
    main()
