"""Fine-tune a YOLO model on the prepared 8-class traffic & safety dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from traffic_vision.config import load_config
from traffic_vision.detector import resolve_device, resolve_weights_path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on traffic & safety dataset.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", default="data/processed/dataset.yaml")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", default="traffic_finetune")
    parser.add_argument("--save-as", default="models/traffic_yolo11n_finetuned.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    weights_path = resolve_weights_path(args.weights or cfg.model.weights, cfg.paths.models_dir)
    device = resolve_device(args.device or cfg.model.device)
    model = YOLO(weights_path)

    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        seed=cfg.project.random_seed,
        project="runs/train",
        name=args.name,
        exist_ok=True,
        workers=2,
        plots=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists() and args.save_as:
        dest = Path(args.save_as)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"[train] Copied best weights to {dest}")
    else:
        print(f"[train] Training finished. Output dir: {results.save_dir}")


if __name__ == "__main__":
    main()
