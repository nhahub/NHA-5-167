# Evaluation and Benchmark Report

All metrics and latency numbers in this report were measured directly by [scripts/evaluate_model.py](../scripts/evaluate_model.py) on fixed, leakage-verified dataset splits (`data/processed/manifest.json`, `split_seed=42`). Machine-readable artifacts reside in [outputs/evaluations/](../outputs/evaluations) and [outputs/benchmarks/](../outputs/benchmarks).

## 1. Experimental Setup & Hardware

- **Dataset:** 450 class-balanced, deduplicated images (3,243 bounding boxes) selected from **COCO 2017 `val2017`** via `scripts/prepare_dataset.py --mode coco-val-stratified --max-images 450`, with stratified leakage-free splits:

| Split | Images | Total Boxes | `person` | `bicycle` | `car` | `motorcycle` | `bus` | `truck` | `traffic light` | `stop sign` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 323 | 2,233 | 929 | 87 | 655 | 102 | 74 | 142 | 192 | 52 |
| `val` | 64 | 503 | 209 | 19 | 148 | 23 | 17 | 32 | 43 | 12 |
| `test` | 63 | 507 | 212 | 19 | 148 | 24 | 16 | 33 | 44 | 11 |

- **Split Discipline:** All model comparisons and confidence-threshold selection were performed strictly on `val` (`64` images, `503` boxes). The `test` split (`63` images, `507` boxes) was held out and evaluated once at the end without further tuning.
- **Matching Criteria:** Greedy IoU matching at `IoU >= 0.50` (`iou_match_threshold=0.50`), `NMS IoU=0.45`; AP50 and AP50-95 computed via continuous all-point precision-recall interpolation across IoU thresholds `0.50:0.05:0.95` using a `0.001` score floor.
- **Measured Hardware:**
  - **OS / Python:** Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.14.10`
  - **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4095.5 MB` VRAM), PyTorch `2.14.1+cu126`, Ultralytics `8.4.225`
  - **CPU:** 16 logical cores (benchmarked independently on `cpu`)
- **Benchmark Separation:** Speed benchmarks (`warmup_runs=5`, `timed_runs=30`, `torch.cuda.synchronize()` on CUDA) were executed independently from accuracy evaluation.

## 2. Build-and-Improve Cycles (Validation Split: 64 images, 503 GT boxes)

| Cycle | Model Weights | ImgSz | Conf | Precision | Recall | F1 | mAP50 | mAP50-95 | Outcome vs. Baseline / Prior |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cycle 1 (Baseline)** | `yolov8n.pt` | 640 | 0.25 | 0.7785 | 0.4891 | 0.6007 | 0.5901 | 0.3784 | Baseline reference |
| **Cycle 2 (Arch Swap)** | `yolo11n.pt` | 640 | 0.25 | 0.7778 | 0.4871 | 0.5990 | 0.5865 | 0.3743 | Essentially flat / minor dip (`-0.0017` F1) |
| **Cycle 3a (Scale Up)** | `yolo11s.pt` | 640 | 0.25 | 0.7650 | 0.5825 | 0.6614 | **0.6403** | **0.4236** | **Improved** (`+0.0934` R, `+0.0607` F1, `+0.0502` mAP50) |
| **Cycle 3b (Threshold Up)** | `yolo11s.pt` | 640 | 0.30 | **0.7971** | 0.5547 | 0.6542 | **0.6403** | **0.4236** | Higher Precision (`+0.0321`), lower Recall (`-0.0278`), `-0.0072` F1 |
| **Cycle 3c (Threshold Down)** | `yolo11s.pt` | 640 | 0.20 | 0.7260 | **0.6163** | **0.6667** | **0.6403** | **0.4236** | Higher Recall (`+0.0338`), lower Precision (`-0.0390`) |
| **Cycle 4 (15-ep Fine-Tune)** | `traffic_yolo11n_finetuned.pt` | 640 | 0.25 | 0.5170 | 0.5149 | 0.5159 | 0.4598 | 0.2779 | **Regression** vs. Cycle 2 (`-0.0831` F1, `-0.1267` mAP50) |

### Cycle-by-Cycle Findings

1. **Cycle 1 -> Cycle 2 (`yolov8n.pt` vs. `yolo11n.pt`):** At nano capacity (`~2.6M` params) on the diverse 8-class `val` split, `yolo11n.pt` (`F1=0.5990`, `mAP50=0.5865`) performed virtually identically to `yolov8n.pt` (`F1=0.6007`, `mAP50=0.5901`) while running slower (`25.21 ms` vs. `16.26 ms` on GPU).
2. **Cycle 3a–3c (`yolo11s.pt` @ `conf=0.25` vs. `0.30` vs. `0.20`):**
   - Scaling to `yolo11s.pt` delivered a major boost across every metric (`Recall: 0.4891 -> 0.5825`, `F1: 0.6007 -> 0.6614`, `mAP50: 0.5901 -> 0.6403`, `mAP50-95: 0.3784 -> 0.4236`).
   - Raising `conf` to `0.30` suppressed false positives (`P=0.7971`) but dropped recall to `0.5547`; lowering `conf` to `0.20` raised F1 slightly (`0.6667`) at the cost of precision dropping to `0.7260`. **`yolo11s.pt` at `conf=0.25`** was selected in `configs/default.yaml` as the best precision-recall operating balance (`P=0.7650`, `F1=0.6614`).
3. **Cycle 4 (15-Epoch Fine-Tuning on 323 `train` Images):** Fine-tuning all layers of `yolo11n.pt` on `323` images caused a measurable regression (`F1: 0.5990 -> 0.5159`, `mAP50: 0.5865 -> 0.4598`) compared to full 118k-image COCO pretraining, confirming that small-dataset full fine-tuning causes catastrophic forgetting of generalizable features unless trained on substantially larger domain-specific datasets.

## 3. Final Held-Out Test Split Evaluation (`test`: 63 images, 507 GT boxes, all 8 classes)

Evaluated once after model selection was finalized:

| Model Configuration | Precision | Recall | F1 | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`yolov8n.pt`, `conf=0.25`) | 0.7905 | 0.5582 | 0.6543 | 0.6167 | 0.4125 |
| **Selected (`yolo11s.pt`, `conf=0.25`)** | **0.8205** | **0.6312** | **0.7135** | **0.7149** | **0.5020** |

- **Net Improvement on Unseen Test Split:** `+0.0300` Precision, `+0.0730` Recall, `+0.0592` F1, `+0.0982` `mAP50`, and `+0.0895` `mAP50-95`.

### Per-Class Breakdown (`final_test_selected_yolo11s` vs. `final_test_baseline_yolov8n`)

| Class | GT Count | Pred Count | TP | FP | FN | Precision | Recall | F1 | AP50 (Selected vs. Baseline) | AP50-95 (Selected vs. Baseline) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person` | 212 | 160 | 139 | 21 | 73 | 0.8688 | 0.6557 | 0.7473 | **0.7450** (vs. 0.6663) | **0.4937** (vs. 0.3990) |
| `bicycle` | 19 | 17 | 12 | 5 | 7 | 0.7059 | 0.6316 | 0.6667 | **0.7065** (vs. 0.5963) | **0.5062** (vs. 0.3982) |
| `car` | 148 | 120 | 93 | 27 | 55 | 0.7750 | 0.6284 | 0.6940 | **0.6783** (vs. 0.6261) | **0.4591** (vs. 0.3886) |
| `motorcycle` | 24 | 14 | 11 | 3 | 13 | 0.7857 | 0.4583 | 0.5789 | **0.6495** (vs. 0.5441) | **0.3266** (vs. 0.2687) |
| `bus` | 16 | 15 | 11 | 4 | 5 | 0.7333 | 0.6875 | 0.7097 | **0.7469** (vs. 0.6758) | **0.6715** (vs. 0.5398) |
| `truck` | 33 | 30 | 21 | 9 | 12 | 0.7000 | 0.6364 | 0.6667 | **0.6341** (vs. 0.4980) | **0.5235** (vs. 0.3631) |
| `traffic light` | 44 | 29 | 28 | 1 | 16 | 0.9655 | 0.6364 | 0.7671 | **0.8414** (vs. 0.6773) | **0.4576** (vs. 0.3869) |
| `stop sign` | 11 | 5 | 5 | 0 | 6 | 1.0000 | 0.4545 | 0.6250 | **0.7178** (vs. 0.6498) | **0.5782** (vs. 0.5556) |

### Error Analysis Summary (`final_test_selected_yolo11s`)

- **False Positives (70 total):** `22` `localization_or_duplicate`, `17` `class_confusion` (primarily `car` vs. `truck`: 6 GT trucks predicted as cars, 5 GT cars predicted as trucks; plus 1 GT bicycle predicted as motorcycle), `17` `small_background_false_alarm`, `14` `background_false_alarm`.
- **False Negatives (187 total):** `125` `small_or_distant_object` (dominant failure mode on distant pedestrians, traffic lights, and vehicles), `30` `poor_localization_below_iou`, `18` `missed_object`, `14` `misclassified_as_other_class`.
- **Dataset Scope Caveat:** While all 8 classes are now represented in `test` (`classes_without_gt: []`), `stop sign` (`11` instances), `bus` (`16`), and `bicycle` (`19`) remain smaller sample sizes than `person` (`212`) and `car` (`148`), so per-class confidence intervals are wider for those rarer classes.

## 4. Inference Latency & Throughput Benchmarks (`imgsz=640`, 5 warmup / 30 timed runs)

| Model Weights | Device | Mean (ms) | p50 (ms) | p95 (ms) | Processed FPS | JSON Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `yolov8n.pt` | `cuda:0` (RTX 3050) | 12.17–16.26 | 12.05–16.44 | 13.50–19.92 | 61.51–82.16 | `final_test_baseline_yolov8n_bench.json` |
| `yolo11n.pt` | `cuda:0` (RTX 3050) | 25.21 | 23.70 | 34.35 | 39.67 | `cycle2_yolo11n_val_bench.json` |
| `yolo11s.pt` | `cuda:0` (RTX 3050) | 20.13–25.67 | 18.40–24.48 | 29.60–34.73 | 38.95–49.68 | `final_test_selected_yolo11s_bench.json` |
| `yolov8n.pt` | `cpu` (16-core x64) | **45.65** | **44.86** | **51.49** | **21.91** | `bench_yolov8n_cpu_640_bench.json` |
| `yolo11n.pt` | `cpu` (16-core x64) | 63.46 | 60.97 | 89.84 | 15.76 | `bench_yolo11n_cpu_640_bench.json` |
| `yolo11s.pt` | `cpu` (16-core x64) | 111.23 | 109.94 | 124.49 | 8.99 | `bench_yolo11s_cpu_640_bench.json` |

**Deployment Takeaway:** On CUDA (`cuda:0`), `yolo11s.pt` runs comfortably in real time (`39–50 FPS`) while improving held-out `test` `mAP50` by `+0.0982` over `yolov8n.pt`. On CPU-only AWS ECS Fargate deployments, `yolov8n.pt` (`21.91 FPS`, `44.86 ms` p50) offers more than 2× higher throughput than `yolo11s.pt` (`8.99 FPS`, `109.94 ms` p50) when low-latency frame processing is prioritized.
