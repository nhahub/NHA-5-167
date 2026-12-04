# Dataset Structure, Preparation, and Licensing

## 1. Supported Traffic & Safety Classes

The system detects an 8-class traffic and road-safety subset mapped from COCO-80 pretrained weights (`yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`) or custom fine-tuned 8-class checkpoints:

| Canonical ID | Class Name | COCO-80 Source ID | Safety-Critical |
| :--- | :--- | :---: | :---: |
| 0 | `person` | 0 | Yes |
| 1 | `bicycle` | 1 | Yes |
| 2 | `car` | 2 | No |
| 3 | `motorcycle` | 3 | Yes |
| 4 | `bus` | 5 | No |
| 5 | `truck` | 7 | No |
| 6 | `traffic light` | 9 | Yes |
| 7 | `stop sign` | 11 | Yes |

> [!NOTE]
> Pretrained COCO models only detect the 80 COCO categories. Categories such as `ambulance`, `construction cone`, `speed limit sign`, `crosswalk`, or `pothole` are **not** claimed unless a user supplies custom-labeled training data and fine-tunes dedicated weights.

## 2. Public Benchmark Dataset & Sample Media Sources & Licenses

For reproducible baseline validation, error analysis, and fine-tuning experiments, `scripts/prepare_dataset.py --mode coco-val-stratified` builds a 450-image, 3,243-box class-balanced traffic & safety subset from **COCO 2017 `val2017`**:

- **Primary Evaluation Subset Source:**
  - Labels: Ultralytics `coco2017labels.zip` (`https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip`), derived from official COCO `instances_val2017.json`.
  - Images: Official COCO AWS Open Data S3 bucket (`https://s3.amazonaws.com/images.cocodataset.org/val2017/<filename>.jpg`).
- **Secondary Smoke-Test Mode:** `--mode coco128-traffic` prepares a fast 71-image subset from COCO128 (`coco128.zip`).
- **Access Requirements:** Direct public HTTP/HTTPS download; no API key or login required.
- **Annotation License:** **CC BY 4.0** (Creative Commons Attribution 4.0 License — [cocodataset.org/#termsofuse](https://cocodataset.org/#termsofuse)).
- **Image Terms:** Images originate from Flickr under individual Creative Commons licenses and are governed by Flickr Terms of Use. Raw and processed datasets (`data/raw/`, `data/processed/`) are excluded from Git via `.gitignore` so third-party imagery is not redistributed in the repository.

For genuine video-sequence and sample-frame inference testing (`data/samples/car-detection.mp4` and `data/samples/sample_traffic_frame.jpg`):

- **Sample Video Source:** Intel IoT DevKit Sample Videos (`https://github.com/intel-iot-devkit/sample-videos/blob/master/car-detection.mp4`).
- **License:** **CC BY 4.0** (Creative Commons Attribution 4.0 International — verified in upstream `LICENSE`). `sample_traffic_frame.jpg` is frame #60 extracted directly from this CC BY 4.0 video.

## 3. YOLO Directory Format

`prepare_yolo_dataset()` materializes datasets into standard Ultralytics YOLO format under `data/processed/`:

```text
data/processed/
├── dataset.yaml
├── manifest.json
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each `.txt` label file contains one object per line in normalized `class_id cx cy width height` format (`[0.0, 1.0]`).

## 4. Validation, Preprocessing & Leakage Controls

Implemented in `src/traffic_vision/dataset.py`:

1. **Image Integrity & Metadata:** Verifies OpenCV decode readability, non-empty dimensions, resolution distribution, and color-space (`BGR`, `GRAY`, `BGRA`).
2. **Label Integrity:** Checks for missing `.txt` label files, orphan `.txt` files, malformed column counts (`!= 5`), non-integer or out-of-bounds `class_id`, and out-of-range bounding-box coordinates (`cx, cy, w, h` and box edges outside `[0, 1]`).
3. **Deduplication:** Computes SHA-256 hashes of all images and prevents identical image bytes from appearing across splits.
4. **Session/Video Leakage Prevention:** `infer_source_group()` groups frames sharing a camera/video stem prefix (e.g., `cam01_frame001.jpg`, `cam01_frame002.jpg` → group `cam01`) so sequential frames from the same recording session are never split across `train`, `val`, and `test`.
5. **Deterministic Splits:** Uses a recorded random seed (`dataset.split_seed: 42` in `configs/default.yaml`) with strict `0.70 / 0.15 / 0.15` ratios, verified by `verify_no_split_leakage()`.

## 5. Using a Custom Dataset

Place your YOLO-formatted images and `.txt` labels under `data/raw/custom/` (either `images/` + `labels/` or paired files) and run:

```powershell
python scripts/prepare_dataset.py --mode custom --raw-dir data/raw/custom --output-dir data/processed --source-name "My Campus Traffic Dataset" --license-info "Internal Capstone Data"
```

To validate without copying or splitting:

```powershell
python scripts/prepare_dataset.py --mode custom --raw-dir data/raw/custom --validate-only
```
