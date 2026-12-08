# Traffic & Safety Object Detection System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/Model-Ultralytics%20YOLO-111F68)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)
![AWS](https://img.shields.io/badge/Deployment-AWS%20ECR%20%2F%20ECS-232F3E?logo=amazonaws&logoColor=white)

**Team Members**

- **Ahmed Mohamed Abdul Salam Mansour** — Team Leader
- **Gasser Waled Ahmed Ali**

## Project Overview

An end-to-end computer-vision system that detects selected road users and traffic-safety objects in images and uploaded videos. It combines Ultralytics YOLO inference, a reproducible evaluation pipeline, and a Streamlit interface for reviewing detections and exporting results.

The application supports image analysis, uploaded-video processing, batch image inference, and single-frame camera snapshots. It does not provide continuous live video streaming.

## Key Capabilities

- Detects `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `traffic light`, and `stop sign`.
- Draws bounding boxes with class labels and confidence scores.
- Processes images, uploaded videos, batches, and single camera snapshots.
- Exports annotated media and structured JSON/CSV results.
- Evaluates detection quality using a held-out test split and reports precision, recall, F1, mAP@50, and mAP@50–95.
- Includes CPU/GPU inference speed benchmarks and false-positive/false-negative analysis.
- Provides Docker packaging and deployment guidance for AWS ECR/ECS.

## Technology Stack

| Area                       | Tools                                                            |
| -------------------------- | ---------------------------------------------------------------- |
| Detection model            | Ultralytics YOLO (`yolo11s.pt`, with `yolov8n.pt` as a baseline) |
| Application interface      | Streamlit                                                        |
| Image and video processing | OpenCV, Pillow                                                   |
| Data and analysis          | NumPy, Pandas, scikit-learn, PyYAML                              |
| Charts and visualizations  | Plotly, Matplotlib                                               |
| Testing                    | pytest, httpx                                                    |
| Packaging and deployment   | Docker, AWS ECR, AWS ECS                                         |

## Evaluation Snapshot

On the held-out COCO 2017 test split (**63 images, 507 labeled boxes**), the selected `yolo11s.pt` model achieved:

| Precision | Recall |   F1   | mAP@50 | mAP@50–95 |
| :-------: | :----: | :----: | :----: | :-------: |
|  0.8205   | 0.6312 | 0.7135 | 0.7149 |  0.5020   |

These are measured project results for the documented test split; they are not a guarantee of performance on every traffic scene. AWS deployment files and instructions are included, but this does not mean the app has already been deployed to AWS.

## 1. Input-to-Output Workflow & Architecture

```text
Uploaded image / uploaded video / single camera snapshot
    -> input validation and decoding
    -> configuration and preprocessing
    -> YOLO inference and class/confidence filtering
    -> bounding boxes, class labels, and confidence scores
    -> annotated image or processed video
    -> JSON/CSV results and summaries
    -> labeled-dataset evaluation and speed benchmarks
```

```mermaid
flowchart LR
    IN["Image / Video Upload / Batch Dir / Camera Snapshot"] --> VAL["Input Validation & Decoding (OpenCV / Pillow)"]
    VAL --> CFG["Config & ClassMapping (configs/default.yaml)"]
    CFG --> DET["YOLODetector (src/traffic_vision/detector.py)"]
    DET --> OUT["Annotated Media + JSON / CSV Exports"]
    DS["YOLO Dataset (data/processed/)"] --> EVAL["Evaluator & Speed Benchmarker (src/traffic_vision/evaluate.py)"]
    DET --> EVAL
    EVAL --> UI["Streamlit Operations Console (app/streamlit_app.py)"]
    OUT --> UI
```

See [docs/architecture.md](docs/architecture.md) for the full system and AWS deployment diagrams.

## 2. Genuine UI Screenshots & Example Outputs

### Streamlit Operations Console

|                                   Overview & Benchmark Summary                                   |                                               Analyze (Image Inference & Exports)                                                |
| :----------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------------: |
| ![Overview view showing session KPIs and dataset/benchmark summary](docs/assets/ui_overview.png) |           ![Analyze view showing side-by-side detections and JSON/CSV/PNG exports](docs/assets/ui_analyze_sample.png)            |
|       _Overview: session KPIs, active model (`yolo11s.pt`), and saved benchmark summary._        | _Analyze: `pexels-hoangquan-4677029.jpg` processed on CUDA (`107.4 ms`), with 33 detections, a structured table, and downloads._ |

|                                Evaluation & Cycle Comparison                                 |                             Camera Snapshot (Single-Frame Capture)                              |
| :------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------: |
| ![Evaluation view showing cycle comparison table and metrics](docs/assets/ui_evaluation.png) | ![Camera Snapshot view showing single-frame capture widget](docs/assets/ui_camera_snapshot.png) |
|    _Evaluation: build-and-improve cycle metrics, per-class charts, and confusion matrix._    |    _Camera Snapshot: single-frame `st.camera_input` capture with video-processing guidance._    |

### End-to-End Inference on Newly Added Media (`yolo11s.pt`, `conf=0.25`, `imgsz=640`)

These screenshots were captured directly from the running Streamlit application after uploading the newly added media files from `data/samples/` (post-upload processing on `CUDA:0`, without altering model weights or thresholds):

|                                                                             Uploaded Image (`pexels-hoangquan-4677029.jpg`)                                                                              |                                                                                              Uploaded Video (`13275193-hd_1920_1080_60fps.mp4`)                                                                                              |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
|                                             ![Streamlit image inference result on pexels-hoangquan-4677029.jpg](docs/assets/new_image_inference_result.png)                                              |                                                        ![Streamlit post-upload video inference result on 13275193-hd_1920_1080_60fps.mp4](docs/assets/new_video_inference_result.png)                                                        |
| _Image inference on `pexels-hoangquan-4677029.jpg`: 33 detected objects (cars, motorcycles, pedestrians, traffic lights, truck) with bounding boxes, confidence scores, and structured detection table._ | _Post-upload video inference on `13275193-hd_1920_1080_60fps.mp4` (`stride=2`, `max_frames=120`): 120 processed frames, 5,125 total detections, `35.4 ms` mean frame inference (`12.1 FPS`), annotated keyframes, and MP4/JSON/CSV exports._ |

### Annotated Outputs from the New Sample Images (`yolo11s.pt`, `conf=0.25`, `imgsz=640`)

Both images below are from `data/samples/` and were processed with the project detector on `CUDA:0`. The paired outputs use the same display dimensions for a consistent comparison.

|                                             `traffic_sample_01.jpg`                                             |                                              `traffic_sample_02.jpg`                                              |
| :-------------------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------------------------: |
| ![Annotated traffic sample 01 detecting a bus and four people](docs/assets/new_traffic_sample_01_annotated.jpg) | ![Annotated traffic sample 02 detecting cars, buses, and people](docs/assets/new_traffic_sample_02_annotated.jpg) |
|                  _5 detections: 1 `bus` and 4 `person` objects. The bus confidence is `0.93`._                  |           _22 detections: 18 `car`, 2 `bus`, and 2 `person` objects. Highest car confidence is `0.74`._           |

## 3. Supported Classes & Pretrained Limits

| Canonical ID | Class Name      | COCO-80 Source ID | Safety-Critical |
| :----------: | :-------------- | :---------------: | :-------------: |
|      0       | `person`        |         0         |       Yes       |
|      1       | `bicycle`       |         1         |       Yes       |
|      2       | `car`           |         2         |       No        |
|      3       | `motorcycle`    |         3         |       Yes       |
|      4       | `bus`           |         5         |       No        |
|      5       | `truck`         |         7         |       No        |
|      6       | `traffic light` |         9         |       Yes       |
|      7       | `stop sign`     |        11         |       Yes       |

Pretrained COCO weights only detect the 80 COCO categories. Unlisted classes (e.g., ambulances, construction cones, speed-limit signs, crosswalks, or potholes) are **not** detected unless custom-labeled training data is provided and trained via [scripts/train_model.py](scripts/train_model.py).

## 4. Local Installation & Quickstart

Verified on **Python `3.14.10`** (Windows 11 + RTX 3050 CUDA) and configured for **Python `3.11+`** in [.github/workflows/ci.yml](.github/workflows/ci.yml). Run all commands from the repository root:

```powershell
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Optional CUDA PyTorch (recommended if an NVIDIA GPU is available):
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install --no-build-isolation -e . --no-deps
```

### Model Weights Policy

Checkpoints (`*.pt`) are excluded from Git by [.gitignore](.gitignore). On first inference or app startup, Ultralytics downloads `yolo11s.pt` / `yolov8n.pt` automatically, or you can pre-populate `models/`:

```powershell
python -c "from ultralytics import YOLO; [YOLO(m) for m in ('yolo11s.pt', 'yolov8n.pt')]"
```

### Key Commands

```powershell
# Launch the Streamlit dashboard (Image, Uploaded Video, Batch, Camera Snapshot, Evaluation)
streamlit run app/streamlit_app.py

# Single image inference
python scripts/run_inference.py --source data/samples/pexels-hoangquan-4677029.jpg --output-dir outputs/samples

# Uploaded/local video inference
python scripts/run_inference.py --source data/samples/13275193-hd_1920_1080_60fps.mp4 --max-frames 120 --output-dir outputs/samples

# Batch directory inference
python scripts/run_inference.py --source data/samples --output-dir outputs/samples/batch_out

# Prepare 450-image stratified COCO 2017 val2017 dataset (or --mode custom --raw-dir <dir>)
python scripts/prepare_dataset.py --mode coco-val-stratified --max-images 450

# Evaluate accuracy and run separate speed benchmarks
python scripts/evaluate_model.py --split test --weights yolo11s.pt --conf 0.25 --run-id test_eval

# Run automated test suite
pytest
```

## 5. Measured Evaluation & Speed Benchmarks

All metrics were measured on a **450-image stratified subset of COCO 2017 `val2017`** (`3,243` boxes across all 8 classes: `train` `323` imgs / `2,233` boxes, `val` `64` imgs / `503` boxes, `test` `63` imgs / `507` boxes; `split_seed=42`, leakage-verified). Tuning/selection used `val` only; `test` was held out and evaluated once.

- **Held-Out Test Split (`63` images, `507` boxes, `imgsz=640`, `conf=0.25`, `IoU>=0.50`):**
  - **Baseline (`yolov8n.pt`):** Precision `0.7905` · Recall `0.5582` · F1 `0.6543` · mAP@50 `0.6167` · mAP@50-95 `0.4125`
  - **Selected (`yolo11s.pt`):** Precision **`0.8205`** · Recall **`0.6312`** · F1 **`0.7135`** · mAP@50 **`0.7149`** · mAP@50-95 **`0.5020`**
- **Separate Speed Benchmarks (`imgsz=640`, `5` warmup / `30` timed runs):**
  - **GPU (`cuda:0`, NVIDIA GeForce RTX 3050 Laptop GPU):** `yolov8n.pt` `p50=12.05 ms` (`82.16 FPS`) · `yolo11s.pt` `p50=18.40 ms` (`49.68 FPS`)
  - **CPU (`cpu`, 16-core x64):** `yolov8n.pt` `p50=44.86 ms` (`21.91 FPS`) · `yolo11s.pt` `p50=109.94 ms` (`8.99 FPS`)

Full cycle comparisons (Cycles 1–4), per-class tables, confusion matrices, and FP/FN error analysis are in [docs/evaluation_report.md](docs/evaluation_report.md).

## 6. Dataset Attribution, AWS Deployment & Limitations

- **Attribution:** COCO 2017 `val2017` annotations are **CC BY 4.0** (COCO Consortium; images subject to Flickr Creative Commons / COCO Terms of Use). Sample media in `data/samples/` (`pexels-hoangquan-4677029.jpg`, `13275193-hd_1920_1080_60fps.mp4`, `traffic_sample_01.jpg`, `traffic_sample_02.jpg`) are used for local and cloud demonstration. See [docs/dataset_and_licensing.md](docs/dataset_and_licensing.md).
- **Live AWS Cloud Deployment (ECR + ECS Fargate + ALB + CloudFront HTTPS):**
  - **Live HTTPS URL:** https://dkogcu074pqv6.cloudfront.net (health check: `/_stcore/health`)
  - **Container & Packaging:** [Dockerfile](Dockerfile) (`0.0.0.0:8501`, health check `/_stcore/health`) and [.dockerignore](.dockerignore)
  - **Cloud Stack:** Amazon ECR (`traffic-vision:latest`) → Amazon ECS Fargate (`1 vCPU / 4 GB`, `us-east-1`) → Application Load Balancer (sticky sessions) → Amazon CloudFront (`redirect-to-https`, `Managed-CachingDisabled` + `Managed-AllViewer`) → CloudWatch Logs (`/ecs/traffic-vision`)
  - **Cost-Control Automation:** Use [scripts/aws_stop.ps1](scripts/aws_stop.ps1) to scale down/remove compute & ALB (`$0.00/hr` idle) and [scripts/aws_start.ps1](scripts/aws_start.ps1) to bring the stack back online on the same HTTPS URL. See [docs/aws_deployment.md](docs/aws_deployment.md).
- **Known Limitations:**
  - Single-frame camera snapshots (`st.camera_input`) and post-upload video processing only; no continuous live streaming.
  - Small/distant objects account for `125/187` false negatives on the test split at `640px`.
  - Class imbalance: `stop sign` (`11` test boxes), `bus` (`16`), and `bicycle` (`19`) have fewer test instances than `person` (`212`) and `car` (`148`).
  - **Repository License:** No top-level `LICENSE` file has been added yet; choose and add an explicit open-source license before public release.

## 7. Documentation & Deliverables Index

- [Project Metadata](PROJECT_METADATA.json)
- [System Architecture](docs/architecture.md)
- [Dataset & Licensing](docs/dataset_and_licensing.md)
- [Evaluation & Benchmark Report](docs/evaluation_report.md)
- [AWS ECR & ECS Deployment Guide](docs/aws_deployment.md)
- [Source-Brief Traceability Checklist](docs/submission_checklist.md)
- [DEPI Submission Deliverables](docs/submissions/README.md) ([Proposal DOCX](docs/submissions/Project_Proposal_Traffic_Safety_Vision.docx) · [Technical Documentation DOCX](docs/submissions/Technical_Project_Documentation.docx))
- [Presentation Deck (12-Slide PPTX)](presentation/Traffic_Safety_Vision_Presentation.pptx)
- [Project Infographic (2560x1440 PNG)](infographic/Traffic_Safety_Vision_Infographic.png) · [Infographic README](infographic/README.md)
