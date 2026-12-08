# Implementation, Testing and Quality Assurance

## Implementation structure

| Area | Repository location | Responsibility |
|---|---|---|
| Configuration / class mapping | `configs/default.yaml`, `src/traffic_vision/config.py`, `classes.py` | Weights, thresholds, selected COCO IDs and canonical labels |
| Dataset preparation | `src/traffic_vision/dataset.py`, `scripts/prepare_dataset.py` | Validate media/labels, deduplicate, split and create manifest |
| Detector / serialization | `src/traffic_vision/detector.py`, `serialization.py` | Inference, overlays and structured output |
| Evaluation | `src/traffic_vision/evaluate.py`, `scripts/evaluate_model.py` | Accuracy, error analysis, timing and benchmark artifacts |
| User interface | `app/streamlit_app.py`, `app/styles.py` | Streamlit operations console |
| Automated tests | `tests/` | Config, class mapping, geometry, dataset, inference and app workflows |
| Packaging / CI | `Dockerfile`, `.github/workflows/ci.yml` | Container setup and automated CI test workflow |

## Technology stack

Python, Ultralytics YOLO, OpenCV, Pillow, NumPy, Pandas, scikit-learn, PyYAML, Streamlit, Plotly, Matplotlib, pytest, httpx, Docker, Amazon ECR/ECS, Application Load Balancer and CloudWatch Logs. The app has no relational database and exposes no external application API.

## Data and model protocol

The benchmark subset contains 450 COCO 2017 val2017 images and 3,243 boxes, split 323/64/63 images across train/validation/test using seed 42 and leakage checks. Model/threshold choice was made using validation data; the 63-image test set was held out and evaluated once. Selected settings are yolo11s.pt, 640 pixels, confidence 0.25, NMS IoU 0.45. The fine-tuning experiment on the small training subset regressed and was not selected.

## Test plan

| Test area | Scenario | Expected result | Evidence location |
|---|---|---|---|
| Configuration | Load default YAML and supported class mapping | Valid config; eight canonical classes | `tests/test_config_and_classes.py` |
| Geometry / serialization | Convert boxes and serialize detections | Stable normalized coordinates and structured output | `tests/test_geometry_and_serialization.py` |
| Dataset validation | Missing, malformed or out-of-range labels; duplicate media | Validation errors detected; leakage prevented | `tests/test_dataset.py` |
| Inference | Valid image/video input and output generation | Prediction objects and annotated outputs | `tests/test_inference_and_app.py`, sample outputs |
| UI | AppTest of key workflows | Expected UI state and response | `tests/test_inference_and_app.py` |
| Model quality | Evaluate selected and baseline weights on held-out split | Metrics match saved run artifacts | `docs/evaluation_report.md`, `outputs/evaluations/` |
| Performance | CPU/GPU timing with warmup and timed runs | Device-specific latency/FPS recorded | `outputs/benchmarks/` |
| Container | Build/run, health endpoint, uploads and logs | App responds on port 8501 and health check succeeds | Docker/AWS guide; local Docker CLI unavailable per checklist |
| User acceptance | Validate inputs, no detections, downloads and error messages | Clear result/error and usable exports | Recommended manual review before release |

## Test execution and status

Repository records indicate the automated suite and CI workflow are complete. CI is configured for Python 3.11 and 3.12 on GitHub Actions. This document consolidates existing evidence; it does not record a new test run. Docker build/deployment was not verified locally because the source checklist reports the Docker CLI was unavailable. AWS deployment remains prepared, not live.

## Reported results

| Model | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| Selected yolo11s, confidence 0.25 | 0.8205 | 0.6312 | 0.7135 | 0.7149 | 0.5020 |
| Baseline yolov8n, confidence 0.25 | 0.7905 | 0.5582 | 0.6543 | 0.6167 | 0.4125 |

Selected-model test errors: 70 false positives and 187 false negatives, with small/distant objects the largest false-negative category. This is a bounded benchmark, not production validation.

## Security, privacy and error handling

The repository excludes secrets and model checkpoints from source control. Upload validation and error handling are implemented in the app/pipeline. AWS task disk is ephemeral; durable retention is not included. Before external deployment, operators should configure least-privilege IAM, HTTPS, network access, upload limits, log retention and any required data retention controls. These operational settings are not claimed as already configured.

## Deployment strategy

Build the Docker image, publish to ECR, configure ECS using Fargate CPU or GPU-capable EC2, route via an ALB, and send logs to CloudWatch. The detailed commands and trade-offs are in `docs/aws_deployment.md`. An account-specific endpoint, uptime, cost, or production acceptance result does not exist in the supplied project evidence.
