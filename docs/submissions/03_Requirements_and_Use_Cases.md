# Requirements and Use Cases

## Stakeholders

| Stakeholder | Need |
|---|---|
| Demo operator / analyst | Upload supported media, inspect detections and export results |
| Project team | Reproduce dataset preparation, inference and evaluation |
| Supervisor / evaluator | Understand scope, roles, evidence, limitations and deliverables |
| Deployment operator | Package and host the app in their own AWS account |

## Functional requirements

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---:|---|
| FR-01 | Load configured YOLO weights and map supported COCO IDs to eight canonical classes | Must | Config/class unit coverage |
| FR-02 | Accept and validate images for inference | Must | Image inference and error handling |
| FR-03 | Accept uploaded videos and process frames using configured limits/stride | Must | Video inference and annotated output |
| FR-04 | Process a directory of supported images in batch | Must | CLI batch workflow and outputs |
| FR-05 | Capture and analyze a single camera snapshot | Should | Streamlit camera workflow |
| FR-06 | Draw bounding boxes, class labels and confidence values | Must | Rendered prediction examples |
| FR-07 | Export structured detections in JSON and CSV, plus annotated media | Must | Serialization and download workflow |
| FR-08 | Prepare YOLO datasets; validate labels, deduplicate, and split deterministically | Must | Manifest, leakage check and dataset tests |
| FR-09 | Evaluate P/R/F1/mAP and error examples on labeled data | Must | Evaluation report and JSON artifacts |
| FR-10 | Benchmark latency/throughput independently on CPU/GPU | Should | Benchmark JSON and report |
| FR-11 | Present overview, analysis and evaluation in Streamlit | Must | App screens and AppTest coverage |
| FR-12 | Package for Docker and document AWS ECR/ECS deployment | Should | Dockerfile and deployment guide |

## Non-functional requirements

| ID | Requirement | Constraint / acceptance |
|---|---|---|
| NFR-01 | Reproducibility | Seeded 70/15/15 split with manifest and leakage checks |
| NFR-02 | Portability | CPU fallback and optional CUDA execution |
| NFR-03 | Responsiveness | Measure, report and avoid promising a fixed rate across hardware |
| NFR-04 | Security | No credentials or account-specific identifiers in source; validate uploads |
| NFR-05 | Privacy / retention | Uploaded media temporary by default; exports not retained in AWS task storage |
| NFR-06 | Usability | Clear input modes, status, results, limits and export controls |
| NFR-07 | Maintainability | Modular config, detector, dataset, evaluation, UI and CLI code |
| NFR-08 | Reliability | Handle invalid/unreadable media and inference failures without claiming production uptime |
| NFR-09 | Scope transparency | State COCO class limits, evaluation sample caveats and non-live deployment status |

## User stories

- As an analyst, I want to upload a road image and see labeled boxes so I can review likely objects quickly.
- As an analyst, I want to process an uploaded video and export an annotated result and machine-readable detections.
- As an operator, I want to process a directory of images consistently and keep outputs organized.
- As a reviewer, I want to see model metrics, per-class results and errors so I can judge where the detector fails.
- As a developer, I want deterministic dataset splits and benchmark artifacts so I can reproduce model comparisons.
- As a deployment operator, I want clear container and AWS steps while keeping credentials in my own environment.

## Use case descriptions

### UC-01 Analyze image

Actor: Analyst. Preconditions: application available and a readable supported image selected. Flow: choose image, set supported inference controls, run detector, inspect overlay and detection table, download annotated image/JSON/CSV. Exceptions: unsupported format, corrupt image, no detections, model unavailable.

### UC-02 Analyze uploaded video

Actor: Analyst. Preconditions: supported video within configured upload/frame limits. Flow: upload video, choose processing stride/limits if exposed, decode and infer on selected frames, review summary and output, download annotated video and structured data. Exceptions: codec/decode failure, excessive size, no detections.

### UC-03 Evaluate detector

Actor: Project team. Preconditions: prepared labeled split and available checkpoint. Flow: load config, run inference, match predictions to ground truth by IoU, calculate metrics and error categories, save JSON and report. Validation drives selection; held-out test is evaluated once after selection.

### UC-04 Deploy container

Actor: Deployment operator. Preconditions: Docker and AWS account permissions available. Flow: build image, push to ECR, configure ECS and networking/logging per deployment guide, check Streamlit health endpoint. Deployment is not yet confirmed as live.
