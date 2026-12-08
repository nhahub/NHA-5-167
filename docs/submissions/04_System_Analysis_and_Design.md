# System Analysis and Design

## Problem and objective

Manual review of traffic imagery is repetitive and can miss objects. The system provides assistive detection and review for a bounded set of COCO categories, with measurable evaluation and exportable outputs. It is not a safety-certified system.

## Architecture

```mermaid
flowchart LR
  U[Analyst] --> UI[Streamlit UI]
  UI --> V[Input validation and decoding<br/>OpenCV / Pillow]
  V --> C[Config and class mapping]
  C --> D[YOLODetector]
  D --> R[Overlay renderer]
  D --> S[JSON / CSV serializer]
  R --> UI
  S --> UI
  DS[COCO or custom YOLO dataset] --> P[Dataset validation and split]
  P --> E[Evaluator and speed benchmarker]
  D --> E
  E --> UI
```

Core modules are `src/traffic_vision/config.py`, `classes.py`, `dataset.py`, `detector.py`, `evaluate.py`, and `serialization.py`; the user interface is `app/streamlit_app.py`. CLI entry points reside under `scripts/`. The same detector/evaluation code supports UI, command-line workflows, and tests.

## Context and deployment view

```mermaid
flowchart TB
  Browser[User Browser] --> ALB[Application Load Balancer]
  ALB --> ECS[ECS service: Fargate CPU or EC2 GPU]
  ECR[Amazon ECR image registry] --> ECS
  ECS --> CW[CloudWatch Logs]
  ECS -. optional future persistence .-> S3[Optional S3 exports]
```

This is the documented target topology. The repository includes Docker and AWS deployment instructions; cloud resources have not been created or verified. The app listens on port 8501 and uses `/_stcore/health`. Uploaded media and exports are temporary unless optional persistent storage is later implemented.

## Data model

There is no relational database in the implemented application. The central data objects are transient:

| Entity | Fields / structure | Relationship |
|---|---|---|
| MediaInput | source path/bytes, media type, dimensions, frame index | One input can produce many frames |
| Detection | class ID/name, confidence, bounding box coordinates | Many detections per frame |
| FrameResult | frame metadata, detections, timing, rendered output reference | Belongs to one media input |
| EvaluationRun | model/config, dataset split, metrics, per-class/error counts | Aggregates predictions against labels |
| DatasetManifest | image/label references, split, hashes, class counts, seed | Groups samples into train/val/test |

Dataset annotations use YOLO text rows with normalized `class_id cx cy width height`. Evaluation and inference results are written as files (JSON/CSV/images/video), not persisted in a database.

## Sequence: image inference

```mermaid
sequenceDiagram
  actor User
  participant UI as Streamlit UI
  participant IO as Validator/Decoder
  participant Model as YOLODetector
  participant Out as Renderer/Serializer
  User->>UI: Select image and run
  UI->>IO: Validate and decode
  IO-->>UI: Image array and metadata
  UI->>Model: Predict(configured weights and thresholds)
  Model-->>UI: Boxes, classes, confidence
  UI->>Out: Render and serialize
  Out-->>UI: Annotated image and JSON/CSV
  UI-->>User: Display results and downloads
```

## Activity flow

```mermaid
flowchart TD
  A[Choose input mode] --> B{Readable and supported?}
  B -- No --> E[Show actionable validation error]
  B -- Yes --> C[Load config and model]
  C --> D[Run inference]
  D --> F{Any detections?}
  F -- Yes --> G[Render boxes and serialize]
  F -- No --> H[Show empty result with original media]
  G --> I[Review and download]
  H --> I
```

## Interface and design principles

The Streamlit console groups overview, analysis, camera snapshot, evaluation, dataset/model and documentation views. The implementation emphasizes a clear upload-to-result flow, visible model settings, annotated media, tabular detail and export controls. The repository includes genuine UI screenshots. Accessibility review should continue to check keyboard use, labels, contrast and small-screen behavior as the interface evolves.

## Constraints

The detector is limited to eight configured categories from COCO-pretrained weights. No application database or public inference API exists. Continuous live video streaming is not supported. Deployment, uptime, cost, and production privacy/security controls have not been verified in a live AWS environment.
