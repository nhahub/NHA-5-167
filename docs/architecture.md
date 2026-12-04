# System Architecture

## 1. End-to-End Application & ML Pipeline Architecture

The system separates configuration, dataset preparation, YOLO model inference, evaluation, and the Streamlit operations UI into independent modules so the same core engine serves the web application, CLI scripts, automated tests, and Docker/AWS containers.

```mermaid
flowchart LR
    subgraph Inputs["Media & Data Sources"]
        IMG["Single Image / Batch Dir"]
        VID["Video File (.mp4/.avi/.mov)"]
        DS["COCO 2017 / Custom YOLO Dataset"]
    end

    subgraph DataPipe["Dataset & Validation Pipeline (src/traffic_vision/dataset.py)"]
        VAL["Image & Label Validator<br/>(Decode, Bounds, Class IDs, SHA-256)"]
        SPLIT["Leakage-Aware Splitter<br/>(Seed=42, 70/15/15 Train/Val/Test)"]
    end

    subgraph CoreCV["Modular Detection Engine (src/traffic_vision/detector.py)"]
        CFG["Config & ClassMapping<br/>(configs/default.yaml)"]
        YOLO["YOLODetector<br/>(yolo11n / yolov8n / yolo11s / fine-tuned)"]
        DRAW["Box & Safety Overlay Renderer"]
        SER["Structured Results<br/>(JSON / CSV / Detection Objects)"]
    end

    subgraph Eval["Evaluation & Benchmarking (src/traffic_vision/evaluate.py)"]
        ACC["IoU Evaluator<br/>(P, R, F1, mAP50, mAP50-95, CM, FP/FN)"]
        BENCH["Speed Benchmarker<br/>(Warmup, p50/p95 Latency, FPS)"]
    end

    subgraph UI["Streamlit Operations Dashboard (app/streamlit_app.py)"]
        OV["Overview & Class Distribution"]
        AN["Analyze (Image / Video / Batch)"]
        CAM["Camera / Video Processing"]
        EV["Evaluation & Error Analysis"]
        DM["Dataset & Model Registry"]
        DOC["Documentation & Limitations"]
    end

    DS --> VAL --> SPLIT
    SPLIT --> Eval
    IMG --> YOLO
    VID --> YOLO
    CFG --> YOLO
    YOLO --> DRAW --> UI
    YOLO --> SER --> UI
    YOLO --> Eval --> UI
```

## 2. AWS Target Deployment Architecture (ECR + ECS)

```mermaid
flowchart TB
    DEV["Developer / CI Workstation<br/>docker build & push"] --> ECR["Amazon ECR<br/>Container Registry"]
    ECR --> ECS["Amazon ECS Service<br/>(Fargate CPU Demo or EC2 GPU)"]
    ALB["Application Load Balancer<br/>HTTPS / HTTP :80 -> :8501<br/>Health Check: /_stcore/health"] --> ECS
    ECS --> CW["Amazon CloudWatch Logs<br/>(/ecs/traffic-vision)"]
    ECS -. "Optional persistent exports" .-> S3["Amazon S3<br/>(Optional; ephemeral container tmp by default)"]
    IAM["IAM Task Execution Role<br/>(ECR Pull + CloudWatch Logs)"] --> ECS
```

## 3. Design Principles

- **UI/Model Separation:** `YOLODetector` is instantiated once via `@st.cache_resource` keyed by `(weights, device)` so Streamlit widget reruns never reload model weights.
- **CPU/GPU Portability:** Device resolution (`auto` -> `cuda:0` if available else `cpu`) works identically on local RTX 3050 CUDA hardware and CPU-only AWS ECS Fargate containers.
- **Reproducibility:** Deterministic split seeds, pinned dependencies, machine-readable evaluation JSONs, and explicit hardware/parameter logging alongside every metric.
