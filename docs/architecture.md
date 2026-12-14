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
        CAM["Camera Snapshot (1-Frame)"]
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

## 2. AWS Cloud Deployment Architecture (CloudFront + ALB + ECS Fargate + ECR)

```mermaid
flowchart TB
    USR["User Browser<br/>HTTPS :443"] --> CF["Amazon CloudFront (HTTPS)<br/>redirect-to-https • CachingDisabled • AllViewer<br/>https://dkogcu074pqv6.cloudfront.net"]
    CF -->|HTTP :80| ALB["Application Load Balancer<br/>Sticky Sessions (lb_cookie)<br/>Health Check: GET /_stcore/health"]
    ALB -->|TCP :8501 only from alb-sg| ECS["Amazon ECS Fargate Service<br/>1 vCPU / 4 GB RAM • appuser (non-root)<br/>Port 8501"]
    CB["AWS CodeBuild (Temporary)<br/>BUILD_GENERAL1_SMALL + Docker"] -->|docker push| ECR["Amazon ECR<br/>traffic-vision:latest (scanOnPush)"]
    ECR -->|Pull Image| ECS
    IAM["IAM Role: ecsTaskExecutionRole<br/>(ECR Pull + CloudWatch Logs)"] --> ECS
    ECS --> CW["Amazon CloudWatch Logs<br/>/ecs/traffic-vision (7-day retention)"]
```

- **Deployed AWS Stack (`us-east-1`):** Amazon CloudFront (`E2PSWTER91QHPS`) provides HTTPS termination and WebSocket pass-through in front of `traffic-vision-alb` (with sticky sessions enabled for Streamlit), routing exclusively on port `8501` (`traffic-vision-ecs-sg`) to `traffic-vision-service` (`1 vCPU / 4 GB` Fargate).
- **Cost-Control Automation:** [scripts/aws_stop.ps1](../scripts/aws_stop.ps1) removes the ECS service, ALB, and Target Group (`$0.00/hr` idle while keeping ECR & CloudFront), and [scripts/aws_start.ps1](../scripts/aws_start.ps1) recreates them and syncs CloudFront automatically.

## 3. Design Principles

- **UI/Model Separation:** `YOLODetector` is instantiated once via `@st.cache_resource` keyed by `(weights, device)` so Streamlit widget reruns never reload model weights.
- **CPU/GPU Portability:** Device resolution (`auto` -> `cuda:0` if available else `cpu`) works identically on local RTX 3050 CUDA hardware and CPU-only AWS ECS Fargate containers.
- **Reproducibility:** Deterministic split seeds, pinned dependencies, machine-readable evaluation JSONs, and explicit hardware/parameter logging alongside every metric.
