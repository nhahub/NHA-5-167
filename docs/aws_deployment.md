# AWS Deployment Guide (Amazon ECR & Amazon ECS)

> [!IMPORTANT]
> This guide prepares the application for AWS deployment without creating any cloud resources or requiring AWS credentials during local development.

## 1. Architecture Overview

The containerized Streamlit + YOLO application runs on port `8501` (`0.0.0.0:8501`) and exposes Streamlit's built-in health check endpoint at `/_stcore/health`.

```text
Internet / User Browser
        │
        ▼ (HTTPS :443 / HTTP :80)
Application Load Balancer (ALB)
  └─ Health check: GET /_stcore/health (Port 8501)
  └─ Sticky sessions recommended for Streamlit WebSocket state
        │
        ▼
Amazon ECS Service (Private or Public Subnets)
  ├─ Container Image from Amazon ECR (<account>.dkr.ecr.<region>.amazonaws.com/traffic-vision:latest)
  ├─ Ephemeral task storage (/app/tmp for transient uploads)
  └─ Logs -> Amazon CloudWatch Logs (/ecs/traffic-vision)
```

## 2. CPU Demo vs. GPU Production Trade-offs

| Dimension | AWS ECS Fargate (CPU Demo) | AWS ECS on EC2 (`g4dn.xlarge` GPU) |
| :--- | :--- | :--- |
| **Recommended Use** | Capstone demo, low-concurrency image/short-video evaluation | Real-time multi-stream video analytics |
| **Compute Spec** | 2 vCPU, 4 GB RAM (or 4 vCPU, 8 GB RAM) | 4 vCPU, 16 GB RAM, 1× NVIDIA T4 (16 GB VRAM) |
| **Expected Inference** | ~75–120 ms/frame (`yolov8n` / `yolo11n`, 8–13 FPS) | ~10–25 ms/frame (`yolo11s`, 40+ FPS) |
| **Ops Overhead** | Serverless (no EC2 host management) | Requires ECS GPU AMI & capacity provider |
| **Approx. Cost Profile** | Lowest (pay per running task-hour; easy to scale to 0) | Higher hourly EC2 instance cost |

**Recommendation:** Use **ECS Fargate (2 vCPU, 4 GB RAM)** with `yolo11n.pt` or `yolov8n.pt` for demonstrations, and switch to `yolo11s.pt` on a `g4dn.xlarge` EC2 capacity provider if high-throughput continuous video processing is needed.

## 3. Model Weights, Dataset, and Temporary Storage Policy

- **Model Weights Handling:** Checkpoints (`*.pt`) are excluded from Git via `.gitignore`. Before running `docker build` from the repository root, either:
  1. **Pre-bake weights (recommended for private VPC subnets):** Download `yolo11s.pt` / `yolov8n.pt` into `models/` locally before building the Docker image, or
  2. **Runtime download:** Allow outbound HTTPS from the ECS task (via public subnet or NAT Gateway) so Ultralytics downloads the configured weight file on first startup.
- **Dataset Handling:** Training/evaluation datasets (`data/raw/`, `data/processed/`) are excluded by `.dockerignore` to keep the runtime container lean. Only small CC BY 4.0 demo media (`data/samples/`) and evaluation JSON summaries (`outputs/evaluations/`, `outputs/benchmarks/`) are packaged into the image.
- **Amazon S3 is NOT required.** Uploaded images and videos are stored temporarily inside `/app/tmp/` during active inference and cleaned up automatically after processing (or lost when the ECS task stops).
- **Retention behavior:** Because Fargate task ephemeral storage is non-persistent, do not rely on container disk for long-term audit storage. If persistent export archiving is added later, attach an IAM Task Role with `s3:PutObject` scoped to a dedicated bucket prefix.

## 4. Step-by-Step Build & Publish to Amazon ECR

### Step 1: Verify the Docker image locally (where Docker is installed)

```bash
docker build -t traffic-vision:latest .
docker run --rm -p 8501:8501 traffic-vision:latest
```

Verify in your browser at `http://localhost:8501` and check health at `http://localhost:8501/_stcore/health`.

### Step 2: Create an Amazon ECR Repository

Using AWS Console (or AWS CloudShell):

```bash
aws ecr create-repository \
  --repository-name traffic-vision \
  --image-scanning-configuration scanOnPush=true \
  --region us-east-1
```

### Step 3: Authenticate Docker and Push Image to ECR

Replace `<AWS_ACCOUNT_ID>` and `<REGION>` with your account values:

```bash
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com

docker tag traffic-vision:latest <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/traffic-vision:latest
docker push <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/traffic-vision:latest
```

> [!TIP]
> If your workstation lacks Docker, open **AWS CloudShell** or use **AWS CodeBuild** with a source zip to build and push the `Dockerfile` directly inside AWS.

## 5. Amazon ECS (Fargate) Deployment Steps

1. **IAM Roles:**
   - Ensure `ecsTaskExecutionRole` exists with managed policy `AmazonECSTaskExecutionRolePolicy` (grants ECR image pull and CloudWatch Logs write permissions).
   - No custom Task Role secrets are required unless optional S3 integration is added later; never bake `.env` files or AWS keys into the image.
2. **CloudWatch Log Group:**
   - Create log group `/ecs/traffic-vision` with a 7-day or 14-day retention policy to control costs.
3. **ECS Cluster:**
   - ECS Console → **Clusters** → **Create cluster** → Name: `traffic-vision-cluster` → Infrastructure: **AWS Fargate (serverless)**.
4. **Task Definition:**
   - Family: `traffic-vision-task`
   - Launch type: **AWS Fargate**, OS/Arch: **Linux/X86_64**
   - CPU: **2 vCPU**, Memory: **4 GB**
   - Container:
     - Name: `traffic-vision-app`
     - Image URI: `<AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/traffic-vision:latest`
     - Port mapping: `8501` (TCP)
     - Health check command: `["CMD-SHELL", "curl -f http://localhost:8501/_stcore/health || exit 1"]`
     - Logging: `awslogs` driver -> `/ecs/traffic-vision`
5. **Networking & Application Load Balancer (ALB):**
   - Create a Security Group for the ALB allowing inbound TCP `80` (or `443` with ACM TLS certificate) from your allowed IP range (or `0.0.0.0/0` for public demo).
   - Create a Security Group for the ECS tasks allowing inbound TCP `8501` **only from the ALB Security Group**.
   - Configure the ALB Target Group (Target type: `IP`, Port: `8501`, Health check path: `/_stcore/health`, **Enable sticky sessions** so Streamlit's WebSocket session remains pinned to one task).
6. **Create ECS Service:**
   - Desired tasks: `1`
   - Attach the ALB and Target Group (`8501`).
   - Wait for task status `RUNNING` and ALB target health `Healthy`, then open the ALB DNS URL.

## 6. Secrets & Configuration Management

- Runtime tuning (`CONFIDENCE`, etc.) can be injected via non-sensitive ECS environment variables or mounted YAML config; never commit credentials.
- Any future API tokens should be stored in **AWS Secrets Manager** or **SSM Parameter Store** and referenced via ECS `secrets` in the Task Definition.

## 7. Cleanup After Demonstration (Avoid Ongoing Charges)

Delete resources in reverse order so no billable ALB, NAT Gateway, or ECS tasks remain running:

1. **ECS Service:** Update desired count to `0`, then delete the service `traffic-vision-service`.
2. **ECS Cluster:** Delete `traffic-vision-cluster`.
3. **Load Balancer & Target Group:** Delete the ALB, its Target Group, and custom Security Groups.
4. **ECR Repository:** Delete repository `traffic-vision` (check "Force delete" to remove pushed images).
5. **CloudWatch Logs:** Delete log group `/ecs/traffic-vision`.

## 8. Deployed CloudFront HTTPS, Fargate Sizing & Cost-Control Scripts

- **Live HTTPS Endpoint:** `https://dkogcu074pqv6.cloudfront.net` (Amazon CloudFront distribution `E2PSWTER91QHPS` with `redirect-to-https`, `Managed-CachingDisabled`, and `Managed-AllViewer` for Streamlit WebSockets, forwarding HTTP `:80` to `traffic-vision-alb`).
- **Deployed Fargate & Network Config (`us-east-1`):** `traffic-vision-task` runs on **1 vCPU / 4 GB RAM** (`appuser` non-root in `Dockerfile`), built via **AWS CodeBuild** (`BUILD_GENERAL1_SMALL`) to **Amazon ECR** (`scanOnPush=true`), behind `traffic-vision-alb-sg` (`TCP 80`) -> `traffic-vision-ecs-sg` (`TCP 8501` from ALB only) with `/ecs/traffic-vision` CloudWatch Logs (`7-day` retention).
- **Pause Compute & ALB (`$0.00/hr` idle):** Run `powershell -ExecutionPolicy Bypass -File .\scripts\aws_stop.ps1` (removes the ECS service, ALB, and Target Group while preserving ECR and CloudFront).
- **Resume on Same HTTPS URL (~3–5 min):** Run `powershell -ExecutionPolicy Bypass -File .\scripts\aws_start.ps1` (recreates Target Group with sticky sessions, ALB, syncs CloudFront origin, and starts ECS Fargate).
