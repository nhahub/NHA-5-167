# Project Infographic — Traffic & Safety Vision

**DEPI Round 5 — Skills Dynamix** | **Track:** AI & Data Science | **Group:** `ONL5_AIS8_S1`  
**Instructor / Supervisor:** Samira Khalaf  
**Team Members:** Ahmed Mohamed Abdul Salam Mansour (Team Leader) & Gasser Waled Ahmed Ali

---

## Preview

![Traffic & Safety Vision Infographic](Traffic_Safety_Vision_Infographic.png)

---

## Asset Specifications

| Property | Value |
|---|---|
| File Name | [`Traffic_Safety_Vision_Infographic.png`](Traffic_Safety_Vision_Infographic.png) |
| Format & Aspect Ratio | Single-slide landscape PNG (`16:9`) |
| Resolution | `2560 × 1440` pixels (exceeds DEPI minimum `1920 × 1080`) |
| Mirror Copy | [`../docs/submissions/Project_Infographic.png`](../docs/submissions/Project_Infographic.png) |
| Compliance Record | [`../docs/07_Final_Delivery/Infographic_Compliance_Checklist.md`](../docs/07_Final_Delivery/Infographic_Compliance_Checklist.md) |

---

## Sections Covered

| # | Section | Summary of Verified Content |
|---:|---|---|
| 1 | **Road-Safety Problem** | Detection of 8 road-user & safety-critical classes across uploaded images, post-upload videos, batches, and single-frame snapshots, with PNG/MP4/JSON/CSV exports. |
| 2 | **Dataset & Curation** | 450-image stratified COCO 2017 `val2017` subset (`3,243` bounding boxes; `train=323`, `val=64`, `test=63`, `split_seed=42`, zero cross-split leakage). |
| 3 | **Model Selection (Val)** | Build-and-improve validation comparison across Cycles 1–4 (`yolov8n.pt`, `yolo11n.pt`, `yolo11s.pt`, fine-tuned `yolo11n`), selecting `yolo11s.pt` (`mAP@50 = 0.6403`). |
| 4 | **Held-Out Test Evaluation** | `yolo11s.pt` on `test` (`63` images / `507` boxes): `mAP@50 = 71.49%` (`+9.82%` over `yolov8n.pt`), `Precision = 82.05%`, `Recall = 63.12%`, `F1 = 71.35%`, `mAP@50-95 = 50.20%`. |
| 5 | **Inference, Eval & Verification** | 5-stage workflow plus warmup-separated benchmarks (`49.68 FPS` / `20.13 ms` CUDA; `8.99 FPS` / `111.23 ms` CPU), live HD media E2E results, and `pytest` (`22 passed, 1 skipped`). |
| 6 | **Operations Console & AWS** | Streamlit 4-view console packaged in Docker (port `8501`, `/_stcore/health`) with AWS ECR, ECS Fargate + ALB, and CloudWatch reference architecture. |
| 7 | **Technology Stack** | `Python 3.11+`, `YOLO11s`, `PyTorch`, `OpenCV`, `Streamlit`, `Plotly`, `pytest`, `Docker / AWS`. |
| 8 | **Project Team** | Supervisor Samira Khalaf; Ahmed Mohamed Abdul Salam Mansour (Team Lead) and Gasser Waled Ahmed Ali. |
