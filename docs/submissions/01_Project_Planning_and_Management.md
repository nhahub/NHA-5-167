# Project Planning and Management

## Project

**Traffic & Safety Vision - Real-Time Traffic and Safety Object Detection**  
DEPI Round 5 | AI & Data Science | Group ONL5_AIS8_S1  
Supervisor: Samira Khalaf | Skills Dynamix

## Objective and scope

Deliver a reproducible computer-vision application that detects eight selected COCO road-user and traffic-safety classes in uploaded images, videos, image batches, and single camera snapshots. The deliverables include inference and export workflows, dataset preparation, evaluation and speed benchmarking, automated tests, documentation, Docker packaging, and AWS ECR/ECS deployment instructions. A live AWS service, continuous live video, and classes outside the configured COCO subset are not included.

## Work breakdown and schedule

The supplied DEPI graphic places team formation/planning in Week 5, instructor review in Week 7, requirements in Weeks 9-10, design from Week 12, and final presentation in Week 21. The project repository documents implementation, tests, and deployment packaging as completed. The week-by-week entries below map completed artifacts to those gates; they are not claims of dated historical sign-offs.

| Phase / gate | Planned window | Work and outputs | Accountable role |
|---|---:|---|---|
| Team formation and planning | Week 5 | Confirm scope, roles, proposal and success measures | Ahmed (leader), both |
| Instructor review | Week 7 | Present proposal and incorporate lecturer feedback | Ahmed (leader); feedback record pending |
| Requirements gathering | Weeks 9-10 | Stakeholders, use cases, functional/non-functional requirements | Both |
| Analysis and design | From Week 12 | Architecture, data flow, UI, dataset/model design | Ahmed (architecture/UI), Gasser (data/model) |
| Implementation and improvement | Weeks 13-19 | Dataset pipeline, detector, Streamlit workflows, evaluation cycles, exports | Gasser (dataset/model); Ahmed (UI/integration) |
| Integration, testing and packaging | Weeks 19-20 | Automated tests, CI, Docker and AWS deployment guide | Ahmed (testing/packaging), Gasser (evaluation) |
| Final presentation and handover | Week 21 | Demonstration, final documentation, project results and Q&A | Both; Ahmed coordinates |

## Deliverables and acceptance measures

| Deliverable | Acceptance evidence |
|---|---|
| Detection application | Image/video/batch/snapshot workflows; annotated output and JSON/CSV export |
| Dataset preparation | 450-image COCO 2017 subset, 3,243 boxes, deterministic 70/15/15 split, leakage checks |
| Model evaluation | Validation-based selection; one held-out test run over 63 images and 507 boxes; report P/R/F1/mAP |
| Speed report | Separate CPU/GPU latency and throughput measurements |
| Quality | Automated test suite and GitHub Actions CI configuration |
| Deployment handover | Dockerfile and ECR/ECS guide; no claim of cloud deployment |

## Team roles and resource allocation

| Team member | Responsibilities |
|---|---|
| Ahmed Mohamed Abdul Salam Mansour (Team Leader) | System architecture, Streamlit UI, testing/CI, AWS packaging, coordination and submission |
| Gasser Waled Ahmed Ali | Dataset engineering, model selection, build-and-improve cycles, evaluation and benchmarks |

Resources: Python environment, Ultralytics pretrained weights, COCO-derived subset, local CUDA-capable RTX 3050 for GPU measurements, CPU fallback, Streamlit, Docker configuration, and AWS account access for any future live deployment. The provided metadata lists two team members; no additional members are assumed.

## Risk register

| Risk | Likelihood / impact | Response |
|---|---|---|
| Small/distant objects missed | High / high | Report false negatives; collect representative labeled data and evaluate targeted improvements |
| COCO category coverage is limited | High / medium | State the eight-class scope; require labeled custom data before adding classes |
| Dataset leakage or biased results | Medium / high | Deduplicate, group related frames, deterministic split, validation-only tuning and held-out test discipline |
| CPU throughput below interactive video needs | Medium / medium | Expose hardware trade-offs; select CPU-friendly model or GPU target for workload |
| Model weight download or cloud account unavailable | Medium / medium | Support local weight provisioning; keep secrets out of source; document manual AWS steps |
| Ephemeral deployment storage loses exports | Medium / medium | Explain temporary storage; add persistent storage only if an explicit retention requirement exists |

## KPIs

| KPI | Measurement | Project evidence / target |
|---|---|---|
| Detection quality | Held-out precision, recall, F1, mAP@50, mAP@50-95 | Measured: 0.8205, 0.6312, 0.7135, 0.7149, 0.5020 respectively |
| Inference throughput | Timed FPS and latency, reported per device | GPU yolo11s 38.95-49.68 FPS; CPU yolo11s 8.99 FPS in recorded benchmarks |
| Workflow coverage | Successful supported input modes and export formats | Image, uploaded video, batch, snapshot; annotated media, JSON/CSV |
| Reproducibility | Split seed, leakage check, recorded evaluation artifacts | Seed 42; held-out test report and benchmark JSONs |
| Reliability | Automated tests and CI execution | Test suite and CI workflow exist; no uptime KPI claimed because service is not deployed |
| Adoption / uptime | Usage telemetry / production monitoring | Not measured; requires deployment and consented telemetry |

## Governance and assumptions

Source repository and CI artifacts are the system-of-record. Model checkpoints and credentials are not committed. The current supervisor is listed in metadata; lecturer feedback, approvals, dated meeting notes, and final grades were not supplied and must be added when confirmed.
