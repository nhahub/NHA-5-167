from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs'/'submissions'
OUT.mkdir(parents=True,exist_ok=True)
NAVY='29333A'; BLUE='26766D'; CYAN='57906F'; GOLD='D08B36'; GREEN='547A52'; LIGHT='F8F7F3'; GRAY='65716F'

def shade(cell,color):
    pr=cell._tc.get_or_add_tcPr(); el=OxmlElement('w:shd'); el.set(qn('w:fill'),color); pr.append(el)

def base(title,subtitle):
    d=Document(); sec=d.sections[0]; sec.top_margin=Inches(.65); sec.bottom_margin=Inches(.65); sec.left_margin=Inches(.75); sec.right_margin=Inches(.75)
    styles=d.styles; styles['Normal'].font.name='Aptos'; styles['Normal'].font.size=Pt(9.5); styles['Normal'].font.color.rgb=RGBColor.from_string(NAVY)
    for s in ['Heading 1','Heading 2','Heading 3']:
        styles[s].font.name='Aptos Display'; styles[s].font.color.rgb=RGBColor.from_string(BLUE)
    p=d.add_paragraph(); p.style='Title'; p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(title); r.bold=True; r.font.color.rgb=RGBColor.from_string(NAVY); r.font.size=Pt(25)
    p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(subtitle); r.font.size=Pt(11); r.font.color.rgb=RGBColor.from_string(CYAN)
    p=d.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run('DEPI Round 5  |  AI & Data Science  |  ONL5_AIS8_S1').bold=True
    return d

def bullets(d,items):
    for x in items: d.add_paragraph(x,style='List Bullet')

def table(d,headers,rows):
    t=d.add_table(rows=1,cols=len(headers)); t.style='Light Shading Accent 1'
    for i,h in enumerate(headers): t.rows[0].cells[i].text=h; shade(t.rows[0].cells[i],NAVY)
    for c in t.rows[0].cells:
        for r in c.paragraphs[0].runs: r.font.color.rgb=RGBColor(255,255,255); r.bold=True
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row): cells[i].text=str(v)
    return t

# Proposal, aligned to supplied four-week proposal form
d=base('Project Proposal','Traffic & Safety Vision - Real-Time Traffic and Safety Object Detection')
d.add_heading('Project Overview',1)
d.add_paragraph('A computer-vision application that detects selected road users and traffic-safety objects in images, uploaded videos, batches, and single camera snapshots. It combines Ultralytics YOLO inference, evaluation tools, and a Streamlit interface for reviewing and exporting results.')
d.add_heading('Objective',1); d.add_paragraph('Build and evaluate a usable, reproducible traffic-object detection system, report measured quality and speed, and package the application for containerized deployment.')
d.add_heading('Scope and Design',1); bullets(d,['Eight COCO-derived classes: person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign.','Image, uploaded-video, batch-image, and single-frame camera snapshot workflows; annotated media and JSON/CSV outputs.','Held-out evaluation, error analysis, CPU/GPU benchmarks, Docker packaging, and AWS ECR/ECS deployment guidance.','Continuous live video streaming, unsupported COCO categories, and a deployed AWS service are outside the delivered scope.'])
d.add_heading('Tools and Technologies',1); d.add_paragraph('Python, Ultralytics YOLO11s (YOLOv8n baseline), OpenCV, Pillow, NumPy, Pandas, scikit-learn, PyYAML, Streamlit, Plotly, Matplotlib, pytest, Docker, AWS ECR and ECS. No application database or public API is part of the implemented system.')
d.add_heading('Team and Responsibilities',1)
table(d,['Member','Role'],[['Ahmed Mohamed Abdul Salam Mansour','Team Leader; system architecture, Streamlit UI, testing/CI, AWS packaging'],['Gasser Waled Ahmed Ali','Dataset engineering, YOLO model selection, improvement cycles, evaluation and benchmarks']])
d.add_paragraph('Supervisor: Samira Khalaf | Company: Skills Dynamix')
weeks=[('Week 1 - Planning and requirements','Ahmed: scope, architecture and user workflow. Gasser: dataset/model options and evaluation approach.','Approved proposal, scope, roles and acceptance metrics.'),('Week 2 - Dataset and baseline','Gasser: prepare/validate stratified dataset and baseline model evaluation. Ahmed: configure project structure and inference interface.','Leakage-checked dataset manifest, baseline metrics and runnable inference.'),('Week 3 - Build, improve and integrate','Gasser: compare model/threshold cycles and analyze errors. Ahmed: complete image/video/batch/camera UI, exports, automated tests and container setup.','Integrated application, evaluation report, tests and deployment configuration.'),('Week 4 - Verification and handover','Both: review held-out results, documentation, user workflow and final demonstration materials; Ahmed coordinates packaging.','Technical documentation, benchmark/evaluation artifacts, user instructions and presentation assets.')]
for title,tasks,deliver in weeks:
    d.add_heading(title,1); d.add_paragraph(tasks); d.add_paragraph('Deliverables: '+deliver)
d.add_heading('Success Measures',1); bullets(d,['Held-out test metrics reported across all eight classes (precision, recall, F1, mAP@50 and mAP@50-95).','Reproducible data splits with leakage checks and a separate held-out test evaluation.','Measured CPU/GPU latency and throughput; automated tests for core functionality.','Working image, video, batch, and single-frame workflows with downloadable results.'])
d.add_heading('Risks and Mitigation',1); table(d,['Risk','Mitigation'],[['Small/distant objects missed; pretrained class limits','Report per-class/error analysis and limitations; use supported classes only; gather larger domain labels for future fine-tuning.'],['Limited GPU or deployment resources','Support CPU fallback and document CPU/GPU trade-offs; provide container deployment steps.'],['Dataset leakage or misleading evaluation','Deduplicate and group related frames; deterministic split seed; select on validation and evaluate held-out test once.'],['Cloud credentials or account settings unavailable','Keep IDs/secrets out of source; document manual ECR/ECS steps; deployment remains prepared, not claimed as live.']])
d.save(OUT/'Project_Proposal_Traffic_Safety_Vision.docx')

# Technical and project documentation
d=base('Project Documentation','Traffic & Safety Vision')
d.add_heading('Executive Summary',1); d.add_paragraph('Traffic & Safety Vision is a real-time capable computer-vision application for detecting eight selected traffic and road-safety categories from uploaded media. It pairs a modular YOLO inference engine with a Streamlit operations console and reproducible evaluation. The selected yolo11s model achieved 0.8205 precision, 0.6312 recall, 0.7135 F1 and 0.7149 mAP@50 on the project’s held-out 63-image test split (507 labeled boxes). These benchmark results describe this test subset and do not guarantee performance in arbitrary road environments.')
d.add_heading('1. Problem, Objectives and Scope',1); d.add_paragraph('Reviewing traffic imagery manually is slow and inconsistent. This project provides an assistive detector that highlights supported road users and traffic objects, processes uploaded media, and exposes measurable model behavior. It is a prototype and analysis tool; it is not an autonomous enforcement or safety decision system.')
bullets(d,['Detect eight mapped COCO categories; do not claim ambulances, cones, crosswalks, speed-limit signs or potholes.','Support uploaded images, uploaded video, batch inference and single-frame camera capture.','Export annotated media and structured JSON/CSV detection results.','Provide evaluation, error analysis, CPU/GPU benchmarks, Docker packaging and documented AWS deployment steps.'])
d.add_heading('2. Stakeholders and Use Cases',1); table(d,['Stakeholder','Need'],[['Demo/operator','Upload supported media, configure inference and inspect detections.'],['Project team','Reproduce dataset preparation, model evaluation and benchmark results.'],['Supervisor/evaluator','Review scope, roles, measured outcomes, limitations and deliverables.'],['Deployment operator','Build container and follow documented ECR/ECS steps using their own account.']])
d.add_heading('Primary Use Cases',2); bullets(d,['Analyze image: upload, validate, infer, inspect boxes/table, download annotated image and JSON/CSV.','Analyze video: upload, process selected frames, review summary and export annotated video/results.','Evaluate model: load prepared dataset split, compute metrics and inspect per-class/error outputs.','Prepare dataset: validate images/labels, deduplicate and create deterministic train/validation/test splits.'])
d.add_heading('3. Requirements',1); d.add_heading('Functional',2); bullets(d,['Map COCO IDs to eight canonical project classes and filter detections by confidence and NMS IoU.','Process images, video, batch directories and single camera snapshots; render boxes, labels and confidence.','Serialize structured predictions and expose summary/evaluation views in Streamlit.','Prepare YOLO-format datasets, check integrity and split leakage, evaluate accuracy, and benchmark inference speed.'])
d.add_heading('Non-functional and Constraints',2); bullets(d,['Reproducible dataset splitting uses seed 42 and 70/15/15 train/validation/test ratios.','Model can run on CUDA or CPU; measured speed depends on hardware and weights.','Uploads are temporary; AWS task storage is ephemeral by default. Secrets are not included.','Pretrained COCO weights constrain detections to COCO categories; the app does not provide continuous live video streaming.'])
d.add_heading('4. Architecture and Data Flow',1); d.add_paragraph('The system separates configuration and class mapping, dataset preparation, detector/inference, evaluation and benchmarking, serialization, and the Streamlit UI. CLI scripts and the UI use the same core detector and evaluation modules.')
table(d,['Stage','Component','Input / Output'],[['1','Media validation (OpenCV/Pillow)','Image/video upload -> decoded frames'],['2','Configuration and class mapping','YAML settings -> selected weights, thresholds and class subset'],['3','YOLODetector','Frame -> boxes, class IDs and confidence scores'],['4','Renderer and serialization','Predictions -> annotated media, JSON/CSV and summaries'],['5','Evaluator and benchmarker','Labeled split/model -> P, R, F1, mAP, confusion/error and timing'],['6','Streamlit console','Results -> overview, analysis, camera snapshot and evaluation views']])
d.add_heading('System Context',2); d.add_paragraph('Users interact through the Streamlit application or command-line scripts. The model weights are loaded locally or downloaded by Ultralytics at runtime. COCO-derived data supports evaluation. The documented AWS target uses a Docker image in ECR, an ECS service (Fargate CPU or EC2 GPU), an Application Load Balancer and CloudWatch Logs. AWS deployment is prepared/documented; no live AWS deployment is claimed.')
d.add_heading('5. Data and Model',1); d.add_paragraph('The evaluation subset contains 450 stratified images from COCO 2017 val2017 and 3,243 labeled boxes: 323 train images / 2,233 boxes, 64 validation images / 503 boxes, and 63 test images / 507 boxes. Split seed is 42, with leakage checks. Model/threshold selection used validation only; the held-out test split was evaluated once after selection.')
table(d,['Class','Class','Class','Class'],[['person','bicycle','car','motorcycle'],['bus','truck','traffic light','stop sign']])
d.add_paragraph('Selected configuration: yolo11s.pt, image size 640, confidence 0.25, NMS IoU 0.45. YOLOv8n is the baseline and CPU-friendly alternative. Model checkpoints are excluded from Git; the app may fetch them on first use.')
d.add_heading('6. Evaluation and Results',1); table(d,['Test configuration','Precision','Recall','F1','mAP@50','mAP@50-95'],[['yolo11s.pt, conf 0.25','0.8205','0.6312','0.7135','0.7149','0.5020'],['yolov8n.pt baseline, conf 0.25','0.7905','0.5582','0.6543','0.6167','0.4125']])
d.add_paragraph('On the held-out subset the selected configuration improved F1 by 0.0592 and mAP@50 by 0.0982 over the baseline. On an RTX 3050, the yolo11s benchmark recorded 20.13-25.67 ms mean latency and 38.95-49.68 processed FPS across the reported runs. On the 16-core CPU, the measured yolo11s result was 111.23 ms mean and 8.99 FPS. These measurements are hardware- and workload-specific.')
d.add_paragraph('Error analysis on the selected test run recorded 70 false positives and 187 false negatives. Most false negatives involved small or distant objects. Rarer test classes include stop sign (11 instances), bus (16) and bicycle (19), so their metrics are less stable.')
d.add_heading('7. Implementation, UI and Operations',1); bullets(d,['Python 3.11+ project configuration; tested project README documents Windows 11, Python 3.14.10 and RTX 3050 CUDA.','Streamlit interface for overview, image/video/batch analysis, camera snapshots and evaluation.','Docker image listens on port 8501; Streamlit health endpoint is /_stcore/health.','AWS target: ECR registry, ECS Fargate CPU demo or ECS EC2 GPU, ALB and CloudWatch. Account IDs and credentials are supplied by the operator.','No application database or external inference API is implemented. Exports are files; persistent AWS archiving would require optional future storage integration.'])
d.add_heading('8. Testing and Quality Assurance',1); d.add_paragraph('The repository includes automated tests and CI for configuration, class mapping, bounding-box conversions, dataset validation/splitting, inference and Streamlit AppTest workflows. The source checklist records the project test suite as complete. Manual user acceptance checks should cover invalid uploads, empty/no-detection media, large video processing, download integrity, CPU fallback and CUDA execution.')
d.add_heading('9. Team Responsibilities',1); table(d,['Team member','Documented contribution areas'],[['Ahmed Mohamed Abdul Salam Mansour (Team Leader)','System architecture, Streamlit UI, testing/CI and AWS packaging'],['Gasser Waled Ahmed Ali','Dataset engineering, model selection, improvement cycles, evaluation and benchmarks']]); d.add_paragraph('Supervisor: Samira Khalaf. Group code: ONL5_AIS8_S1. The supplied metadata lists two members; any additional team members or lecturer feedback must be added from confirmed information.')
d.add_heading('10. Risks and Future Work',1); bullets(d,['Collect a larger, locally representative labeled dataset and evaluate domain shift.','Improve small/distant object recall and address car/truck confusion; validate changes on a newly held-out dataset.','Add optional persistence and access controls only if deployment requirements call for stored results.','Run a real AWS deployment and record actual endpoint, cost, uptime and operational metrics before making production claims.','Extend classes only with appropriate labeled data and dedicated training/evaluation.'])
d.add_heading('11. User Quick Start',1); bullets(d,['Create/activate a Python environment and install requirements per the repository README.','Run: streamlit run app/streamlit_app.py.','For image inference: python scripts/run_inference.py --source <image-path> --output-dir outputs/samples.','For evaluation: prepare the dataset, then run scripts/evaluate_model.py with a chosen split and model weights.','For AWS: follow docs/aws_deployment.md and substitute account-specific values; keep credentials outside the repository.'])
d.add_heading('References and Project Artifacts',1); bullets(d,['COCO 2017 validation images and labels; see docs/dataset_and_licensing.md for source and license notes.','Ultralytics YOLO pretrained weights; the application and report document the selected and baseline checkpoints.','Repository evidence: README.md, docs/architecture.md, docs/evaluation_report.md, docs/aws_deployment.md, docs/submission_checklist.md, configs/default.yaml, outputs/evaluations and outputs/benchmarks.'])
d.save(OUT/'Technical_Project_Documentation.docx')

# One-slide landscape infographic, generated at 1920x1080
W,H=1920,1080; im=Image.new('RGB',(W,H),'#F4F7FB'); dr=ImageDraw.Draw(im)
fonts=Path('C:/Windows/Fonts');
def font(size,bold=False):
    f=fonts/('arialbd.ttf' if bold else 'arial.ttf'); return ImageFont.truetype(str(f),size)
dr.rounded_rectangle((55,40,1865,140),radius=24,fill='#29333A')
dr.text((90,55),'DEPI  |  Digital Egypt Pioneers Initiative',font=font(27,True),fill='white')
dr.text((90,96),'AI & Data Science     •     Traffic & Safety Vision',font=font(22),fill='#D6E6D8')
dr.text((80,172),'REAL-TIME TRAFFIC & SAFETY OBJECT DETECTION',font=font(36,True),fill='#29333A')
dr.text((80,220),'From media input to measurable, reviewable detection results',font=font(22),fill='#65716F')
cards=[('01  PROBLEM','Manual review is slow','Small/distant objects are hard to detect reliably'),('02  SOLUTION','YOLO11s + Streamlit','Assistive detection for images, video, batches and snapshots'),('03  DETECTIONS','8 COCO classes','People • bicycles • cars • motorcycles\nBuses • trucks • traffic lights • stop signs'),('04  PIPELINE','Validate → Infer → Review','OpenCV/Pillow • configurable thresholds\nAnnotated media • JSON/CSV exports'),('05  EVIDENCE','Held-out test: 63 images','P 0.8205  |  R 0.6312  |  F1 0.7135\nmAP@50 0.7149  |  mAP@50-95 0.5020'),('06  DELIVERY','Docker → AWS-ready','ECR + ECS (Fargate CPU / EC2 GPU)\nALB + CloudWatch; deployment documented')]
colors=['#26766D','#6E7651','#547A52','#57906F','#D08B36','#59645F']
xs=[80,680,1280]; ys=[300,590]
for i,(head,a,b) in enumerate(cards):
    x=xs[i%3]; y=ys[i//3]; dr.rounded_rectangle((x,y,x+560,y+235),radius=24,fill='white',outline='#D9E1D8',width=3); dr.rounded_rectangle((x,y,x+560,y+58),radius=20,fill=colors[i]); dr.text((x+24,y+12),head,font=font(22,True),fill='white'); dr.text((x+24,y+82),a,font=font(26,True),fill='#29333A')
    for j,line in enumerate(b.split('\n')): dr.text((x+24,y+130+j*37),line,font=font(19),fill='#65716F')
dr.rounded_rectangle((80,875,1840,1015),radius=22,fill='#E9EFE8')
dr.text((105,897),'PROJECT TEAM',font=font(19,True),fill='#26766D'); dr.text((105,930),'Ahmed Mohamed Abdul Salam Mansour  •  Gasser Waled Ahmed Ali  •  Supervisor: Samira Khalaf',font=font(20),fill='#29333A')
dr.text((105,970),'Prototype evaluation on COCO 2017 subset. Not a safety-critical decision system; AWS deployment is documented, not live.',font=font(16),fill='#65716F')
im.save(OUT/'Traffic_Safety_Vision_Infographic.png')
print('Created proposal, technical documentation, infographic')
