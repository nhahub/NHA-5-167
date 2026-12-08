from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs'/'submissions'/'Traffic_Safety_Vision_Final_Presentation.pptx'
prs=Presentation(); prs.slide_width= Inches(13.333); prs.slide_height= Inches(7.5)
NAVY=RGBColor(41,51,58); BLUE=RGBColor(38,118,109); CYAN=RGBColor(87,144,111); GOLD=RGBColor(208,139,54); GREEN=RGBColor(84,122,82); LIGHT=RGBColor(248,247,243); WHITE=RGBColor(255,255,255); MUTED=RGBColor(101,113,111)

def textbox(slide,x,y,w,h,text,size=20,color=NAVY,bold=False,font='Aptos'):
    sh=slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf=sh.text_frame; tf.clear(); tf.word_wrap=True
    p=tf.paragraphs[0]; p.text=text; p.font.name=font; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=color
    return sh
def base(title,subtitle=None):
    s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=LIGHT
    # slim DEPI header
    bar=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,prs.slide_width, Inches(.58)); bar.fill.solid(); bar.fill.fore_color.rgb=NAVY; bar.line.fill.background()
    textbox(s,.45,.08,8,.38,'DEPI  |  AI & Data Science  |  ONL5_AIS8_S1',15,WHITE,True)
    textbox(s,.55,.82,12.2,.55,title,29,NAVY,True)
    if subtitle: textbox(s,.58,1.42,12,.38,subtitle,14,MUTED)
    return s
def bullets(slide,items,x=.8,y=2.05,w=11.8,h=4.8,size=21,color=NAVY):
    sh=slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf=sh.text_frame; tf.clear(); tf.word_wrap=True
    for i,item in enumerate(items):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=item; p.level=0; p.font.name='Aptos'; p.font.size=Pt(size); p.font.color.rgb=color; p.space_after=Pt(14); p.text='•  '+item
    return sh
def metric(slide,x,y,w,h,label,value,accent=BLUE):
    box=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); box.fill.solid(); box.fill.fore_color.rgb=WHITE; box.line.color.rgb=RGBColor(218,227,237)
    textbox(slide,x+.18,y+.16,w-.36,.35,label,13,MUTED,True); textbox(slide,x+.18,y+.58,w-.36,.55,value,25,accent,True)

# 1 cover
s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=NAVY
textbox(s,.8,.65,11.8,.5,'DEPI  |  DIGITAL EGYPT PIONEERS INITIATIVE',19,RGBColor(201,232,242),True)
textbox(s,.8,1.65,11.5,1.6,'Traffic & Safety Vision',42,WHITE,True)
textbox(s,.85,3.28,10.5,1.1,'Real-Time Traffic and Safety Object Detection',26,RGBColor(201,232,242))
textbox(s,.85,5.45,11.4,.85,'AI & Data Science  •  Group ONL5_AIS8_S1\nAhmed Mohamed Abdul Salam Mansour  •  Gasser Waled Ahmed Ali\nSupervisor: Samira Khalaf',16,WHITE)

s=base('The problem and the project goal','A bounded assistive detection tool with measurable results')
bullets(s,['Manual review of traffic imagery takes time and may miss objects.','Build an application that detects selected road users and traffic-safety objects in uploaded media.','Show annotated results, structured exports, measured quality and speed.','The prototype supports human review; it is not a safety-critical decision system.'])

s=base('What the system detects','Eight mapped categories from COCO-pretrained weights')
for i,(lab,val) in enumerate([('People','person'),('Two-wheel','bicycle • motorcycle'),('Vehicles','car • bus • truck'),('Road controls','traffic light • stop sign')]): metric(s,.8+i*3.12,2.4,2.85,1.45,lab,val, [BLUE,CYAN,GREEN,GOLD][i])
bullets(s,['Other classes such as ambulances, cones, crosswalks, potholes and speed-limit signs are not included.'],x=.9,y=4.65,w=11.8,h=1.4,size=18)

s=base('User workflow','From upload to review and export')
for i,(num,title,desc) in enumerate([('01','Select media','Image, uploaded video, batch or one camera snapshot'),('02','Run inference','YOLO detector with configured size and thresholds'),('03','Review','Bounding boxes, labels, confidence and summary'),('04','Export','Annotated media plus JSON/CSV results')]):
    x=.55+i*3.2; metric(s,x,2.45,2.85,2.0,num,title,[BLUE,CYAN,GREEN,GOLD][i]); textbox(s,x+.18,4.65,2.55,1.0,desc,16,MUTED)

s=base('System architecture','Shared core for Streamlit, command line and evaluation')
bullets(s,['Inputs are validated and decoded with OpenCV/Pillow.','YAML configuration selects YOLO weights, class mapping, confidence and IoU thresholds.','The detector returns boxes and scores; renderer and serializer create annotated media and JSON/CSV.','Dataset pipeline prepares leakage-aware splits; evaluator reports accuracy and speed.'],size=19)

s=base('Data and evaluation protocol','COCO 2017 validation subset; split and test discipline')
metric(s,.8,2.3,2.7,1.35,'Images','450',BLUE); metric(s,3.75,2.3,2.7,1.35,'Labeled boxes','3,243',CYAN); metric(s,6.7,2.3,2.7,1.35,'Held-out test','63 images',GREEN); metric(s,9.65,2.3,2.7,1.35,'Test boxes','507',GOLD)
bullets(s,['Seed 42; 70% train / 15% validation / 15% test, with leakage checks.','Model and threshold selection used validation data; held-out test evaluated once.','Rare categories have limited test counts; point estimates are uncertain.'],x=.9,y=4.25,w=11.5,h=2.1,size=18)

s=base('Measured held-out results','Selected yolo11s compared with yolov8n baseline')
labels=['Precision','Recall','F1','mAP@50','mAP@50-95']; vals=['0.8205','0.6312','0.7135','0.7149','0.5020']
for i,(lab,val) in enumerate(zip(labels,vals)): metric(s,.5+i*2.58,2.35,2.35,1.3,lab,val,BLUE)
bullets(s,['Baseline yolov8n: P 0.7905 • R 0.5582 • F1 0.6543 • mAP@50 0.6167 • mAP@50-95 0.4125.','Selected model improved test F1 by 0.0592 and mAP@50 by 0.0982.','Error analysis: 70 false positives, 187 false negatives; small/distant objects were the leading miss category.'],x=.8,y=4.2,w=11.8,h=2.1,size=17)

s=base('Performance and limitations','Speed depends on hardware and workload')
metric(s,.9,2.3,4.8,1.5,'RTX 3050 GPU - yolo11s','~39-50 FPS',BLUE); metric(s,7.65,2.3,4.8,1.5,'16-core CPU - yolo11s','8.99 FPS',CYAN)
bullets(s,['Small or distant objects remain a major source of false negatives.','COCO-pretrained categories do not cover all locally relevant road objects.','Evaluation subset is small relative to real-world variation and is not local field validation.','Do not use outputs as sole basis for enforcement or safety decisions.'],x=.9,y=4.25,w=11.8,h=2.4,size=17)

s=base('Implementation and quality','A modular application with reproducible evidence')
bullets(s,['Python + Ultralytics YOLO; Streamlit interface; OpenCV/Pillow media pipeline.','Automated tests cover configuration, classes, geometry/serialization, dataset validation, inference and app workflows.','GitHub Actions CI is configured for Python 3.11 and 3.12.','Docker packaging and AWS ECR/ECS guide are provided; live cloud deployment was not performed.'],size=19)

s=base('Team, delivery and next steps','Project status and practical future work')
bullets(s,['Ahmed Mohamed Abdul Salam Mansour: team leader, architecture, UI, testing/CI, AWS packaging.','Gasser Waled Ahmed Ali: dataset engineering, model selection, improvement cycles, evaluation/benchmarks.','Supervisor: Samira Khalaf.','Next: collect local labeled road imagery, improve small-object recall, broaden rare-class evaluation, and validate any deployment in the target environment.'],size=18)
textbox(s,.8,6.65,11.7,.35,'Source: project repository documentation, evaluation artifacts and benchmark JSONs.',12,MUTED)

prs.save(OUT)
print(OUT)
