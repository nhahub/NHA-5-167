from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'docs'/'submissions'; OUT.mkdir(exist_ok=True)
NAVY=RGBColor(17,31,48); WHITE=RGBColor(255,255,255); INK=RGBColor(30,45,58); MUTED=RGBColor(86,101,112)
COL=[RGBColor(255,153,0),RGBColor(0,194,168),RGBColor(131,90,255),RGBColor(255,84,112),RGBColor(38,157,255),RGBColor(255,196,61),RGBColor(69,198,116)]
prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
def text(s,x,y,w,h,t,size=20,color=INK,bold=False):
 sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.word_wrap=True;tf.text=t
 for p in tf.paragraphs:
  for r in p.runs:r.font.name='Aptos';r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=color
 return sh
def rect(s,x,y,w,h,c,shape=MSO_SHAPE.ROUNDED_RECTANGLE):
 z=s.shapes.add_shape(shape,Inches(x),Inches(y),Inches(w),Inches(h));z.fill.solid();z.fill.fore_color.rgb=c;z.line.fill.background();return z
def slide(title,sub=None,dark=False):
 s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=NAVY if dark else RGBColor(248,249,251)
 text(s,.55,.27,11,.3,'DEPI  /  AI & DATA SCIENCE',11,RGBColor(255,153,0),True);text(s,.55,.78,12.2,.6,title,28,WHITE if dark else INK,True)
 if sub:text(s,.58,1.43,12,.45,sub,14,RGBColor(198,213,226) if dark else MUTED)
 return s
def card(s,x,y,w,h,tag,body,color):
 rect(s,x,y,w,h,WHITE);rect(s,x,y,.12,h,color,MSO_SHAPE.RECTANGLE);text(s,x+.25,y+.18,w-.45,.32,tag,14,color,True);text(s,x+.25,y+.64,w-.45,h-.75,body,18,INK)
def car(s,x,y,scale=1,color=None):
 c=color or COL[0];rect(s,x,y+.22,1.15*scale,.34*scale,c);rect(s,x+.19*scale,y,.68*scale,.35*scale,c);rect(s,x+.24*scale,y+.02*scale,.25*scale,.2*scale,RGBColor(206,239,247),MSO_SHAPE.RECTANGLE);rect(s,x+.56*scale,y+.02*scale,.25*scale,.2*scale,RGBColor(206,239,247),MSO_SHAPE.RECTANGLE)
 for dx in [.2,.78]:rect(s,x+dx*scale,y+.46*scale,.22*scale,.22*scale,INK,MSO_SHAPE.OVAL)
# cover
s=slide('Traffic & Safety Vision','Computer vision for road users and safety objects',True);text(s,.8,2.1,8,1.4,'REAL-TIME OBJECT\nDETECTION',38,WHITE,True);text(s,.85,4.25,7.6,.9,'From uploaded media to annotated, exportable results',20,RGBColor(198,213,226));rect(s,9.3,2.2,3.2,3.5,RGBColor(26,52,70));car(s,9.95,3.1,1.2,COL[0]);car(s,10.7,4.3,.9,COL[1]);text(s,9.65,5.2,2.8,.4,'AWS-ready packaging',13,COL[0],True)
s=slide('The review problem','Manual traffic-image review takes time and can miss objects');card(s,.8,2.3,3.7,2.5,'INPUT','Images, video files, batches, one camera snapshot',COL[0]);card(s,4.8,2.3,3.7,2.5,'CHALLENGE','Small, distant and occluded objects are harder to detect',COL[3]);card(s,8.8,2.3,3.7,2.5,'GOAL','Assist review with consistent boxes, scores and exports',COL[1])
s=slide('A focused detection system','Eight supported COCO classes');
for i,(a,b) in enumerate([('People','person'),('Two-wheel','bicycle, motorcycle'),('Cars','car'),('Heavy vehicles','bus, truck'),('Signals','traffic light, stop sign')]):card(s,.55+i*2.56,2.35,2.28,2.4,a,b,COL[i])
text(s,.8,5.45,11.6,.6,'Pretrained COCO weights do not cover ambulances, cones, crosswalks, potholes or speed-limit signs.',16,MUTED)
s=slide('Media-to-results flow','One inference core serves the UI and command-line tools');
for i,(a,b) in enumerate([('01  Validate','OpenCV / Pillow'),('02  Detect','YOLO11s, configurable thresholds'),('03  Review','Boxes, labels, confidence'),('04  Export','Annotated media, JSON, CSV')]):card(s,.65+i*3.15,2.5,2.8,2.1,a,b,COL[i])
s=slide('System architecture','Modular pipeline');
for i,(a,b) in enumerate([('Streamlit','Operations console'),('Input','Validation & decoding'),('YOLODetector','Inference core'),('Serializer','JSON / CSV'),('Evaluator','Metrics & speed')]):card(s,.35+i*2.6,2.3,2.35,2.45,a,b,COL[i])
s=slide('Dataset and evaluation','COCO 2017 validation subset with held-out testing');
for i,(a,b) in enumerate([('450','images'),('3,243','labeled boxes'),('323 / 64 / 63','train / val / test'),('42','split seed')]):card(s,.75+i*3.15,2.4,2.8,1.8,a,b,COL[i])
text(s,.85,4.8,11.5,.8,'Model and threshold selection used validation data. The 63-image test split was evaluated once after selection.',17,MUTED)
s=slide('Measured test results','Selected YOLO11s versus YOLOv8n baseline');
metrics=[('Precision','0.8205'),('Recall','0.6312'),('F1','0.7135'),('mAP@50','0.7149'),('mAP@50-95','0.5020')]
for i,(a,b) in enumerate(metrics):card(s,.4+i*2.58,2.3,2.35,1.55,a,b,COL[i])
text(s,.8,4.35,11.6,1,'Baseline F1 0.6543  /  mAP@50 0.6167. Selected model improved F1 by 0.0592 and mAP@50 by 0.0982.',19,INK,True)
s=slide('Speed depends on hardware','Measured yolo11s throughput');card(s,1.2,2.5,4.7,2.1,'RTX 3050 GPU','39-50 FPS',COL[0]);card(s,7.2,2.5,4.7,2.1,'16-core CPU','8.99 FPS',COL[2]);text(s,1.25,5.2,10.8,.7,'Small and distant objects drove the largest share of false negatives in the held-out run.',17,MUTED)
s=slide('AWS deployment target','Container architecture is documented; live AWS service is not claimed');
for i,(a,b) in enumerate([('Amazon ECR','Container image'),('Amazon ECS','Fargate CPU or EC2 GPU'),('Load Balancer','HTTPS ingress'),('CloudWatch','Logs and monitoring')]):card(s,.55+i*3.15,2.4,2.8,2.0,a,b,COL[i])
text(s,.85,5.15,11.5,.7,'Uploaded files are temporary by default. No account IDs, credentials, endpoint or live uptime are provided.',16,MUTED)
s=slide('What the evidence supports','Prototype evaluation, not production validation');
for i,(a,b) in enumerate([('Works today','Image, uploaded video, batch, single snapshot'),('Known limits','Eight COCO classes; small/distant-object misses'),('Prepared','Docker + ECR/ECS deployment guide'),('Next evidence','Local road dataset, live deployment, UAT and uptime')]):card(s,.65+i*3.15,2.35,2.8,2.5,a,b,COL[i])
s=slide('Team and project record','');text(s,.8,2,11,.5,'Ahmed Mohamed Abdul Salam Mansour  /  Team Leader',20,INK,True);text(s,.8,2.7,11,.5,'Gasser Waled Ahmed Ali  /  Dataset & Model Evaluation',20,INK,True);text(s,.8,3.4,11,.5,'Supervisor: Samira Khalaf  /  Group: ONL5_AIS8_S1',18,MUTED);text(s,.8,5.25,11,1,'Project documents identify two members. DEPI instructions ordinarily specify 4-6 unless an exception is approved; confirm this before final submission.',15,COL[3],True)
prs.save(OUT/'Traffic_Safety_Vision_Final_Presentation.pptx')
# infographic same narrative, 16:9 one slide
W,H=1920,1080;im=Image.new('RGB',(W,H),'#101F30');d=ImageDraw.Draw(im); ff='C:/Windows/Fonts/arial.ttf';fb='C:/Windows/Fonts/arialbd.ttf'
def f(n,b=False):return ImageFont.truetype(fb if b else ff,n)
d.rounded_rectangle((45,40,1875,155),28,fill='#19364B');d.text((85,58),'DEPI  /  AI & DATA SCIENCE',fill='#FF9900',font=f(25,True));d.text((85,95),'TRAFFIC & SAFETY VISION',fill='white',font=f(42,True));d.text((85,175),'Real-time object detection for road media',fill='#C5D5E2',font=f(24))
items=[('PROBLEM','Manual review is slow','Small / distant objects are difficult', '#FF5470'),('SOLUTION','YOLO11s + Streamlit','Review images, video, batches, snapshots','#00C2A8'),('8 CLASSES','People • bicycles • cars','Motorcycles • buses • trucks\nTraffic lights • stop signs','#835AFF'),('PIPELINE','Validate  →  Detect  →  Export','Boxes, confidence, annotated media\nJSON and CSV','#269DFF'),('TEST EVIDENCE','63 held-out images','P 0.8205   R 0.6312   F1 0.7135\nmAP@50 0.7149   mAP@50-95 0.5020','#FFC43D'),('AWS TARGET','ECR  →  ECS','Fargate CPU / EC2 GPU\nLoad Balancer + CloudWatch','#45C674')]
for i,(a,b,c,col) in enumerate(items):
 x=70+(i%3)*610;y=270+(i//3)*300;d.rounded_rectangle((x,y,x+570,y+250),24,fill='#F8F9FB');d.rounded_rectangle((x,y,x+570,y+58),24,fill=col);d.text((x+22,y+12),a,font=f(23,True),fill='#102030');d.text((x+24,y+82),b,font=f(26,True),fill='#172D3D');d.multiline_text((x+24,y+130),c,font=f(20),fill='#536575',spacing=8)
d.rounded_rectangle((70,900,1850,1030),20,fill='#19364B');d.text((95,918),'PROJECT TEAM',font=f(19,True),fill='#00C2A8');d.text((95,952),'Ahmed Mansour  •  Gasser Waled Ali  •  Supervisor: Samira Khalaf',font=f(23),fill='white');d.text((95,990),'AWS deployment is documented, not live. Prototype results are from a COCO 2017 subset.',font=f(17),fill='#C5D5E2')
im.save(OUT/'Traffic_Safety_Vision_Infographic.png')
print('created refreshed infographic and 10-slide presentation')
