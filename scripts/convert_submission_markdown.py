from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'docs'/'submissions'
NAVY='17324D'; BLUE='2864A5'

def shade(cell,color):
    pr=cell._tc.get_or_add_tcPr(); el=OxmlElement('w:shd'); el.set(qn('w:fill'),color); pr.append(el)
def clean(s): return s.strip().replace('`','').replace('**','').replace('*','')
def parse_table(lines,doc):
    rows=[]
    for line in lines:
        cells=[clean(x) for x in line.strip().strip('|').split('|')]
        if all(not x or set(x)<=set('-: ') for x in cells): continue
        rows.append(cells)
    if not rows:return
    n=max(map(len,rows)); t=doc.add_table(rows=0,cols=n); t.style='Light Shading Accent 1'
    for ri,row in enumerate(rows):
        cs=t.add_row().cells
        for i in range(n):
            cs[i].text=row[i] if i<len(row) else ''
            if ri==0:
                shade(cs[i],NAVY)
                for r in cs[i].paragraphs[0].runs:r.font.color.rgb=RGBColor(255,255,255);r.bold=True

for src in sorted(folder.glob('0*.md')):
    doc=Document(); sec=doc.sections[0]; sec.top_margin=Inches(.7); sec.bottom_margin=Inches(.7); sec.left_margin=Inches(.8); sec.right_margin=Inches(.8)
    doc.styles['Normal'].font.name='Aptos';doc.styles['Normal'].font.size=Pt(9.5);doc.styles['Normal'].font.color.rgb=RGBColor.from_string(NAVY)
    for st in ['Heading 1','Heading 2','Heading 3']:
        doc.styles[st].font.name='Aptos Display';doc.styles[st].font.color.rgb=RGBColor.from_string(BLUE)
    lines=src.read_text(encoding='utf-8').splitlines(); i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1;continue
        if line.startswith('|'):
            block=[]
            while i<len(lines) and lines[i].strip().startswith('|'):block.append(lines[i]);i+=1
            parse_table(block,doc);continue
        if line.startswith('```'):
            block=[];i+=1
            while i<len(lines) and not lines[i].strip().startswith('```'):block.append(lines[i]);i+=1
            p=doc.add_paragraph();r=p.add_run('\n'.join(block));r.font.name='Consolas';r.font.size=Pt(8);i+=1;continue
        if line.startswith('#'):
            level=min(len(line)-len(line.lstrip('#')),3); title=clean(line.lstrip('# '))
            if level==1 and len(doc.paragraphs)==0: p=doc.add_paragraph();p.style='Title';p.alignment=1;p.add_run(title).bold=True
            else: doc.add_heading(title,level)
        elif line.startswith('- ') or line.startswith('* '): doc.add_paragraph(clean(line[2:]),style='List Bullet')
        elif line[:1].isdigit() and '. ' in line[:5]: doc.add_paragraph(clean(line.split('. ',1)[1]),style='List Number')
        elif line.startswith('> '): doc.add_paragraph(clean(line[2:]),style='Quote')
        else: doc.add_paragraph(clean(line))
        i+=1
    dest=folder/(src.stem+'.docx');doc.save(dest);print(dest.name)
