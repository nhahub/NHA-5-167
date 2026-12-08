from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'docs'/'submissions'
CHARCOAL='29333A'; TEAL='26766D'; OLIVE='547A52'; AMBER='D08B36'; PALE='EEF4EF'; CREAM='F8F2E8'; WHITE='FFFFFF'; INK='344149'; MUTED='65716F'

def set_cell_shading(cell,fill):
    tcPr=cell._tc.get_or_add_tcPr(); old=tcPr.find(qn('w:shd'))
    if old is not None: tcPr.remove(old)
    shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)
def set_cell_margins(cell,top=100,start=120,bottom=100,end=120):
    tc=cell._tc; tcPr=tc.get_or_add_tcPr(); mar=tcPr.first_child_found_in('w:tcMar')
    if mar is None: mar=OxmlElement('w:tcMar');tcPr.append(mar)
    for side,val in [('top',top),('start',start),('bottom',bottom),('end',end)]:
        node=mar.find(qn('w:'+side))
        if node is None: node=OxmlElement('w:'+side);mar.append(node)
        node.set(qn('w:w'),str(val));node.set(qn('w:type'),'dxa')
def set_repeat_table_header(row):
    trPr=row._tr.get_or_add_trPr(); el=OxmlElement('w:tblHeader'); el.set(qn('w:val'),'true'); trPr.append(el)
def prevent_row_split(row):
    trPr=row._tr.get_or_add_trPr(); el=OxmlElement('w:cantSplit'); trPr.append(el)
def add_page_field(p):
    run=p.add_run(); begin=OxmlElement('w:fldChar');begin.set(qn('w:fldCharType'),'begin')
    instr=OxmlElement('w:instrText');instr.set(qn('xml:space'),'preserve');instr.text=' PAGE '
    sep=OxmlElement('w:fldChar');sep.set(qn('w:fldCharType'),'separate');txt=OxmlElement('w:t');txt.text='1'
    end=OxmlElement('w:fldChar');end.set(qn('w:fldCharType'),'end')
    run._r.extend([begin,instr,sep,txt,end])
def set_borders(table,color='D7E1D8'):
    pr=table._tbl.tblPr; borders=pr.first_child_found_in('w:tblBorders')
    if borders is None:borders=OxmlElement('w:tblBorders');pr.append(borders)
    for edge in ('top','left','bottom','right','insideH','insideV'):
        tag='w:'+edge; el=borders.find(qn(tag))
        if el is None:el=OxmlElement(tag);borders.append(el)
        el.set(qn('w:val'),'single');el.set(qn('w:sz'),'5');el.set(qn('w:space'),'0');el.set(qn('w:color'),color)
def add_gap_after_table(tbl):
    gap=OxmlElement('w:p');pPr=OxmlElement('w:pPr');spacing=OxmlElement('w:spacing');spacing.set(qn('w:before'),'0');spacing.set(qn('w:after'),'170');pPr.append(spacing);gap.append(pPr)
    tbl._tbl.addnext(gap)

for path in sorted(FOLDER.glob('*.docx')):
    doc=Document(path)
    sec=doc.sections[0];sec.top_margin=Inches(.72);sec.bottom_margin=Inches(.68);sec.left_margin=Inches(.78);sec.right_margin=Inches(.78)
    sec.header_distance=Inches(.3);sec.footer_distance=Inches(.3)
    normal=doc.styles['Normal'];normal.font.name='Aptos';normal.font.size=Pt(10);normal.font.color.rgb=RGBColor.from_string(INK)
    normal.paragraph_format.space_after=Pt(6);normal.paragraph_format.line_spacing=1.08
    for style,size,color in [('Title',25,CHARCOAL),('Subtitle',11,TEAL),('Heading 1',16,TEAL),('Heading 2',12,OLIVE),('Heading 3',10.5,AMBER)]:
        st=doc.styles[style];st.font.name='Aptos Display' if style!='Subtitle' else 'Aptos';st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string(color);st.font.bold=style!='Subtitle'
        st.paragraph_format.space_before=Pt(12 if style.startswith('Heading') else 0);st.paragraph_format.space_after=Pt(6);st.paragraph_format.keep_with_next=True
    for p in doc.paragraphs:
        if p.style and p.style.name=='Title':
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(4)
            for r in p.runs:r.font.color.rgb=RGBColor.from_string(CHARCOAL);r.font.name='Aptos Display';r.font.size=Pt(25);r.bold=True
        elif p.style and p.style.name=='Subtitle':
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:r.font.color.rgb=RGBColor.from_string(TEAL);r.font.size=Pt(11)
        elif p.style and p.style.name.startswith('Heading'):
            p.paragraph_format.keep_with_next=True
        elif p.style and p.style.name.startswith('List'):
            p.paragraph_format.left_indent=Inches(.22);p.paragraph_format.first_line_indent=Inches(-.12);p.paragraph_format.space_after=Pt(4)
    for table in doc.tables:
        table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=True;set_borders(table)
        for ri,row in enumerate(table.rows):
            prevent_row_split(row)
            if ri==0:set_repeat_table_header(row)
            for cell in row.cells:
                cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;set_cell_margins(cell)
                set_cell_shading(cell,CHARCOAL if ri==0 else (PALE if ri%2 else CREAM))
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(1);p.paragraph_format.line_spacing=1.0
                    for r in p.runs:
                        r.font.name='Aptos';r.font.size=Pt(8.5 if len(table.columns)>=5 else 9)
                        if ri==0:r.font.bold=True;r.font.color.rgb=RGBColor(255,255,255)
                        else:r.font.color.rgb=RGBColor.from_string(INK)
    # Add air after every table in document order (reverse so insertions remain stable).
    for child in reversed(list(doc._element.body)):
        if child.tag==qn('w:tbl'):
            # Avoid duplicate spacer paragraphs on repeated formatting.
            nxt=child.getnext()
            if nxt is None or nxt.tag!=qn('w:p'): add_gap_after_table(type('T',(),{'_tbl':child})())
    header=sec.header.paragraphs[0];header.alignment=WD_ALIGN_PARAGRAPH.RIGHT;header.text='DEPI  |  TRAFFIC & SAFETY VISION'
    for r in header.runs:r.font.name='Aptos';r.font.size=Pt(8);r.font.bold=True;r.font.color.rgb=RGBColor.from_string(OLIVE)
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER;footer.add_run('AI & Data Science   •   Page ')
    for r in footer.runs:r.font.name='Aptos';r.font.size=Pt(8);r.font.color.rgb=RGBColor.from_string(MUTED)
    add_page_field(footer)
    doc.save(path)
    print(path.name)
