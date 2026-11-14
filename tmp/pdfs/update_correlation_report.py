"""Insert correlation interpretation into the existing report, preserving its code."""
from pathlib import Path
from xml.sax.saxutils import escape
import hashlib
import fitz
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak

ROOT = Path('/Users/aayan/Desktop/OpenDecoy')
TMP = ROOT / 'tmp/pdfs'
TARGET = ROOT / 'output/pdf/OpenDecoy_Isolation_Forest_Report.pdf'
NAVY = colors.HexColor('#153047')
TEAL = colors.HexColor('#087f8c')
GRAY = colors.HexColor('#4b5e6b')
PALE = colors.HexColor('#eff5f8')
styles = {
    'title': ParagraphStyle('title', fontName='Helvetica-Bold', fontSize=18, leading=23, textColor=NAVY, spaceAfter=14),
    'sub': ParagraphStyle('sub', fontName='Helvetica-Bold', fontSize=11.5, leading=15, textColor=NAVY, spaceBefore=10, spaceAfter=6),
    'body': ParagraphStyle('body', fontName='Helvetica', fontSize=10, leading=14.5, textColor=NAVY, spaceAfter=9),
    'small': ParagraphStyle('small', fontName='Helvetica', fontSize=8.3, leading=11.5, textColor=GRAY, spaceAfter=7),
    'formula': ParagraphStyle('formula', fontName='Courier-Bold', fontSize=10, leading=15, textColor=TEAL),
}
story=[]
def p(text,style='body'):
    story.append(Paragraph(text,styles[style]))
def table(rows,widths):
    t=Table([[Paragraph(escape(v),styles['small']) for v in row] for row in rows],colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),PALE),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LINEBELOW',(0,0),(-1,0),0.8,TEAL),('LINEBELOW',(0,1),(-1,-1),0.3,colors.HexColor('#dce5eb')),
        ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),
        ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
    ]))
    story.extend([t,Spacer(1,10)])
def formula(text):
    t=Table([[Paragraph(text,styles['formula'])]],colWidths=[499])
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),
        ('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),
        ('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),10)]))
    story.extend([Spacer(1,4),t,Spacer(1,12)])

p('5A. What the correlations mean','title')
p('The heatmap on the preceding page relates each feature to your sign-flipped anomaly_score. Higher anomaly_score means more unusual. These correlations describe the saved dataset as a whole; they are not per-pitch contributions.')
p('How Spearman correlation is calculated','sub')
formula('rho = correlation(rank(feature), rank(anomaly_score))')
p('Values are ranked first, using average ranks for ties. Positive rho means higher feature values tend to accompany higher scores; negative rho means they tend to accompany lower scores. Near zero means little monotonic association. For a 0/1 indicator, positive rho means the rows with 1 tend to score higher than the rows with 0. [2]','small')
p('Examples from the saved heatmap','sub')
table([
 ['Feature / indicator','Approx. rho','Observed association with your score'],
 ['li_high; li','+0.41; +0.40','High leverage / larger leverage index tends to accompany higher scores.'],
 ['pitcher_L; pitcher_R','+0.40; -0.40','Left-handed-pitcher rows tend to score higher; right-handed rows lower.'],
 ['base_state_2B; base_2B','+0.29 each','The encoded 2B base state tends to accompany higher scores.'],
 ['base_state_1B_2B; base_1B_2B','+0.29 each','The encoded 1B-and-2B state tends to accompany higher scores.'],
 ['os; pt_CH','+0.27; +0.23','Offspeed-family and changeup indicators tend to accompany higher scores.'],
 ['outs','+0.22','Larger outs values tend to accompany higher scores.'],
 ['base_state_empty; base_empty','-0.69 each','Empty-base rows tend to score lower.'],
 ['li_low','-0.36','Low-leverage rows tend to score lower.'],
 ['fb; pt_FF','-0.33; -0.32','Fastball-family and four-seam indicators tend to accompany lower scores.'],
], [161,78,260])
p('Values above are rounded readings from the saved heatmap, not newly fitted results. The plot shows only the 20 largest absolute correlations, so absence from it does not establish irrelevance. The notebook selects this list by absolute correlation, then displays signed values.','small')
p('Do not count duplicate encodings as separate evidence','sub')
p('base_state_empty and base_empty encode the same concept. Left/right pitcher flags are complementary. Similar correlations for these columns are not independent findings. Correlation is not a weight: +0.40 does not mean a feature adds 0.40 to a pitch score.','small')

story.append(PageBreak())
p('5B. What raises or lowers the score','title')
p('The actual mechanism: ease of isolation','sub')
p('Isolation Forest repeatedly splits the feature space. A pitch that separates from most observations in fewer splits has a shorter average path through the trees and receives a higher anomaly_score in this notebook. A pitch that takes more splits to separate tends to receive a lower score. [1]')
table([
 ['Higher anomaly_score','Lower anomaly_score'],
 ['Shorter average isolation paths.','Longer average isolation paths.'],
 ['Distinctive combinations of glove velocity and game context may be easier to isolate.','Combinations resembling many training pitches may be harder to isolate.'],
 ['Tracking spikes or misaligned measurements can also make a pitch look distinctive.','Repeated or clustered behavior can look common even if it is a behavior of interest.'],
], [249.5,249.5])
p('Your score calculation','sub')
formula('anomaly_score = -decision_function(X)<br/>anomaly_score = offset_ - score_samples(X)<br/>with auto: anomaly_score = -0.5 - score_samples(X)')
p('For example, score_samples=-0.65 becomes anomaly_score=+0.15; score_samples=-0.40 becomes -0.10. These are illustrative values. Larger is more unusual, not a higher probability of a decoy. [1]','small')
p('What the correlations suggest, and what they do not','sub')
p('In the saved dataset, leverage, handedness, pitch-family indicators, and base occupancy are associated with score. This suggests that game context may influence which pitches reach the review list. It does not show that raising leverage must increase the score for every pitch, or that the model has identified deceptive glove movement.')
p('Glove velocity can matter at both extremes: very low and very high movement could both be unusual. A U-shaped relationship can have weak Spearman correlation. Interactions also matter: the same velocity can be common in one context and unusual in another.')
p('Explaining an individual high-scoring pitch','sub')
p('The current heatmap does not assign a share of one pitch\'s score to each feature. For a candidate pitch, compare it with similar pitches and inspect the raw track or video. To test dependence on a feature group, remove all encodings of that group, refit, and compare rankings across the same seeds. This measures model sensitivity, not causation.','small')
p('Sources and revision scope','sub')
p('[1] Scikit-learn IsolationForest API: <link href="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html" color="#087f8c">score definition and path-length mechanism</link>.<br/>[2] SciPy spearmanr: <link href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html" color="#087f8c">rank correlation and interpretation</link>.','small')
p('Added November 6, 2026. These two pages interpret the saved correlation plot; they do not rerun the model or update the original October 30 code snapshot and embedded notebook.','small')

def header(canvas,doc):
    w,h=A4
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#dce5eb'))
    canvas.line(48,h-38,w-48,h-38)
    canvas.setFont('Helvetica',8)
    canvas.setFillColor(GRAY)
    canvas.drawString(48,h-27,'OPENDECOY  /  ISOLATION FOREST')
    canvas.restoreState()

addendum=TMP/'correlation_addendum.pdf'
SimpleDocTemplate(str(addendum),pagesize=A4,leftMargin=48,rightMargin=48,
                  topMargin=56,bottomMargin=48).build(story,onFirstPage=header,onLaterPages=header)
extra=fitz.open(addendum)
assert len(extra)==2,f'Expected two added pages, got {len(extra)}'
original=fitz.open(TARGET)
assert len(original)==23,'Unexpected report version; inspect before editing.'
assert '5. Feature associations' in original[5].get_text()
original_attachment=original.embfile_get(0)
original.insert_pdf(extra,start_at=6)
assert len(original)==25
for i,page in enumerate(original):
    w,h=page.rect.width,page.rect.height
    page.add_redact_annot(fitz.Rect(40,h-44,w-40,h-15),fill=(1,1,1))
    page.apply_redactions()
    page.insert_text((48,h-28),'Notebook report | Revised November 6, 2026',fontsize=8,
                     fontname='helv',color=(0.294,0.369,0.420))
    label=f'{i+1} / {len(original)}'
    width=fitz.get_text_length(label,fontname='helv',fontsize=8)
    page.insert_text((w-48-width,h-28),label,fontsize=8,fontname='helv',color=(0.294,0.369,0.420))
original[0].insert_text((48,716),'Updated November 6, 2026: correlation interpretation and score drivers on pages 7-8.',
                        fontsize=9,fontname='helv',color=(0.031,0.498,0.549))
revised=original.tobytes(garbage=4,deflate=True)
original.close()
check=fitz.open(stream=revised,filetype='pdf')
assert check.embfile_get(0)==original_attachment
assert '5A. What the correlations mean' in check[6].get_text()
assert '5B. What raises or lowers the score' in check[7].get_text()
for page in check:
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            for span in line['spans']:
                x0,y0,x1,y1=span['bbox']
                assert x0>=40 and x1<=page.rect.width-40,(page.number,span['text'],span['bbox'])
for i in [0,5,6,7,8,24]:
    check[i].get_pixmap(matrix=fitz.Matrix(1.3,1.3)).save(TMP/f'revised-page-{i+1:02d}.png')
temp=TMP/'revised_report.pdf'
temp.write_bytes(revised)
temp.replace(TARGET)
print(f'Updated {TARGET}; {len(check)} pages; original attachment preserved.')
