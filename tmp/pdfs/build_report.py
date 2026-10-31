"""Build a code report from the saved notebook without executing or editing it."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import textwrap
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    Image, Preformatted, KeepTogether,
)
from PIL import Image as PILImage
import fitz

ROOT = Path('/Users/aayan/Desktop/OpenDecoy')
TMP = ROOT / 'tmp/pdfs'
OUT = ROOT / 'output/pdf'
TMP.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'isolated_forest.ipynb'
source_bytes = SOURCE.read_bytes()
notebook = json.loads(source_bytes)
code_cells = [(i, ''.join(c['source']).rstrip()) for i, c in enumerate(notebook['cells'])
              if c['cell_type'] == 'code' and ''.join(c['source']).strip()]
for _, code in code_cells:
    compile(code, str(SOURCE), 'exec')

NAVY = colors.HexColor('#153047')
TEAL = colors.HexColor('#087f8c')
GRAY = colors.HexColor('#4b5e6b')
PALE = colors.HexColor('#eff5f8')
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='ReportTitle', fontName='Helvetica-Bold', fontSize=28, leading=33, textColor=NAVY, spaceAfter=15))
styles.add(ParagraphStyle(name='Kicker', fontName='Helvetica-Bold', fontSize=10, leading=14, textColor=TEAL, spaceAfter=10))
styles.add(ParagraphStyle(name='Section', fontName='Helvetica-Bold', fontSize=17, leading=21, textColor=NAVY, spaceAfter=12))
styles.add(ParagraphStyle(name='Subsection', fontName='Helvetica-Bold', fontSize=11.5, leading=15, textColor=NAVY, spaceBefore=10, spaceAfter=6))
styles.add(ParagraphStyle(name='Text', fontName='Helvetica', fontSize=10, leading=15, textColor=NAVY, spaceAfter=9))
styles.add(ParagraphStyle(name='SmallText', fontName='Helvetica', fontSize=8.5, leading=12, textColor=GRAY, spaceAfter=7))
styles.add(ParagraphStyle(name='CodeText', fontName='Courier', fontSize=7.5, leading=10.7, textColor=NAVY,
                          backColor=PALE, borderPadding=8, spaceAfter=8))
styles.add(ParagraphStyle(name='Formula', fontName='Courier-Bold', fontSize=11, leading=17,
                          textColor=TEAL, backColor=PALE, borderPadding=12, spaceBefore=7, spaceAfter=18))

story = []
def p(text, style='Text'):
    if style == 'Formula':
        formula_style = ParagraphStyle('FormulaInset', parent=styles[style],
                                       backColor=None, borderPadding=0,
                                       spaceBefore=0, spaceAfter=0)
        block = Table([[Paragraph(text, formula_style)]], colWidths=[499])
        block.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,-1),PALE),
            ('LEFTPADDING',(0,0),(-1,-1),12),
            ('RIGHTPADDING',(0,0),(-1,-1),12),
            ('TOPPADDING',(0,0),(-1,-1),10),
            ('BOTTOMPADDING',(0,0),(-1,-1),10),
        ]))
        story.extend([Spacer(1,6),block,Spacer(1,12)])
        return
    story.append(Paragraph(text, styles[style]))
def heading(text):
    p(text, 'Section')
def sub(text):
    p(text, 'Subsection')
def newpage():
    story.append(PageBreak())
def table(rows, widths):
    data = [[Paragraph(escape(str(v)), styles['SmallText']) for v in row] for row in rows]
    t = Table(data, colWidths=widths, hAlign='LEFT', repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),PALE), ('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LINEBELOW',(0,0),(-1,0),0.8,TEAL), ('LINEBELOW',(0,1),(-1,-1),0.3,colors.HexColor('#dce5eb')),
        ('LEFTPADDING',(0,0),(-1,-1),8), ('RIGHTPADDING',(0,0),(-1,-1),8),
        ('TOPPADDING',(0,0),(-1,-1),7), ('BOTTOMPADDING',(0,0),(-1,-1),6),
    ]))
    story.append(t)
    story.append(Spacer(1,12))

images = {}
for i, cell in enumerate(notebook['cells']):
    for j, output in enumerate(cell.get('outputs', [])):
        data = output.get('data', {}).get('image/png')
        if data:
            if isinstance(data, list): data = ''.join(data)
            path = TMP / f'notebook_cell_{i+1}_figure_{j}.png'
            path.write_bytes(base64.b64decode(data))
            images[i] = path

def figure(cell, caption, maxheight=390):
    if cell not in images:
        p('No saved figure was present for this cell.', 'SmallText')
        return
    path = images[cell]
    w,h = PILImage.open(path).size
    factor = min(499 / w, maxheight / h)
    story.append(Image(str(path), width=w*factor, height=h*factor, hAlign='CENTER'))
    story.append(Spacer(1,7))
    p(caption, 'SmallText')

names = {
    0: ('Imports', 'Loads the libraries. train_test_split and GridSearchCV are imported but not used in the saved workflow.'),
    1: ('Read and encode the data', 'Reads the pitch CSV, one-hot encodes base_state, and label-encodes three categorical fields. The reused encoder retains only the last fitted mapping: pitch_type.'),
    2: ('Filter missing game context', 'Removes rows with missing inning, half-inning, or outs. The displayed saved output contains 6,121 rows at this intermediate stage.'),
    3: ('Select features, fit, and score', 'Drops rows missing any selected feature, constructs X, fits the 1,000-tree main model, and appends anomaly predictions and sign-flipped scores.'),
    4: ('Repeat the model across random seeds', 'Keeps the 1,000-tree configuration fixed, changes five random seeds, and compares complete rankings plus exact top-1% and top-5% review lists.'),
    5: ('Plot the anomaly-score distribution', 'Displays a histogram of the main model scores. This is a score distribution, not a distribution of calibrated probabilities.'),
    6: ('Plot the highest-scoring pitches', 'Filters by the 90th percentile of score and plots leverage against glove velocity. The code retains the top 10%, despite its comment saying top 25%.'),
    7: ('Correlate features with anomaly score', 'Calculates Spearman correlations, excludes arbitrary category-code ordering, removes undefined correlations, and plots the 20 strongest absolute associations.'),
    9: ('Compare hyperparameter settings', 'Changes one parameter at a time from an independent 200-tree baseline. Seven settings share X and seed 42. This baseline differs from the 1,000-tree main model.'),
    10: ('Display the hyperparameter table', 'Converts the experiment summaries into a Polars table. No automatic best model is selected.'),
    12: ('Visualize hyperparameter effects', 'Overlays score distributions with common bins and shows top-1% overlap against the 200-tree hyperparameter baseline.'),
}

p('OPENDECOY / NOTEBOOK REPORT', 'Kicker')
p('Isolation Forest\ncode and results'.replace('\n','<br/>'), 'ReportTitle')
p('How pitches are represented, scored, compared, and visualized.', 'Text')
story.append(Spacer(1,18))
table([
    ['Report snapshot', 'October 30, 2026'],
    ['Source', SOURCE.name],
    ['Scope', f'All {len(code_cells)} nonempty code cells, their purpose, and all {len(images)} saved figures'],
    ['Main model', '1,000 trees; contamination="auto"; random_state=42'],
    ['Score direction', 'Higher anomaly_score = more unusual'],
], [130,369])
sub('What the notebook does')
p('The model learns which combinations of pitch context and glove velocity are common. Pitches that are easier to isolate with random tree splits receive more unusualness. The notebook then inspects score distributions, high-scoring pitches, feature correlations, and ranking sensitivity.')
sub('How to read this report')
p('The first pages explain the score calculation and saved visual results. The code listing reproduces every nonempty code cell in notebook order, with short explanations and source-line numbers. Notebook markdown is summarized in the discussion.')
p('This report documents the saved notebook and its embedded outputs. Models were not re-executed for report generation; saved outputs may reflect a previous execution if a cell was edited later. No source code or CSV data was changed.', 'SmallText')
p('Unusualness is not proof of a decoy, an error, or intent. This notebook has no verified anomaly labels.', 'SmallText')

newpage()
heading('1. Anomaly score, simply')
sub('The idea')
p('Each isolation tree makes random splits. A pitch that differs from most others tends to be separated in fewer splits. A common pitch usually needs more splits. Isolation Forest combines these path lengths across its trees.')
sub('The exact calculation used in your code')
p('anomaly_score = -model.decision_function(X)', 'Formula')
p('Scikit-learn calculates decision_function as score_samples minus an offset. Your code reverses its sign so that larger numbers are easier to interpret as more unusual. [1]')
p('decision = score_samples - offset_<br/>anomaly_score = offset_ - score_samples', 'Formula')
p('With contamination="auto", offset_ is -0.5. Therefore, in your current notebook: [1]')
p('anomaly_score = -0.5 - score_samples', 'Formula')
table([
    ['score_samples (example)', 'decision_function', 'Your anomaly_score', 'Interpretation'],
    ['-0.65', '-0.15', '+0.15', 'More unusual; below model threshold'],
    ['-0.40', '+0.10', '-0.10', 'Less unusual; above model threshold'],
], [120,115,120,144])
p('The values above are illustrative, not measurements from individual pitches. Positive anomaly_score values correspond to negative decision_function values and the model\'s outlier side of the threshold. Zero is the boundary. Larger values indicate more unusual observations; the score is not a probability.', 'SmallText')
sub('Model threshold versus review budget')
p('model.predict(X) returns -1 for an outlier and +1 for an inlier. In contrast, a top-1% or top-10% plot selects a review budget by ranking. A percentile cutoff can include scores below zero and does not mean that the selected fraction is the true anomaly rate.')

newpage()
heading('2. Input representation and experiments')
feature_tree = ast.parse(''.join(notebook['cells'][3]['source']))
features = ast.literal_eval(feature_tree.body[0].value)
p(f'The main model uses {len(features)} numeric columns after encoding. They cover handedness, pitch type/family, base occupancy, count, leverage, game situation, matching flags, and glove velocity. Pitch identifiers are retained in the data but not included in X.')
sub('Preprocessing')
p('base_state is expanded into dummy columns. Batter handedness, pitcher handedness, and pitch type are label-encoded before selecting features. Rows missing inning/top/outs are removed first; rows missing any selected model feature are then removed. There is no scaling, imputation, or train/test split in the saved pipeline.')
sub('Two distinct baselines')
table([
    ['Experiment', 'Settings and purpose'],
    ['Main model and seed test', '1,000 trees; auto samples; all features. Seeds: 7, 42, 123, 2026, 99.'],
    ['Hyperparameter sensitivity', 'Separate baseline: 200 trees, auto samples, all features, seed 42.'],
    ['Trees tested', '100, 200, 400. More trees increase work and may reduce sampling variability.'],
    ['Samples per tree tested', '128, auto, 512. Auto uses min(256, number of training rows). [1]'],
    ['Feature fraction tested', '0.5, 0.75, 1.0. Changes the feature subset available to each tree.'],
], [150,349])
sub('Interpretation of the comparisons')
p('Spearman correlation describes agreement of the full ranking. Top-k overlap is the number of shared selected pitches divided by k. The code uses ceil(0.01 * len(X)) or ceil(0.05 * len(X)); stable sorting breaks ties by source-row order. Neither statistic estimates detection accuracy.')
p('The seven hyperparameter settings change one parameter at a time. Contamination remains auto because it changes the threshold rather than the ordering of scores. The notebook imports GridSearchCV but does not use it. [1]')

newpage()
heading('3. Saved plots and observations')
sub('Random-seed ranking stability')
figure(4, 'Saved output from notebook cell 5. All models use 1,000 trees; the only changed setting is the random seed.', 270)
table([
    ['Saved measure', 'Result'],
    ['Top 1% mean overlap', '81.64%; pairwise range 76.36%-87.27%'],
    ['Top 5% mean overlap', '89.02%; pairwise range 87.27%-90.91%'],
    ['Spearman versus seed 42', '0.994314-0.995812 for the other four seeds'],
], [220,279])
p('The full rankings agree closely, while the narrow review list still changes across runs. The top-5% list is more consistent than the top-1% list. These are saved diagnostic results, not proof that the flagged pitches are relevant decoys.')

newpage()
heading('4. Score distribution and high-scoring pitches')
figure(5, 'Saved main-model histogram. The x-axis is the sign-flipped anomaly score; rightward means more unusual.', 240)
figure(6, 'Saved leverage-versus-glove-velocity scatterplot. remove_bottom=90 retains approximately the top 10% of scores; ties can retain more than exactly 10%.', 245)

newpage()
heading('5. Feature associations')
figure(7, 'Saved top-20 Spearman correlations with anomaly_score, ordered by absolute magnitude. Red indicates positive association; blue indicates negative association.', 555)
p('Correlation measures monotonic association, not feature importance or cause. A feature can matter even with low correlation, for example when both unusually low and unusually high values produce high scores. Encoded pitch_type and handedness codes are excluded from this plot because their numeric order is arbitrary.', 'SmallText')

newpage()
heading('6. Hyperparameter plots and limitations')
figure(12, 'Saved seven-setting comparison. Both panels refer to the independent 200-tree baseline, not the main 1,000-tree model.', 260)
sub('What these plots establish')
p('The left panel shows changes to the score distribution; the right shows changes to the top-1% review list. A distribution shift or greater overlap does not identify a better detector. The same rows are used for fitting and scoring.')
sub('Limits to retain when reporting results')
for text in [
    'No ground-truth labels: precision, recall, anomaly accuracy, and decoy intent have not been established.',
    'The representation contains overlapping category encodings and coarse/continuous versions of some variables. Rare context may influence scores independently of glove behavior.',
    'Complete-case filtering may change which catchers, dates, or pitch types are represented. Infinity is not explicitly removed by drop_nulls.',
    'Tracking jumps, occlusion, calibration differences, and timing errors may create apparent anomalies. The CSV provides scalar glove velocity, not complete trajectories.',
    'Training time, scoring time, memory use, held-out game evaluation, and identified trajectory case studies are not implemented in this saved notebook.',
]:
    p('- ' + text, 'SmallText')

newpage()
heading('7. Complete notebook code')
p('Every nonempty code cell is reproduced below in original order. Long printed lines wrap for readability; only the first printed segment carries the source-line number. Comments are preserved, including the noted top-25% comment mismatch. The notebook itself is also embedded as a PDF attachment.', 'SmallText')
table([['Notebook cell', 'Code purpose']] + [[i+1,names[i][0]] for i,_ in code_cells], [110,389])
p('Run the cells in order with test (1).csv in the working directory. Required libraries: polars, numpy, scikit-learn, scipy, matplotlib, and seaborn. The code does not persist a fitted model or export review tables.', 'SmallText')

listing_lines = 0
for i, code in code_cells:
    title, explanation = names[i]
    rendered = []
    for number, line in enumerate(code.splitlines(), 1):
        segments = textwrap.wrap(line.expandtabs(4), width=96, replace_whitespace=False,
                                 drop_whitespace=False, break_long_words=True, break_on_hyphens=False) or ['']
        rendered.append(f'{number:>3}  {segments[0]}')
        rendered.extend('     ' + segment for segment in segments[1:])
    listing_lines += len(code.splitlines())
    # Each chunk gets a fresh page so code is never clipped at page boundaries.
    for start in range(0, len(rendered), 48):
        newpage()
        heading(f'Cell {i+1:02d} / {title}')
        if start == 0:
            p(explanation, 'SmallText')
        else:
            p('Continued from the preceding page.', 'SmallText')
        story.append(Preformatted('\n'.join(rendered[start:start+48]), styles['CodeText']))

newpage()
heading('Reference and provenance')
p('[1] Scikit-learn, IsolationForest API documentation. Parameter behavior, score direction, decision_function = score_samples - offset_, and offset_ = -0.5 when contamination="auto".', 'Text')
p('<link href="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html" color="#087f8c">scikit-learn.org / IsolationForest documentation</link>', 'SmallText')
sub('Source snapshot')
p(f'Notebook: {SOURCE.name}<br/>Report date: October 30, 2026<br/>Code cells reproduced: {len(code_cells)}<br/>Source lines reproduced: {listing_lines}<br/>Saved figures reproduced: {len(images)}', 'SmallText')
p('SHA-256 of the source notebook:', 'SmallText')
story.append(Preformatted(hashlib.sha256(source_bytes).hexdigest(), styles['CodeText']))
p('This report describes source code and saved outputs. It does not establish that saved outputs were generated by the exact current source or that all code has been rerun in a fresh kernel. The original notebook and dataset remain unchanged.', 'SmallText')

def page_decor(canvas, doc):
    w,h = A4
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#dce5eb'))
    canvas.line(48,h-38,w-48,h-38)
    canvas.setFont('Helvetica',8)
    canvas.setFillColor(GRAY)
    canvas.drawString(48,h-27,'OPENDECOY  /  ISOLATION FOREST')
    canvas.drawString(48,28,'Notebook code and saved-output report  |  October 30, 2026')
    canvas.drawRightString(w-48,28,str(doc.page))
    canvas.restoreState()

target = OUT / 'OpenDecoy_Isolation_Forest_Report.pdf'
doc = SimpleDocTemplate(str(target), pagesize=A4, rightMargin=48, leftMargin=48,
                        topMargin=56, bottomMargin=48,
                        title='OpenDecoy - Isolation Forest Code and Results', author='OpenDecoy')
doc.build(story, onFirstPage=page_decor, onLaterPages=page_decor)
pdf = fitz.open(target)
pdf.embfile_add(SOURCE.name, source_bytes, filename=SOURCE.name,
                desc='Original notebook snapshot used for this report')
attached = pdf.tobytes(garbage=4, deflate=True)
pdf.close()
target.write_bytes(attached)

pdf = fitz.open(target)
assert pdf.embfile_count() == 1
assert pdf.embfile_get(0) == source_bytes
assert SOURCE.read_bytes() == source_bytes
text = '\n'.join(page.get_text() for page in pdf)
assert 'anomaly_score = -model.decision_function(X)' in text
for i,_ in code_cells:
    assert f'Cell {i+1:02d} /' in text
for page in pdf:
    page.get_pixmap(matrix=fitz.Matrix(1.2,1.2)).save(TMP/f'page-{page.number+1:02d}.png')
print(json.dumps({'pdf':str(target),'pages':len(pdf),'code_cells':len(code_cells),
                  'code_lines':listing_lines,'saved_figures':len(images)},indent=2))
