"""Create an eight-page, single-column IEEE-style report from measured evidence."""
from pathlib import Path
from html import escape
import json, shutil, re
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from PIL import Image as PILImage
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/feedback_2026-12-04/submission_data.json'
FIG=ROOT/'report/figures/final'
TITLE='Spectral-Spatial Feature Selection for Hyperspectral Land-Cover Classification Using an Enhanced SVM'

def build():
 audit=json.loads((ROOT/'results/feedback_2026-12-04/audit.json').read_text())
 assert audit['status']=='PASS' and audit['completed_evaluations']==35
 d=json.loads(DATA.read_text())
 base={r['method']:r for r in d['baseline']}
 fresh={(r['protocol'],r['method']):r for r in d['summary']}
 def mean_sd(r,key='macro_f1'):
  return f"{100*r[key+'_mean']:.2f} ± {100*r[key+'_sd']:.2f}"
 def old(r,protocol,key='macro_f1'):
  return f"{100*r[key+'_mean_'+protocol]:.2f} ± {100*r[key+'_std_'+protocol]:.2f}"
 def new(p,m):return fresh[p,m]
 for name,file in [('TimesNR','times.ttf'),('TimesNR-Bold','timesbd.ttf'),('TimesNR-Italic','timesi.ttf')]:
  pdfmetrics.registerFont(TTFont(name,str(Path('C:/Windows/Fonts')/file)))
 pdfmetrics.registerFontFamily('TimesNR',normal='TimesNR',bold='TimesNR-Bold',italic='TimesNR-Italic',boldItalic='TimesNR-Bold')
 normal=ParagraphStyle('Body',fontName='TimesNR',fontSize=10.5,leading=13.3,alignment=TA_JUSTIFY,spaceAfter=7)
 heading=ParagraphStyle('Section',parent=normal,fontName='TimesNR-Bold',fontSize=11,leading=14,alignment=TA_CENTER,spaceBefore=8,spaceAfter=9)
 small=ParagraphStyle('Small',parent=normal,fontSize=9,leading=11,spaceAfter=5)
 caption=ParagraphStyle('Caption',parent=small,alignment=TA_CENTER,spaceAfter=8)
 cell=ParagraphStyle('Cell',parent=small,fontSize=9,leading=11,spaceAfter=0)
 title=ParagraphStyle('Title',parent=normal,fontName='TimesNR-Bold',fontSize=19,leading=22,alignment=TA_CENTER,spaceAfter=10)
 author=ParagraphStyle('Author',parent=normal,fontSize=11,leading=14,alignment=TA_CENTER,spaceAfter=12)
 width=A4[0]-100
 story=[];md=[]
 def p(text,style=normal):
  story.append(Paragraph(text,style)); mdtext=text.replace('<b>','**').replace('</b>','**').replace('<i>','*').replace('</i>','*'); md.append(re.sub(r'<link href="([^"]+)">([^<]+)</link>',r'[\2](\1)',mdtext))
 def h(text):
  story.append(Paragraph(text,heading));md.append('## '+text)
 def table(label,headers,rows,weights=None):
  p(label,caption)
  widths=[width*x/sum(weights) for x in weights] if weights else [width/len(headers)]*len(headers)
  data=[[Paragraph('<b>'+escape(str(x))+'</b>',cell) for x in headers]]+[[Paragraph(escape(str(x)),cell) for x in row] for row in rows]
  t=Table(data,colWidths=widths,repeatRows=1,hAlign='CENTER')
  t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),('LINEABOVE',(0,0),(-1,0),.6,colors.black),('LINEBELOW',(0,0),(-1,0),.4,colors.black),('LINEBELOW',(0,-1),(-1,-1),.6,colors.black)]))
  story.extend([t,Spacer(1,8)])
  md.extend(['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])
 def figure(name,label,maxh=220):
  path=FIG/name
  with PILImage.open(path) as im:w,hh=im.size
  scale=min(width/w,maxh/hh)
  story.append(KeepTogether([Image(str(path),w*scale,hh*scale),Paragraph(label,caption)]))
  md.append(f'![{label}](figures/final/{name})')
 def page(): story.append(PageBreak());md.append('<!-- pagebreak -->')
 p(TITLE,title);md[0]='# '+TITLE
 p('Himanshu Sinha (S20240020290)<br/>Ghule Yash Mahesh (S20240020288)<br/>Pattern Recognition, Monsoon 2026',author)
 spatial=new('spatial_block','mnf20_spatial');mnf=new('spatial_block','mnf20')
 p('<b>Abstract—</b> This project studies how spectral compression and local spatial statistics affect land-cover classification on WHU-Hi-LongKou. Fisher scores rank the 270 spectral bands, and an absolute-correlation threshold removes redundant inputs. An RBF support vector machine uses either the retained bands or those bands with 3 × 3 local means and standard deviations. The original threshold of 0.95 retained six bands in the random-pixel experiments. The revised study varies six thresholds, compares MNF-20 with and without the same spatial features, and evaluates buffered spatial blocks and a contiguous row holdout. Over five seeds, the original spatial feature model obtains '+old(base['E5'],'pixel')+'% test macro-F1 under random-pixel splitting and '+old(base['E5'],'spatial')+'% under buffered blocks, a 5.24 percentage-point decrease. With a fixed 20-component MNF representation, buffered-block macro-F1 is '+mean_sd(mnf)+'% without spatial statistics and '+mean_sd(spatial)+'% with them. Confusion counts explain the low precision of narrow-leaf soybean and mixed weed. These are same-scene measurements; neither split variability nor the observed score differences establish performance on a new geographic scene.')
 p('<b>Index Terms—</b> Hyperspectral classification, band selection, Fisher score, minimum noise fraction, spatial validation, support vector machine.',small)
 h('I. INTRODUCTION')
 p('A hyperspectral image records a spectrum at each pixel. Adjacent wavelengths can carry similar information, so supplying every band to a classifier may be unnecessary. Removing too many bands can also discard differences needed to separate crops. Local image statistics offer another source of information, but neighbouring training and test pixels may then share measurements. The project examines both the feature trade-off and the evaluation conditions under which an apparent improvement occurs.')
 p('WHU-Hi provides UAV imagery with detailed agricultural classes [1], [2]. SVM classification and random forests are established methods [3], [5]; the contribution here is an evaluated combination of feature selection and spatial statistics. The term “enhanced SVM” in the project title refers to its inputs. The SVM objective and solver are unchanged.')
 h('II. DATA AND STUDY QUESTIONS')
 p('The LongKou cube has 550 × 400 pixels and 270 bands. Its label image contains 204,542 labelled pixels in nine classes; 15,458 background pixels are excluded. Both MAT files were checked for dimensions, finite values and agreement with the official class counts [2]. The questions are whether relaxing correlation pruning helps, whether spatial statistics also help MNF-20, and how geographically separated evaluation changes the interpretation of accuracy.')
 page()
 h('III. FEATURE CONSTRUCTION AND MODEL SELECTION')
 p('<b>A. Fisher ranking and correlation pruning.</b> For each band j, the score is the between-class sum of squares divided by the within-class sum of squares, computed on the capped training set:')
 p('F<sub>j</sub> = [Σ<sub>c</sub> n<sub>c</sub>(μ<sub>cj</sub> − μ<sub>j</sub>)²] / [Σ<sub>c</sub> n<sub>c</sub>σ²<sub>cj</sub> + 10<sup>−12</sup>].',caption)
 p('Bands are visited in descending score order. A nonconstant band is accepted only when its absolute Pearson correlation with every earlier accepted band is at most τ. The revised sweep fixes τ in {0.80, 0.90, 0.95, 0.98, 0.99, 0.995} before scoring. It uses the entire retained set at each threshold. Selected-only SVM has k inputs; FRSS-SVM concatenates the raw values, local means and population standard deviations, giving 3k inputs. The window is 3 × 3 with reflected image borders.')
 p('<b>B. PCA and MNF.</b> PCA retains high-variance directions of standardized training spectra. MNF uses an estimated noise covariance C<sub>n</sub> and solves C<sub>x</sub>v = λC<sub>n</sub>v [4]. Differences (x<sub>p</sub> − x<sub>q</sub>)/√2 from horizontally or vertically adjacent capped training pixels estimate noise. Both endpoints must be in training. A trace-scaled ridge of 0.001 stabilizes C<sub>n</sub>; at least 300 pairs are required. Components are ordered by descending eigenvalue. Signal changes across field edges can contaminate this noise estimate.')
 p('The added matched comparison keeps exactly 20 MNF components. Their local means and standard deviations produce 60 inputs for MNF-20 + spatial. The fitted spectral transform is identical within each pair. Scaling of components and spatial features uses training rows only. Applying a fitted transform to the image does not refit it on held-out measurements.')
 p('<b>C. Classifiers and training budget.</b> All SVM comparisons use an RBF kernel and the grid C in {1, 10}, γ in {scale, 0.01}. Validation macro-F1 chooses parameters. Ties retain the first candidate; the winning fitted model scores test pixels without a train-plus-validation refit. A common random subset of at most 1,000 pixels per class fits every candidate within a split. The five seeds are 7, 19, 42, 73 and 101. The random-forest baseline uses 100 or 200 trees, depth at most 24 and minimum leaf size 2 [5].')
 h('IV. EVALUATION PROTOCOLS')
 table('TABLE I. SPLIT DEFINITIONS',['Protocol','Training / validation / test design'],[
 ['Random pixels','Stratified 70% / 15% / 15%; neighbouring feature windows can overlap.'],
 ['Buffered blocks','40 × 40 blocks assigned 70% / 15% / 15% by block count, with two-pixel erosion on each partition side.'],
 ['Row holdout','Top 70% of rows for development, bottom 30% for test. A fixed 15% of top-region blocks provides validation; all supports are buffered.']],[1,3.2])
 p('Buffered-block assignment accepts the first seeded permutation with at least 20 labelled pixels of every class in each partition, within 1,000 attempts. This uses labels for coverage, not test scores. Runtime dilation checks verify that complete 3 × 3 supports are disjoint. The row holdout does not retry assignments for class coverage. Accuracy is the fraction correct; macro-F1 averages class F1 scores with zero division set to zero. Tables show mean ± sample SD (ddof = 1) across five seeds. Repeated splits of one scene are not independent scenes.')
 page()
 h('V. ORIGINAL BASELINES UNDER SPATIAL SEPARATION')
 p('Table II preserves the earlier measured runs as the baseline. PCA and MNF originally chose between 20 and 50 components on validation. Selected-band methods used τ = 0.95. The later fixed-MNF-20 experiment in Section VII removes that component-count choice from its paired spatial comparison.')
 table('TABLE II. TEST MACRO-F1 (%) ACROSS FIVE SEEDS',['Method','Random pixels','Buffered blocks','Change (pp)'],[[label,old(base[m],'pixel'),old(base[m],'spatial'),f"{base[m]['delta_macro_f1_percentage_points']:+.2f}"] for m,label in [('E0','Majority'),('E1','All-band SVM'),('E2','PCA-SVM'),('E3','MNF-SVM'),('E4','Selected SVM'),('E5','FRSS-SVM'),('E6','Spatial RF')]], [1.4,1.25,1.25,.9])
 figure('protocol_comparison.png','Fig. 1. Same-scene protocol comparison. Error bars show sample SD across five seeds. Different protocols contain different held-out pixels.',200)
 p('FRSS-SVM accuracy changes from '+old(base['E5'],'pixel','accuracy')+'% to '+old(base['E5'],'spatial','accuracy')+'%. Its macro-F1 falls by 5.24 points, while MNF-SVM remains the highest-scoring original baseline. The original selected-only model loses substantial accuracy at six bands; adding local statistics recovers much of that loss. Under random-pixel splitting, E5 minus E4 is +14.99 ± 0.25 macro-F1 points. E5 minus all-band SVM is −0.31 ± 0.75 points, so the original spatial model did not improve macro-F1 over the all-band baseline.')
 p('A saved overlap diagnostic found that about 46% of validation/test feature windows in the random-pixel runs intersected training feature windows. Buffered blocks remove this direct support overlap. The score differences also reflect changed class proportions and test locations, so they do not measure the causal effect of leakage alone. The random-pixel score is an optimistic same-scene comparison, not a proven numerical upper bound.')
 page()
 h('VI. FEEDBACK 1: CORRELATION-THRESHOLD SENSITIVITY')
 p('The instructor noted that τ = 0.95 kept only six bands. The revised experiment evaluates the six prespecified thresholds on the same buffered-block splits and training subsets. Each threshold receives the same four SVM parameter candidates. Figure 2 plots the best validation macro-F1 at each threshold and the retained-band count. Error bars describe variation across the five splits; they are not confidence intervals.')
 figure('threshold_sweep.png','Fig. 2. Threshold sensitivity on validation pixels. Left: macro-F1 for spectral-only and spatial features. Right: mean retained bands; labels show the observed count or range.',220)
 gs={(r['method'],r['threshold']):r for r in d['threshold_summary']}
 rows=[]
 for t in [.8,.9,.95,.98,.99,.995]:
  a,b=gs['selected',t],gs['selected_spatial',t]
  rows.append([str(t),str(int(a['band_min'])) if a['band_min']==a['band_max'] else f"{int(a['band_min'])}-{int(a['band_max'])}",f"{100*a['f1']:.2f} ± {100*a['sd']:.2f}",f"{100*b['f1']:.2f} ± {100*b['sd']:.2f}"])
 table('TABLE III. THRESHOLD SWEEP: VALIDATION MACRO-F1 (%)',['τ','Retained bands','Selected only','With spatial'],rows,[.6,1,1.6,1.6])
 chosen=d['selected_thresholds']
 for method,label in [('threshold_selected','selected-only SVM'),('threshold_selected_spatial','FRSS-SVM')]:
  choices=[r for r in chosen if r['method']==method]
  p('Validation selects thresholds '+', '.join(f"{r['selected_threshold']:g}" for r in sorted(choices,key=lambda r:SEED_ORDER(r['seed'])))+' for '+label+' in seed order 7, 19, 42, 73, 101. Its resulting held-out macro-F1 is '+mean_sd(new('spatial_block',method))+'%.')
 p('The test set scores only the threshold selected by validation for each method and seed. Thus the curve is a sensitivity analysis on validation, while the test numbers assess the full selection procedure. More retained bands do not automatically imply a better classifier: the score reflects redundancy, class separation and the SVM parameters together. This sweep expands the original search budget and should not be mistaken for a fixed-band causal ablation.')
 page()
 h('VII. FEEDBACK 2: MNF-20 WITH 3 × 3 SPATIAL FEATURES')
 p('The original report compared spatially enriched selected bands with a spectral-only MNF baseline. The added experiment applies the same spatial idea to MNF itself. Each pair shares the split, training pixels, fitted noise covariance and first 20 components. MNF-20 has 20 classifier inputs; MNF-20 + spatial has 60. Each uses the same validation grid, fitted independently after the representation is fixed.')
 rows=[]
 for protocol,label in [('pixel','Random pixels'),('spatial_block','Buffered blocks')]:
  for method,title2 in [('mnf20','MNF-20'),('mnf20_spatial','MNF-20 + spatial')]:
   r=new(protocol,method);rows.append([label,title2,mean_sd(r),mean_sd(r,'accuracy')])
 table('TABLE IV. FIXED-COMPONENT MNF COMPARISON (%)',['Protocol','Representation','Macro-F1','Accuracy'],rows,[1.1,1.4,1.3,1.3])
 figure('mnf_spatial.png','Fig. 3. Test macro-F1 for the matched 20-component MNF comparison. Error bars show sample SD; both variants use independently validation-selected SVM parameters.',220)
 for r in d['mnf_deltas']:
  label='random-pixel' if r['protocol']=='pixel' else 'buffered-block'
  p('For the '+label+' protocol, the paired change from adding spatial statistics is '+f"{r['mean']:+.2f} ± {r['sd']:.2f}"+' macro-F1 percentage points. This difference is computed within each seed before averaging.')
 p('Local statistics can suppress isolated fluctuations and represent small neighbourhoods. They may also blur class boundaries. The measured paired changes, rather than an assumption that more context is always useful, determine the conclusion. Random-pixel windows share scene measurements across partitions, so the buffered-block result is the more relevant comparison for separated supports. Neither result establishes transfer to another scene, sensor or growing season.')
 page()
 h('VIII. FEEDBACK 3: CONTIGUOUS ROW HOLDOUT')
 p('In addition to the buffered-block evaluation, the revised run uses rows 0–384 as the development region and rows 385–549 as the nominal test region, with zero-based row indices. Two-pixel erosion removes boundary pixels from each partition. Training and validation consist of distinct blocks within the top region. The resulting test set contains 59,241 labelled pixels, fixed across all five seeds; seeds change fitting samples and validation blocks, not the bottom test region.')
 figure('split_maps.png','Fig. 4. Ground-truth class IDs (Table V) and two spatial protocols for seed 7. Split colours identify labelled partition centres; grey includes exclusions and background.',225)
 coverage=d['row_coverage']
 table('TABLE V. CLASS COVERAGE OF THE ROW HOLDOUT (SEED 7)',['Class','Fitting pixels','Validation pixels','Test pixels'],[[str(i)+'. '+name,coverage['train'][str(i)],coverage['validation'][str(i)],coverage['test'][str(i)]] for i,name in enumerate(['Corn','Cotton','Sesame','Broad-leaf soybean','Narrow-leaf soybean','Rice','Water','Roads and houses','Mixed weed'],1)],[1.7,1,1,1])
 row=new('row_holdout','selected_spatial_095')
 p('With τ = 0.95, FRSS-SVM achieves '+mean_sd(row,'accuracy')+'% accuracy and '+mean_sd(row)+'% fixed-nine-class macro-F1. Cotton, sesame and narrow-leaf soybean have zero test support. Fixed-nine-class macro-F1 therefore has a ceiling of 66.67% in this split, even with perfect predictions. Averaging only the six classes with test support gives '+f"{100*d['row_six_mean']:.2f} ± {100*d['row_six_sd']:.2f}"+'%. That six-class number has a different denominator from the main nine-class tables.')
 p('The all-class buffered-block comparison provides the reported 5.24-point macro-F1 drop. The contiguous holdout demonstrates a harder change in location but cannot independently test the three absent classes. Some seeded validation regions also lack classes; coverage is recorded without selecting replacement seeds. Its score drop mixes geographic change and class support, and its SD is conditional on one fixed test region.')
 page()
 h('IX. FEEDBACK 4: LOW PRECISION IN TWO CLASSES')
 p('Table VI gives the original random-pixel FRSS-SVM class metrics. Narrow-leaf soybean and mixed weed have high recall but lower precision: their predicted regions include substantial numbers of pixels from other classes. Overall accuracy hides this imbalance.')
 table('TABLE VI. ORIGINAL FRSS-SVM CLASS METRICS, MEAN (%)',['Class','Precision','Recall','F1'],[[r['class_name'],f"{100*r['precision_mean']:.2f}",f"{100*r['recall_mean']:.2f}",f"{100*r['f1_mean']:.2f}"] for r in d['per_class_pixel']],[2,1,1,1])
 figure('pooled_confusion.png','Fig. 5. Row-normalized confusion matrix pooled over five original random-pixel evaluations. A scene pixel may contribute in more than one split; these are evaluation counts.',280)
 p('Across five splits, narrow-leaf soybean has 2,968 true positives and 1,493 false positives. Broad-leaf soybean supplies 1,292 (86.54%) of those false positives. Mixed weed has 3,767 true positives and 1,326 false positives, including 850 (64.10%) from broad-leaf soybean and 415 from corn.')
 p('Broad-leaf soybean contributes 63,212 scene pixels, versus 4,151 narrow-leaf soybean and 5,229 mixed-weed pixels. A small error rate from this larger class can therefore lower minority-class precision. The balanced training cap changes class priors. Similar crop spectra and boundary smoothing are plausible additional causes, but the current experiments do not isolate them.')
 page()
 h('X. CONCLUSION AND LIMITATIONS')
 p('Aggressive correlation pruning saves inputs but loses discriminative information. The threshold sweep now measures that trade-off rather than relying on the six-band outcome at τ = 0.95. The matched MNF-20 study tests whether the spatial augmentation also benefits a stronger spectral representation. Buffered evaluation lowers the original FRSS-SVM macro-F1 by 5.24 points. The contiguous holdout exposes a separate issue: spatial regions need not contain every class, so class support must accompany a reported macro score.')
 p('All experiments concern one image. Buffered blocks remove overlapping 3 × 3 supports but cannot remove longer-range spatial autocorrelation. Coverage-constrained block assignment conditions on the label map. Repeated split SD is not uncertainty across independent scenes, and the row test region is identical across seeds. The compact hyperparameter grid and approximate neighbour-based noise estimate further limit interpretation. The expanded threshold search changes the tuning budget. Future work should use independently acquired scenes and assess class-prior calibration and boundary errors explicitly.')
 h('XI. REPRODUCIBILITY')
 p('The standalone notebook embeds its implementation and runs a one-seed demonstration without input prompts. It loads the bundled LongKou files, or downloads them from the official source if absent. Missing dependencies install automatically; a prepared environment and bundled data avoid network access. The notebook labels the demonstration separately from the five-seed report and exposes full reproduction functions. Saved predictions, split indices, candidate scores, source/data fingerprints and an independent audit accompany the full runs. Historical results and the new feedback study remain separate.')
 p('Source repository: <link href="https://github.com/himanshu09120/Spectral-Spatial-Feature-Selection-for-Hyperspectral-Land-Cover-Classification-Using-an-Enhanced-SVM">github.com/himanshu09120/Spectral-Spatial-Feature-Selection-for-Hyperspectral-Land-Cover-Classification-Using-an-Enhanced-SVM</link>. The submission archive contains the source used here. A local build does not verify that the remote repository has been updated.',small)
 h('APPENDIX: CONTRIBUTION ALLOCATION')
 p('Himanshu Sinha (S20240020290): problem formulation, related work, Fisher/correlation selection, spectral-spatial methodology and interpretation. Ghule Yash Mahesh (S20240020288): dataset validation, evaluation splits, PCA/MNF comparisons, metric audits and reproducibility. The existing project record allocates 50% to each member. This records responsibilities, not independently verified authorship of each file. Both members are responsible for final review and explaining the complete work.',small)
 p('<b>Assistance disclosure.</b> AI tools assisted implementation, debugging and preparation of draft text and figures. All performance values in this report come from saved computations. Method and dataset sources are credited below.',small)
 h('REFERENCES')
 refs=[
 '[1] X. Hu, Y. Zhong, C. Luo, and X. Wang, “WHU-Hi: UAV-borne hyperspectral with high spatial resolution (H2) benchmark datasets for hyperspectral image classification,” arXiv:2012.13920v2, 2021. doi: 10.48550/arXiv.2012.13920.',
 '[2] Wuhan University RSIDEA, “WHU-Hi resource sharing,” accessed Dec. 4, 2026. [Online]. Available: https://rsidea.whu.edu.cn/e-resource_WHUHi_sharing.htm',
 '[3] C.-C. Chang and C.-J. Lin, “LIBSVM: A library for support vector machines,” ACM Trans. Intell. Syst. Technol., vol. 2, no. 3, Art. 27, 2011. Author copy: https://www.csie.ntu.edu.tw/~cjlin/papers/libsvm.pdf',
 '[4] A. A. Green, M. Berman, P. Switzer, and M. D. Craig, “A transformation for ordering multispectral data in terms of image quality with implications for noise removal,” IEEE Trans. Geosci. Remote Sens., vol. 26, no. 1, pp. 65–74, 1988. doi: 10.1109/36.3001.',
 '[5] L. Breiman, “Random forests,” Machine Learning, vol. 45, pp. 5–32, 2001. Author copy: https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf']
 for r in refs:p(r,small)
 archive=ROOT/'report/archive';archive.mkdir(exist_ok=True)
 for source,dest in [(ROOT/'report/final_report.md',archive/'final_report_2026-11-20.md'),(ROOT/'output/pdf/final_report.pdf',archive/'final_report_2026-11-20.pdf')]:
  if source.exists() and not dest.exists():shutil.copy2(source,dest)
 (ROOT/'report/final_report.md').write_text('\n\n'.join(md)+'\n',encoding='utf-8')
 target=ROOT/'output/pdf/final_report.pdf'
 doc=SimpleDocTemplate(str(target),pagesize=A4,leftMargin=50,rightMargin=50,topMargin=42,bottomMargin=42,title=TITLE,author='Himanshu Sinha; Ghule Yash Mahesh')
 def footer(canvas,document):
  canvas.setFont('TimesNR',8);canvas.drawCentredString(A4[0]/2,23,str(document.page))
 doc.build(story,onFirstPage=footer,onLaterPages=footer)
 pages=len(PdfReader(target).pages)
 assert pages<=10,f'Page limit exceeded: {pages}'
 print(f'{target}: {pages} pages')
 return pages

def SEED_ORDER(seed):return [7,19,42,73,101].index(seed)
if __name__=='__main__':build()
