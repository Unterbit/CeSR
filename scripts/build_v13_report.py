"""Build the v0.13 report only from complete, frozen primary/development audits."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib.units import inch
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from benchmark_v13 import validate_test_gate
OUT=ROOT/'reports/v13_analysis';OUT.mkdir(exist_ok=True)
FRESH=ROOT/'reports/v13_fresh';DEV=ROOT/'reports/v13_development_runs'
def load(p):return json.loads(Path(p).read_text())
def pct(v):return f'{100*v:.2f}%'
def num(v):return f'{v:.6g}'
def nice(s):return str(s).replace('_',' ')
def required(p):
 if not p.exists():raise RuntimeError(f'Incomplete audit: {p}')
 return load(p)

for directory in [FRESH,DEV]:validate_test_gate(directory)
stats=required(OUT/'stats_summary.json')
independent=required(OUT/'independent_statistical_verification.json')
development_audit=required(DEV/'development_error_analysis.json')
fresh_error_audit=required(FRESH/'error_analysis.json')
if not independent.get('all_checks_passed') or stats.get('verified_jobs')!=19:
 raise RuntimeError('Complete independent fresh reconstruction is required before reporting')
if development_audit.get('status')!='COMPLETE' or development_audit.get('missing_datasets'):
 raise RuntimeError('Complete development error analysis is required before reporting')
fresh_plan=load(FRESH/'study_plan.json');dev_plan=load(DEV/'study_plan.json')
sources={s['name']:s for s in load(FRESH/'sources/published_comparators.json')['datasets']}
prior_c={s['name']:s for s in load(ROOT/'reports/v12_analysis/sources/published_sources_v12.json')['datasets']}
prior_r={s['name']:s for s in load(ROOT/'reports/v12_analysis/sources/published_regression_sources_v12.json')['datasets']}
records=[];evaluations={};training={}
for phase,directory,plan in [('fresh',FRESH,fresh_plan),('development',DEV,dev_plan)]:
 for dataset in plan['datasets']:
  n=dataset['name'];task=dataset['task'];metric='accuracy' if task=='classification' else 'rmse'
  for version in plan[task+'_versions']:
   folder=directory/n/'seed_42'/version
   e=required(folder/'evaluation.json');s=required(folder/'search.json')
   evaluations[phase,n,version]=e;training[phase,n,version]=s
   if phase=='fresh':pub=sources[n]['published_value'];pub_models=sources[n]['published_models']
   elif task=='classification':pub=prior_c[n]['published_primary_accuracy'];pub_models=prior_c[n]['published_primary_models']
   else:pub=prior_r[n]['published_primary_rmse'];pub_models=prior_r[n]['published_primary_models']
   cv=e['selected_validation'].get('metric_value')
   if cv is None:cv=e['selected_validation']['mean_score']*(-1 if task=='regression' else 1)
   row={'phase':phase,'dataset':n,'task':task,'version':version,'seed':42,'train_n':dataset['n_train'],
    'test_n':dataset['n_test'],'length':dataset['n_features'],'selected':e['selected'],
    'procedure':e.get('selected_policy') or 'flat candidate selection','cv_metric_value':cv,
    'metric':metric,'test_value':e['metrics'][metric],'published_value':pub,
    'published_models':'; '.join(pub_models),'direction':'higher' if task=='classification' else 'lower',
    'meets_published_point':e['metrics'][metric]>=pub-1e-12 if task=='classification' else e['metrics'][metric]<=pub+1e-12,
    'train_seconds':e['train_wall_seconds'],'candidate_failures':len(e['failed_candidates']),
    'row_overlap':e['test_feature_rows_matching_training']}
   records.append(row)
  if phase=='development':
   versions=['v11','v12'] if task=='classification' else ['v12']
   for v in versions:
    if task=='classification':
     e=required(ROOT/'reports/v12_benchmark'/n/'seed_42'/v/'evaluation.json')
     value=e['policies']['accuracy']['metrics']['accuracy'];selected=e['policies']['accuracy']['candidate']
    else:
     e=required(ROOT/'reports/v12_regression'/n/'seed_42'/'evaluation.json')
     value=e['selected_metrics']['rmse'];selected=e['selected']
    records.append({**row,'version':v,'selected':selected,'procedure':'flat candidate selection',
       'cv_metric_value':None,'test_value':value,'meets_published_point':value>=pub-1e-12 if task=='classification' else value<=pub+1e-12,
       'train_seconds':e['train_wall_seconds'],'candidate_failures':len(e['failed_candidates_search']),
       'row_overlap':None})
frame=pd.DataFrame(records)
frame.to_csv(OUT/'CeSR_v0_13_Benchmark_Results.csv',index=False)
primary=frame[(frame.phase=='fresh')&(frame.version=='v13')]
dev13=frame[(frame.phase=='development')&(frame.version=='v13')]

def table_rows(phase,task):
 rows=[]
 for n in frame[(frame.phase==phase)&(frame.task==task)].dataset.drop_duplicates():
  part=frame[(frame.phase==phase)&(frame.dataset==n)].set_index('version');r=part.loc['v13']
  fmt=pct if task=='classification' else num
  rows.append([n,fmt(part.loc['v11','test_value']) if 'v11' in part.index else '—',fmt(part.loc['v12','test_value']),
               fmt(r.test_value),fmt(r.published_value),'Yes' if r.meets_published_point else 'No'])
 return rows

fresh_c=frame[(frame.phase=='fresh')&(frame.task=='classification')]
fresh_r=frame[(frame.phase=='fresh')&(frame.task=='regression')]
dev_c=frame[(frame.phase=='development')&(frame.task=='classification')]
summary={'primary_seed':42,'fresh_datasets':len(primary),'development_datasets':len(dev13),
 'fresh_published_targets_met':int(primary.meets_published_point.sum()),
 'fresh_classification_targets_met':int(primary[primary.task=='classification'].meets_published_point.sum()),
 'fresh_regression_targets_met':int(primary[primary.task=='regression'].meets_published_point.sum()),
 'strict_fresh_acceptance_met':bool(primary.meets_published_point.all()),
 'development_published_targets_met':int(dev13.meets_published_point.sum()),
 'fresh_classification_mean_accuracy':{v:float(g.test_value.mean()) for v,g in fresh_c.groupby('version')},
 'development_classification_mean_accuracy':{v:float(g.test_value.mean()) for v,g in dev_c.groupby('version')},
 'completed_new_searches':len(evaluations),
 'new_v13_candidate_fit_calls':sum(s.get('candidate_fit_calls',0) for (phase,n,v),s in training.items() if v=='v13'),
 'candidate_failures':int(frame[(frame.phase=='fresh')|(frame.version=='v13')].candidate_failures.sum()),
 'selection_procedure_counts':primary.procedure.value_counts().to_dict()}
for base in ['v11','v12']:
 piv=fresh_c.pivot(index='dataset',columns='version',values='test_value');d=piv.v13-piv[base]
 summary['fresh_classification_vs_'+base]={'wins':int((d>1e-12).sum()),'ties':int((abs(d)<=1e-12).sum()),'losses':int((d< -1e-12).sum()),'mean_difference_pp':float(d.mean()*100)}
(OUT/'key_findings_v13.json').write_text(json.dumps(summary,indent=2)+'\n')

# A single clear view with phase boundaries, not a mixed "held out" average.
INK='#142C3B';TEAL='#007D83';GRAY='#697D8C';GOLD='#B68119';RED='#B64F43'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,5.2),gridspec_kw={'width_ratios':[1,1.2]})
for ax,phase,title in zip(axes,['fresh','development'],['New frozen classification tests','Previously exposed development tests']):
 part=frame[(frame.phase==phase)&(frame.task=='classification')]
 names=list(part.dataset.drop_duplicates());yy=np.arange(len(names));p=part.pivot(index='dataset',columns='version',values='test_value').loc[names]
 for i,n in enumerate(names):ax.plot([p.loc[n,'v11']*100,p.loc[n,'v13']*100],[i,i],color='#C9D4DA',lw=2,zorder=1)
 for v,color,marker in [('v11',GRAY,'o'),('v12','#ABB8C2','s'),('v13',TEAL,'o')]:
  ax.scatter(p[v]*100,yy,label='CeSR '+v,color=color,s=38 if v!='v13' else 58,marker=marker,zorder=3)
 pub=part[part.version=='v13'].set_index('dataset').loc[names,'published_value'];ax.scatter(pub*100,yy,label='Best published point',color=GOLD,marker='D',s=32,zorder=2)
 ax.set_yticks(yy,names);ax.invert_yaxis();ax.set_xlim(max(0,min(part.test_value.min()*100-5,45)),102);ax.grid(axis='x',alpha=.16)
 ax.set_xlabel('Official test accuracy (%)');ax.set_title(title,fontweight='bold',pad=12)
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,bbox_to_anchor=(.55,.005),frameon=False,fontsize=9)
fig.tight_layout(rect=[0,.075,1,1]);fig.savefig(OUT/'CeSR_v0_13_Benchmark_Comparison.png',dpi=180);plt.close(fig)

# Embedded TrueType fonts make the deliverable portable and readable.
fontdir=Path('/usr/share/fonts/truetype/dejavu')
pdfmetrics.registerFont(TTFont('ReportSans',str(fontdir/'DejaVuSans.ttf')))
pdfmetrics.registerFont(TTFont('ReportSansBold',str(fontdir/'DejaVuSans-Bold.ttf')))
pdfmetrics.registerFontFamily('ReportSans',normal='ReportSans',bold='ReportSansBold',italic='ReportSans',boldItalic='ReportSansBold')
styles=getSampleStyleSheet()
for name,size,leading,color in [('BodyV',9.1,13.3,INK),('SmallV',7.5,10.5,GRAY),('TitleV',27,33,INK),('H1V',17,22,INK),('H2V',11,15,TEAL),('CellV',7.2,10,INK),('HeadV',7.2,10,'#FFFFFF')]:
 styles.add(ParagraphStyle(name,fontName='ReportSansBold' if name in ('TitleV','H1V','H2V','HeadV') else 'ReportSans',fontSize=size,leading=leading,textColor=colors.HexColor(color),spaceAfter=8 if name not in ('CellV','HeadV') else 0,keepWithNext=name in ('H1V','H2V')))
story=[]
def P(s,style='BodyV'):story.append(Paragraph(s,styles[style]))
def H(s):P(s,'H1V')
def H2(s):P(s,'H2V')
def page():story.append(PageBreak())
def T(headers,rows,widths):
 data=[[Paragraph(escape(str(x)),styles['HeadV']) for x in headers]]+[[Paragraph(escape(str(x)),styles['CellV']) for x in row] for row in rows]
 t=Table(data,colWidths=[w*inch for w in widths],repeatRows=1,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(INK)),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#EFF5F7'),colors.white])]))
 story.extend([t,Spacer(1,9)])
def picture(name,width=7.05):
 from PIL import Image as PI
 f=OUT/name
 if f.exists():
  with PI.open(f) as im:w,h=im.size
  story.extend([Image(str(f),width=width*inch,height=width*inch*h/w),Spacer(1,8)])
def footer(c,d):
 c.saveState();c.setStrokeColor(colors.HexColor('#D4DFE4'));c.line(40,36,572,36)
 c.setFont('ReportSans',7);c.setFillColor(colors.HexColor(GRAY));c.drawString(40,24,'CeSR v0.13 | Nested selection and frozen evaluation | 17 November 2026');c.drawRightString(572,24,str(d.page));c.restoreState()

P('CeSR v0.13','TitleV');P('Improvement and frozen<br/>validation report','TitleV')
P('Nested model-family selection • Stronger signal methods • Independent public tests','H2V')
P('17 NOVEMBER 2026  /  PRIMARY SEED 42','SmallV')
H2('Acceptance decision')
P(f"The accuracy/RMSE-configured selector met or exceeded the strongest matching published point result on <b>{summary['fresh_published_targets_met']}/7 new datasets</b>: {summary['fresh_classification_targets_met']}/5 classification and {summary['fresh_regression_targets_met']}/2 regression. The strict requirement to reach every fresh published target is <b>{'met on these seven observed partitions' if summary['strict_fresh_acceptance_met'] else 'not met'}</b>. A finite benchmark does not guarantee the strongest future model.")
means=summary['fresh_classification_mean_accuracy'];P(f"Mean accuracy across the five new classification datasets: v0.11 {pct(means['v11'])}, v0.12 {pct(means['v12'])}, v0.13 <b>{pct(means['v13'])}</b>. Each dataset receives equal weight. The eleven previous datasets are reported separately as development comparisons.")
T(['Question','Measured answer'],[
 ['Did it improve against the retained original classifier?',str(summary['fresh_classification_vs_v11']['wins'])+' wins / '+str(summary['fresh_classification_vs_v11']['ties'])+' ties / '+str(summary['fresh_classification_vs_v11']['losses'])+' losses on five new tasks.'],
 ['How was selection changed?','Three complete procedures are evaluated in outer folds. Inner folds choose family representatives, fit calibration, and learn ensemble weights.'],
 ['What evidence was executed?',f"{summary['completed_new_searches']} new searches: 19 fresh dataset/version runs and 11 development retests. v0.13 alone executed {summary['new_v13_candidate_fit_calls']:,} candidate fit calls, including final members."],
 ['What does matching a paper mean?','A numerical point-score target on the same official data partition. It is not statistical equivalence, a matched compute budget, or global optimality.']],[2.1,5.05])
P('This report is generated from frozen selected-model artifacts and saved per-row predictions. The new tests never select a seed, candidate family, ensemble weight, or stopping rule. Historical v0.12 reports remain in the package.','SmallV')

page();H('1. What changed in the selector')
P('The earlier audit showed that enlarging the candidate pool could improve its hindsight ceiling while worsening the chosen model. This revision addresses the selection procedure, not only the roster.')
T(['Stage','Training-only operation','Validation boundary'],[
 ['Outer split','Hold out a validation fold.','No outer label enters family choice, calibration, or weight fitting.'],
 ['Inner predictions','Cross-fit each candidate on the remaining rows.','Transforms, scaling and target scaling fit inside each estimator call.'],
 ['Family representatives','Choose one candidate per declared modeling family.','Extra parameter variants do not receive extra ensemble votes.'],
 ['Three procedures','Best individual; performance-weighted family ensemble; regularized nonnegative family ensemble.','Inner predictions alone set representatives and weights.'],
 ['Outer assessment','Score every complete procedure on its outer holdout.','The selected procedure may differ from the strongest single base model.'],
 ['Final freeze','Learn final parameters from training OOF evidence and refit required members.','Independent official TEST data are opened only after all registered choices are sealed.']],[1.1,2.9,3.15])
P('The performance-weighted classifier uses a fourth-power accuracy weight with explicit shrinkage toward equal family weights. The stacked alternative uses a simplex-constrained, regularized loss fit. Regression uses the corresponding training-only prediction combinations. These are CeSR adaptations informed by heterogeneous-ensemble and Super Learner ideas, not exact reproductions or transfers of their theoretical guarantees. [1, 2]')
P('Supervised logistic calibration is fitted to inner out-of-fold margin/probability evidence. Raw margins are never renamed probabilities. Calibration and weighting share inner training rows, so their fitted loss is optimistic; the outer holdout evaluates the complete procedure. Outer scores still select among three procedures and therefore remain selection data, not the final unbiased performance claim.','SmallV')

page();H('2. Stronger candidate coverage and numerical fixes')
T(['Classification family','Configurations'],[
 ['Convolution','MiniROCKET (~10k features), MultiROCKET (~50k features).'],
 ['Dictionary','WEASEL2, up to 30k features.'],
 ['Local shape','Random dilated shapelets (up to 2,000); sampled shapelet transform (2,000 samples / up to 256 retained) with 64 rotation trees.'],
 ['Intervals','DrCIF with 64 trees and native multiple representations.'],
 ['Global kernels','Raw and differenced RBF SVMs, C=1 or 10; one family representative.'],
 ['Linear, forests, distances','Raw/FFT logistic,256-tree ExtraTrees, constrained DTW1NN and Euclidean3NN; plus a prior baseline.']],[1.5,5.65])
P('Regression has 13 candidates: mean/ridge baselines, target-scaled raw/summary/spectrum SVRs, ExtraTrees, genuine ROCKET/MiniROCKET/MultiROCKET,100-tree DrCIF, and raw/summary Rotation Forest. Convolution methods request 10,000 kernels. The richer summary/rotation pipeline is a distinct method and is not mislabeled FreshPRINCE. Exact parameters and pinned implementations are retained. [3–5]')
H2('Two concrete pre-freeze fixes')
P('The installed RDST sampler could leave entirely infinite, uninitialized shapelets when exhausting a small training sample. The adapter now removes only those sentinels, records retained/removed counts, and rejects other invalid transforms. On a valid nonexhausted sample its margins exactly matched the native implementation. This is a numerical correctness fix, not a performance-based selection.')
P('The catch24 regression summaries now explicitly support 20-point signals, retaining the same 60-column schema. Undefined extracted features are handled by an explicit training-fitted imputer. Native pycatch22 is pinned to 0.6.0 because later feature-definition changes would alter reproducibility.')
P('These are fixed computational budgets, not every publication’s full budget. No Torch-dependent Hydra or deep neural family is claimed. The finite roster has no hard wall-time or memory deadline.','SmallV')
P('This is a comparison of complete systems. The v0.12 signal roster had 41 classification and 26 regression specifications; v0.13 uses 17 and 13. It adds stronger families while dropping some earlier representations, including the autocorrelation-logistic pipeline selected by both incumbents on Sony. The experiment therefore cannot isolate the effect of nesting, calibration, portfolio coverage or increased fitting effort.','SmallV')

page();H('3. Fresh study design and source identity')
P('The seven datasets were selected mechanically before new outcome inspection: publication coverage, declared size/length limits, prior-use exclusion, domain categories, and a fixed name-hash rule for classification. They are new to the recorded evaluation workflow, not secret or globally unseen data.')
T(['Dataset','Task','Train','Test','Length'],[[d['name'],d['task'],d['n_train'],d['n_test'],d['n_features']] for d in fresh_plan['datasets']],[2.5,1.25,1.05,1.05,1.05])
P('All 14 new TRAIN/TEST files were obtained from the exact publication-linked original archives with file/ZIP provenance. The classifier target is the strongest official resample0 accuracy among 40 methods from Bake Off Redux 2024. Regression uses the lowest matching first-split RMSE among 21 archived 2024 methods. No 30-resample average is compared with a single CeSR split. [3, 4, 6, 7]')
P('Every new run uses seed 42 and five validation folds with one repeat. v0.13 evaluates complete selection procedures in those outer folds and additionally uses three inner folds. The original v0.11 and v0.12 classifiers were rerun on the same fresh inputs; regression compares v0.12 and v0.13. This is equal labeled data, not equal computational effort. Accuracy is explicitly selected for classification and RMSE for regression.')
P('The shipped automatic objective can choose balanced accuracy for imbalanced training labels. These headline results validate the accuracy-configured procedure, not every automatic-objective choice. Grouped/chronological modes have implementation checks but are not prospectively validated by these archive splits.','SmallV')

page();H('4. New classification results')
P('Higher accuracy is better. Values are the single prespecified seed 42 result; no favorable seed or test-best candidate is substituted.')
T(['Dataset','v0.11','v0.12','v0.13','Published best','Target met'],table_rows('fresh','classification'),[2.0,.82,.82,.82,1.0,.7])
T(['Dataset','Chosen procedure','Final model / members','Outer CV','Test'],[[r.dataset,nice(r.procedure),nice(r.selected) if r.procedure=='single_selected' else ', '.join(evaluations['fresh',r.dataset,'v13']['final_members']),pct(r.cv_metric_value),pct(r.test_value)] for _,r in primary[primary.task=='classification'].iterrows()],[1.55,1.2,2.6,.8,.8])
P('The outer CV column evaluates a model-selection procedure fitted on smaller training partitions. Its difference from the final test score can reflect selection optimism, sampling variation or a training/test relationship that those folds do not represent. It does not by itself identify the cause.')

page();H('5. New regression results')
P('Lower RMSE is better. Values retain the original distributed target units. The two tasks have different scales; raw RMSE values must not be averaged across them.')
T(['Dataset','v0.11','v0.12 RMSE','v0.13 RMSE','Paper RMSE','Target met'],table_rows('fresh','regression'),[1.95,.55,1.15,1.15,1.15,.65])
rows=[]
for _,r in primary[primary.task=='regression'].iterrows():
 e=evaluations['fresh',r.dataset,'v13'];rows.append([r.dataset,nice(r.procedure),num(e['metrics']['mae']),f"{e['metrics']['r2']:.4f}",f'{r.test_value/r.published_value:.3f}x',r.published_models])
T(['Dataset','Procedure','MAE','R-squared','RMSE / paper','Paper method'],rows,[1.7,1.2,.85,.85,1.05,1.05])
T(['Dataset','RMSE change vs v0.12','Paired 95% interval'],[
 [r['dataset'],num(r['rmse_difference']),f"[{num(r['paired_bootstrap_95'][0])}, {num(r['paired_bootstrap_95'][1])}]"]
 for r in stats['regression_pairs']],[2.45,2.15,2.45])
P('Negative RMSE change favors v0.13. Intervals use the prespecified 5,000 paired row bootstrap resamples; they are descriptive rather than publication-equivalence tests.','SmallV')
picture('v13_regression_comparison.png')
P('Paired uncertainty compares the saved v0.13 and v0.12 predictions on identical test rows. Those intervals condition on the fitted models and do not incorporate unknown subject dependence or alternative training samples. No paired equivalence test is possible against a published headline score without aligned predictions.','SmallV')

page();H('6. New regression error structure')
reg_error_rows=[]
for entry in fresh_error_audit['datasets']:
 if entry['task']!='regression':continue
 r=entry['regression_error_summary']
 reg_error_rows.append([entry['dataset'],num(r['mean_signed_error']),f"{r['top_10pct_rows_count']} rows / {pct(r['top_10pct_rows_share_squared_error'])}",f"{r['test_targets_outside_training_range']} / {entry['test_rows']}"])
T(['Dataset','Mean signed error','Worst 10% / squared-error share','Targets outside TRAIN range'],reg_error_rows,[2.0,1.4,1.95,1.7])
P('Signed error is prediction minus observed target. A large squared-error share in a few rows means that RMSE is sensitive to those individual failures. The rightmost column flags extrapolation in target space; it does not identify the reason for each residual.')
picture('v13_regression_residuals.png')
P('Each plotted prediction comes from the same frozen selected model used in the headline table. The small NaturalGasPricesSentiment test set has only 28 rows, so its residual pattern and conditional interval provide limited evidence about future data.','SmallV')

page();H('7. New classification error structure')
rows=[]
for _,r in primary[primary.task=='classification'].iterrows():
 e=evaluations['fresh',r.dataset,'v13'];m=e['metrics'];cr=m.get('classification_report',{})
 labels=m.get('labels',[])
 for lab in sorted(labels,key=lambda x:cr.get(str(x),{}).get('recall',1))[:2]:
  a=cr.get(str(lab),{})
  if a:rows.append([r.dataset,str(lab),int(a['support']),pct(a['recall']),pct(a['precision'])])
T(['Dataset','Lowest-recall class','Test support','Recall','Precision'],rows,[2.1,1.25,1.15,1.15,1.15])
P('Up to two lowest-recall classes are shown per dataset, even when every class is predicted well. These are post-test diagnostics. Class-level patterns and confusion matrices are retained in full; they do not retroactively change thresholds, members or weights.')
picture('v13_accuracy_comparison.png')

page();H('8. Uncertainty and the strict acceptance target')
P('Before any fresh scoring, the analysis registered one joint family of ten two-sided exact McNemar comparisons: v0.13 versus v0.11 and v0.13 versus v0.12 on each of five classification tasks. Holm correction controls this specified family under the paired-row assumptions. Balanced accuracy and class slices are secondary diagnostics. Regression paired bootstrap intervals are descriptive.')
pair_map={(r['dataset'],r['baseline']):r for r in stats['classification_pairs']}
paired_rows=[]
for d in fresh_plan['datasets']:
 if d['task']!='classification':continue
 cells=[d['name']]
 for baseline in ['v11','v12']:
  r=pair_map[d['name'],baseline]
  cells.append(f"{100*r['accuracy_difference']:+.2f} pp; p={r['mcnemar_holm_p']:.3g}")
 paired_rows.append(cells)
T(['Dataset','v0.13 minus v0.11 / Holm p','v0.13 minus v0.12 / Holm p'],paired_rows,[2.0,2.55,2.55])
inference=OUT/'paired_classification_inference.csv'
if inference.exists():
 data=pd.read_csv(inference);P('Positive accuracy changes favor v0.13. The table reports percentage-point changes and the joint Holm-adjusted p-values; p <=0.05 is the prespecified classification decision. The complete unadjusted values and conditional intervals are in paired_classification_inference.csv. The independently verified figure below preserves each comparison’s direction.','SmallV')
picture('v13_paired_classification.png')
P('The strict empirical requirement is to meet the strongest published point score on every one of the seven new partitions. Its observed status is <b>'+('met' if summary['strict_fresh_acceptance_met'] else 'not met')+'</b>. This requirement is distinct from an average improvement over a previous CeSR version and from a statistical claim about future performance.')
P('The publication-best target is itself a hindsight maximum/minimum across methods. Matching it does not prove population equivalence; missing it does not isolate whether candidate coverage, random variation, budget, implementation or selection caused the gap. Small test sets, missing group identifiers and the public nature of these archives limit generalization.','SmallV')

page();H('9. What the fresh errors say about model choice')
H2('WindTurbinePower: coherent training and test evidence')
P('Every outer fold chose catch24/summary ExtraTrees as its strongest inner-selected individual. The final stacked ensemble placed 44.14% weight on that method, 33.76% on catch24/summary Rotation Forest, 10.74% on MiniROCKET, 8.19% on DrCIF and 3.17% on summary SVR. Outer RMSE was 40.2428 and final test RMSE was 41.0487. It reduced absolute error on 193 of 256 test rows and lowered RMSE 47.27% versus v0.12. The selected combination is supported by both the training evidence and this observed test result.')
H2('Sony: one-case procedure margin, changed final choice')
P('The single-model selection procedure scored 25/27 outer validation cases correctly, compared with 24/27 for either ensemble procedure. Its inner-fold individual choices were DrCIF three times, FFT logistic once and raw logistic once; the final all-training OOF choice became the differenced SVM. On the test set, v0.13 corrected 77 incumbent errors but introduced 127 errors on previously correct rows. Class 1 gained 17 correct predictions, while class 2 lost 67; class 2 recall fell from 88.61% to 77.21%. The paired decline survived the joint Holm correction.')
P('The earlier autocorrelation-logistic representation was also absent from the v0.13 roster. This is a concrete coverage loss. Small-sample selection instability and changed model coverage are plausible contributors, but the study does not identify their separate causal effects. No unscored ensemble or missing candidate is presumed to solve the test failure.')
H2('Accuracy alone misses other tradeoffs')
P('ECGFiveDays remained perfect for all three versions, but v0.13 log loss worsened from 0.0482 to 0.1439 and binary Brier score from 0.00395 to 0.02084. Correct labels therefore did not imply improved probability quality. NaturalGasPricesSentiment lowered RMSE only 0.36%, while MAE rose 6.01% and absolute error worsened on 16 of 28 rows. Its RMSE-change interval crosses zero.')
P('SwedishLeaf finished two correct cases below the publication target and one below v0.12. CricketX gained nine correct cases versus both incumbents but remained ten below its published target. Meat matched v0.12 with four test errors. The gains in these classification tasks did not survive the prespecified joint correction. These observations support an experimental classification release and a strong, dataset-specific Wind regression gain.','SmallV')
P('Two SwedishLeaf test rows exactly match training features and labels. Both are correct under every engine. On the remaining 623 rows, accuracy is 96.9502% for v0.11, 97.7528% for v0.12 and 97.5923% for v0.13; ordering is unchanged. All official rows remain in the registered comparisons.','SmallV')

page();H('10. Development retests: earlier classification tasks')
P('All eight test outcomes below were inspected in the previous release. They are development evidence, even though the new model still trains only on official TRAIN data. The old versions used five folds repeated twice; v0.13 uses nested five-by-three validation with one outer repeat. These are not equal-compute ablations.')
T(['Dataset','v0.11','v0.12','v0.13','Published best','Target met'],table_rows('development','classification'),[2.0,.82,.82,.82,1.0,.7])
dm=summary['development_classification_mean_accuracy']
P(f"Mean development accuracy is {pct(dm['v13'])} for v0.13, {pct(dm['v11'])} for v0.11 and {pct(dm['v12'])} for v0.12. The gain is {100*(dm['v13']-dm['v11']):.4f} percentage points over the original classifier and {100*(dm['v13']-dm['v12']):.4f} points over v0.12. These means are not pooled with the new tests.")
H2('Recovered cases and unresolved failures')
P('Wine rises from 66.67% in v0.12 to 88.89%, correcting 12 errors without creating another. Beef remains at 76.67%, below the original v0.11 result of 90%; it introduces four errors on originally correct cases. Coffee and Trace retain perfect results.')
P('Earthquakes misses all 35 positive test cases: accuracy is 74.82%, balanced accuracy 50%, and positive recall 0%. Its 81.99% validation accuracy and 74.82% test accuracy exactly follow the majority-class proportions. Herring detects only 4 of 26 minority examples (15.38% recall), despite 62.5% overall accuracy. These accuracy-configured results cannot be treated as evidence of adequate minority detection.')
P('Ham improves to 73.33%, but its procedure CV score is 90.83%, a 17.49-point gap. Class-one prevalence changes only from 47.71% to 48.57%, so a large prevalence shift does not explain that observed gap. Its cause remains unresolved.')
P('No v0.13 pool-wide test oracle was fitted in this study. The earlier v0.12 oracle cannot be relabeled as a v0.13 selection-regret estimate. Comparisons here concern the frozen selected predictions and the original published targets.','SmallV')

page();H('11. Development retests: earlier regression tasks')
T(['Dataset','v0.11','v0.12 RMSE','v0.13 RMSE','Paper RMSE','Target met'],table_rows('development','regression'),[1.95,.55,1.15,1.15,1.15,.65])
rows=[]
for _,r in dev13[dev13.task=='regression'].iterrows():
 e=evaluations['development',r.dataset,'v13'];rows.append([r.dataset,nice(r.procedure),num(e['metrics']['mae']),f"{e['metrics']['r2']:.4f}",e['test_feature_rows_matching_training'],', '.join(e['final_members'])])
T(['Dataset','Procedure','MAE','R-squared','Overlap rows','Final members'],rows,[1.3,1.1,.8,.8,.8,2.3])
H2('The gains and the remaining error tail')
P('FloodModeling1 lowers RMSE 67.44% versus v0.12 and 34.71% versus its published point. Its final stack assigns 79.40% weight to ROCKET, with the remaining weight spread across four other families. This is a development improvement on an already examined partition.')
P('FloodModeling2 lowers RMSE 32.78% versus v0.12 but remains 62.61% above publication. The worst 21 of 201 rows account for 99.13% of squared error. The 15 targets above the dominant 0.23 value have RMSE 0.01318 and mean residual -0.00678. One target lies above the training range. The old/new residual correlation is 0.9656, so much of the difficult error pattern persists across versions.')
P('The official Covid3Month split previously contained two test rows matching training features and targets. Official rows are retained for the publication comparison, and the new development audit separately checks overlap sensitivity. Exact patterns are not proof of repeated subjects. The two FloodModeling tasks are related, not independent application domains.')
P('Covid3Month improves RMSE only 0.36% versus v0.12. Its descriptive paired RMSE-change interval is [-0.006293, +0.004963], spanning zero. The same frozen model on the 59 nonmatching test rows has RMSE 0.045310, MAE 0.032975 and R-squared -0.024831. That sensitivity subset is not a matched comparison with the 61-row published score.','SmallV')
P('Development residual and per-class findings are in reports/v13_development_runs/development_error_analysis.json and companion outputs. They diagnose this frozen result without training a test-selected replacement. Any change designed after these outcomes needs another independent evaluation suite.')

page();H('12. Verification, resources and reproducibility')
P('The full default implementation suite passed 129 tests, with three optional slow/vendor tests deselected. Separate synthetic checks verify the independent statistical analysis. Candidate adapters, nested group/chronological isolation, failure exclusion, serialization, probability class order and actual CLI train/freeze/evaluate behavior are covered. Native Windows execution and a complete manual browser audit were not performed.')
P('Each selected model, search report and OOF prediction file is hashed in a complete study seal. Test authorization binds that seal, the study plan, engine snapshots and prospective analysis/source files. Evaluation validates the bound study before reading a TEST file, including when a subset of datasets is requested. Source/dependency changes invalidate the frozen identity.')
T(['New study scope','Searches','Candidate failures'],[
 ['Seven fresh datasets',19,int(frame[frame.phase=='fresh'].candidate_failures.sum())],
 ['Eleven development retests',11,int(dev13.candidate_failures.sum())]],[3.5,1.4,1.8])
rows=[]
for _,r in primary.iterrows():rows.append([r.dataset,f'{r.train_seconds/60:.2f} min',len(evaluations['fresh',r.dataset,'v13']['final_members']),r.candidate_failures])
T(['Fresh v0.13 dataset','Training wall time','Final members','Candidate failures'],rows,[2.5,1.7,1.5,1.2])
P('Wall times are descriptive on a shared host with concurrent jobs and one numerical thread per candidate. First-use compilation and different candidate/nesting budgets prevent a controlled speed comparison against either older releases or publication hardware. Warnings are audited separately from exceptions; finite outputs and zero candidate failures are not convergence certificates.','SmallV')
P('Candidate fit calls count top-level estimator fitting, including inner/outer validation and final refits. They exclude supervised calibration, ensemble-weight optimization, and estimator-internal trees, kernels and ridge-CV operations. Summed job wall time is neither experiment elapsed time nor CPU time.','SmallV')
P('Install with <font name="ReportSansBold">python -m pip install -e ".[blind_signal,analysis]"</font>. The default CLI engine is nested; <font name="ReportSansBold">--engine v12</font> retains flat selection, and <font name="ReportSansBold">blind-legacy</font> retains the original classifier. Exact benchmark commands, frozen plans and environment records are included.')

page();H('13. What the evidence permits')
P('Version 0.13 is a concrete methodological change: model-family diversity, training-OOF calibration, and nested assessment of individual versus ensemble selection. Its usefulness is the measured frozen result, not a claim that nested CV or a larger model roster guarantees an optimum.')
P('When a published target remains unmet, inspect whether the strongest applicable method is represented at a comparable budget and whether training-only procedure choice is stable. Those are separate research questions. Do not choose a seed, tune a threshold, or change ensemble weights on this report’s test outcomes and continue describing the same tests as fresh.')
T(['Supported conclusion','Boundary'],[
 ['Recorded accuracy/RMSE results','Same official labeled files and partitions; supplied code and frozen predictions.'],
 ['Implementation integrity','Tested failure accounting, split isolation, serialization, source identity and CLI boundary checks.'],
 ['Other objectives','Automatic balanced accuracy, minimum recall or error costs need their own declared evaluation.'],
 ['Other data structures','Categorical predictors and multivariate/unequal-length signals are outside this signal path.'],
 ['Operational use','Archive scores do not establish prospective forecasting, clinical use, site/subject independence, or hard compute limits.'],
 ['Best possible model','A bounded portfolio and finite labeled sample cannot prove the globally strongest future predictor.']],[2.1,5.0])

page();H('References and artifact map')
refs=[
 ('1','Large, Lines and Bagnall (2019). A probabilistic classifier ensemble weighting scheme based on cross-validated accuracy estimates.','https://doi.org/10.1007/s10618-019-00638-y'),
 ('2','van der Laan, Polley and Hubbard (2007). Super Learner.','https://doi.org/10.2202/1544-6115.1309'),
 ('3','Middlehurst, Schafer and Bagnall (2024). Bake off redux: a review and experimental evaluation of recent time series classification algorithms.','https://doi.org/10.1007/s10618-024-01022-1'),
 ('4','Guijo-Rubio et al. (2024). Unsupervised feature based algorithms for time series extrinsic regression.','https://doi.org/10.1007/s10618-024-01027-w'),
 ('5','Pinned aeon 1.6.0 and sktime 0.39.0 implementations; exact primary references/configurations are recorded with the candidate modules.','https://www.aeon-toolkit.org/'),
 ('6','Exact original TSML Extended Time Series Extrinsic Regression Archive 2024, version 1.','https://doi.org/10.5281/zenodo.11236865'),
 ('7','UCR Time Series Classification Archive 2018, original archive release used for exact classification file provenance.','https://doi.org/10.5281/zenodo.11198697')]
for i,title,url in refs:P(f'<b>[{i}]</b> {escape(title)}<br/><link href="{url}" color="{TEAL}">{escape(url)}</link>')
T(['Path','Contents'],[
 ['paretosignal/robust_search.py','Nested procedures, calibration, family selection, weights and final estimators.'],
 ['paretosignal/strong_classification.py; strong_regression.py','Fixed strong candidate portfolios and numerical/input guards.'],
 ['reports/v13_fresh/','19 fresh runs, seven-dataset plan, published sources, hashes, seals and per-row predictions.'],
 ['reports/v13_development_runs/','11 explicitly exposed-data retests and independent development audit.'],
 ['reports/v13_analysis/','This report, primary CSVs, independent statistical verification and plots.'],
 ['README_CESR_V0_13.md','Installation, supported data, objectives, CLI/UI workflows and evidence boundary.']],[2.55,4.55])
pdf=OUT/'CeSR_v0_13_Improvement_and_Frozen_Validation.pdf'
SimpleDocTemplate(str(pdf),pagesize=(612,792),leftMargin=40,rightMargin=40,topMargin=42,bottomMargin=49,
 title='CeSR v0.13: Improvement and frozen validation',author='CeSR research project').build(story,onFirstPage=footer,onLaterPages=footer)
print(json.dumps({'report':str(pdf),'findings':summary},indent=2))
