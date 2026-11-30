"""Build the measured v0.12 report from complete, frozen benchmark artifacts."""
from pathlib import Path
import json,sys,math,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import inch
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/v12_analysis';OUT.mkdir(parents=True,exist_ok=True)
CROOT=ROOT/'reports/v12_benchmark';RROOT=ROOT/'reports/v12_regression'
NAMES=['ItalyPowerDemand','Earthquakes','Coffee','Trace','Ham','Herring','Beef','Wine']
RNAMES=['FloodModeling1','FloodModeling2','Covid3Month']
SEEDS=[42,137,271]
BLUE='#22577A';TEAL='#138A86';RED='#B84C3A';INK='#162B3B';GRAY='#647585';GOLD='#BD8C25'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,'xtick.color':GRAY,'ytick.color':GRAY,'axes.edgecolor':'#D2DCE3','savefig.facecolor':'white','figure.facecolor':'white'})
def load(p):return json.loads(Path(p).read_text())
def source(name):
 p=OUT/'sources'/name
 if not p.exists():p=ROOT.parent/'research'/name
 return load(p)
def pct(x,d=2):return f'{100*x:.{d}f}%'
def fmt(x):return f'{x:.6g}'
def nice(s):
 known={'minirocket_ridge':'MiniROCKET + ridge','multirocket_ridge':'MultiROCKET + ridge','minirocket_ridge_regressor':'MiniROCKET + ridge','vote_shape':'Fixed shape vote','vote_views':'Fixed view vote','raw_svm':'Raw RBF SVM (C=1)','raw_svm_c10':'Raw RBF SVM (C=10)','raw_svm_c100':'Raw RBF SVM (C=100)','dtw_1nn_window01':'DTW 1-NN (10% window)','dummy_most_frequent':'Majority baseline'}
 return known.get(s,s.replace('_',' '))
def short_models(xs):return ', '.join(xs) if len(xs)<=3 else f'{len(xs)} methods tied'
CS=source('published_sources_v12.json');RS=source('published_regression_sources_v12.json')
SC={d['name']:d for d in CS['datasets']};SR={d['name']:d for d in RS['datasets']}
C={};R={}
for n in NAMES:
 for seed in SEEDS:
  for v in ['v11','v12']:
   p=CROOT/n/f'seed_{seed}'/v/'evaluation.json'
   if not p.exists():raise RuntimeError(f'Incomplete prescribed study: {p}')
   C[n,seed,v]=load(p)
for n in RNAMES:
 for seed in SEEDS:
  p=RROOT/n/f'seed_{seed}'/'evaluation.json'
  if not p.exists():raise RuntimeError(f'Incomplete prescribed study: {p}')
  R[n,seed]=load(p)
EA=load(OUT/'error_analysis.json')
if EA['status']!='COMPLETE':raise RuntimeError('The supplementary error audit is incomplete')
ER={e['dataset']:e for e in EA['regression']}
WARN=EA['training_warning_audit']
fresh=[n for n in NAMES if SC[n]['role']=='fresh_for_v12']
class_rows=[]
for n in NAMES:
 a=C[n,42,'v12'];b=C[n,42,'v11'];p=a['policies']['accuracy'];m=p['metrics'];q=SC[n]
 tr=load(CROOT/n/'seed_42/v12/search.json');counts=list(tr['classes'].values());ap='balanced_accuracy' if max(counts)/min(counts)>=1.5 else 'accuracy';auto=a['policies'][ap]
 class_rows.append({'dataset':n,'role':q['role'],'train_n':a['train_rows'],'test_n':a['test_rows'],'selected':p['candidate'],
  'v11_accuracy':b['policies']['accuracy']['metrics']['accuracy'],'v12_accuracy':m['accuracy'],'v12_balanced_accuracy':m['balanced_accuracy'],
  'published_accuracy':q['published_primary_accuracy'],'published_models':short_models(q['published_primary_models']),
  'published_methods_matched_or_beaten':sum(m['accuracy'] >= v-1e-12 for v in q['published_bakeoff2024_accuracies'].values()),
  'published_method_count':len(q['published_bakeoff2024_accuracies']),
  'delta_v11_pp':100*(m['accuracy']-b['policies']['accuracy']['metrics']['accuracy']),
  'gap_published_pp':100*(m['accuracy']-q['published_primary_accuracy']),'internal_best_accuracy':p['test_oracle_score'],
  'selection_regret_pp':100*p['selection_regret'],'internal_best_candidate':p['test_oracle_candidate'],'test_rank':p['test_rank_min'],
  'default_objective':ap,'default_selected':auto['candidate'],'default_accuracy':auto['metrics']['accuracy'],'default_balanced_accuracy':auto['metrics']['balanced_accuracy'],
  'cv_selected_accuracy':next(x['mean_accuracy'] for x in tr['ranking'] if x['candidate']==p['candidate']),
  'train_seconds':a['train_wall_seconds'],'auc':m.get('roc_auc'), 'ci_low':m['accuracy_wilson_95'][0],'ci_high':m['accuracy_wilson_95'][1]})
cf=pd.DataFrame(class_rows);cf.to_csv(OUT/'classification_primary_results.csv',index=False)
reg_rows=[]
for n in RNAMES:
 e=R[n,42];s=e['selected_metrics'];q=SR[n]
 reg_rows.append({'dataset':n,'train_n':e['train_rows'],'test_n':e['test_rows'],'selected':e['selected'],'rmse':s['rmse'],'mae':s['mae'],'r2':s['r2'],
  'published_rmse':q['published_primary_rmse'],'published_models':short_models(q['published_primary_models']),
  'published_methods_matched_or_beaten':sum(s['rmse'] <= v+1e-12 for v in q['published_rmse'].values()),
  'published_method_count':len(q['published_rmse']),
  'rmse_ratio_to_publication':s['rmse']/q['published_primary_rmse'],'internal_best_rmse':e['test_oracle']['rmse'],
  'internal_best_candidate':e['test_oracle']['candidate'],'regret_rmse':e['selection_regret_rmse'],'relative_regret':e['relative_selection_regret'],
  'test_rank':e['test_rank_min'],'train_seconds':e['train_wall_seconds']})
rf=pd.DataFrame(reg_rows);rf.to_csv(OUT/'regression_primary_results.csv',index=False)
combined=[]
for r in class_rows:combined.append({'dataset':r['dataset'],'task':'classification','role':r['role'],'primary_seed':42,'train_n':r['train_n'],'test_n':r['test_n'],'selected':r['selected'],'metric':'accuracy','cv_score':r['cv_selected_accuracy'],'cesr':r['v12_accuracy'],'v11_score':r['v11_accuracy'],'published':r['published_accuracy'],'direction':'higher','published_models':r['published_models'],'meets_published_point_score':r['v12_accuracy']>=r['published_accuracy']-1e-12,'internal_best_candidate':r['internal_best_candidate'],'internal_best_score':r['internal_best_accuracy'],'test_rank':r['test_rank'],'selection_regret':r['selection_regret_pp']/100,'selection_regret_units':'accuracy proportion'})
for r in reg_rows:combined.append({'dataset':r['dataset'],'task':'regression','role':'fresh_public_regression','primary_seed':42,'train_n':r['train_n'],'test_n':r['test_n'],'selected':r['selected'],'metric':'rmse','cv_score':ER[r['dataset']]['cv_rmse'],'cesr':r['rmse'],'v11_score':None,'published':r['published_rmse'],'direction':'lower','published_models':r['published_models'],'meets_published_point_score':r['rmse']<=r['published_rmse']+1e-12,'internal_best_candidate':r['internal_best_candidate'],'internal_best_score':r['internal_best_rmse'],'test_rank':r['test_rank'],'selection_regret':r['regret_rmse'],'selection_regret_units':'target units'})
pd.DataFrame(combined).to_csv(OUT/'CeSR_v0_12_Benchmark_Results.csv',index=False)
# Clear, publication-ready comparisons.
fig,ax=plt.subplots(figsize=(10.2,4.9));yy=np.arange(len(cf))
for i,row in cf.iterrows():
 ax.plot([row.v11_accuracy*100,row.v12_accuracy*100],[i,i],color='#C6D1D8',lw=3,zorder=1)
ax.scatter(cf.v11_accuracy*100,yy,s=45,color=GRAY,label='CeSR v0.11',zorder=3)
ax.scatter(cf.v12_accuracy*100,yy,s=63,color=TEAL,label='CeSR v0.12, frozen accuracy selection',zorder=4)
ax.scatter(cf.published_accuracy*100,yy,marker='D',s=40,color=GOLD,label='Best published 2024 method on this split',zorder=3)
ax.set_yticks(yy,[n+(' *' if n not in fresh else '') for n in cf.dataset]);ax.invert_yaxis();ax.set_xlim(45,102);ax.set_xlabel('Official test accuracy (%)');ax.grid(axis='x',alpha=.18);fig.legend(loc='lower center',bbox_to_anchor=(.57,.03),fontsize=8,frameon=False)
fig.suptitle('Official-split accuracy: expanding the search did not improve the mean',fontweight='bold',x=.51,y=.99)
fig.text(.14,.005,'Primary seed 42. * Previously used development datasets. Published maxima are hindsight comparators.',fontsize=8,color=GRAY)
fig.tight_layout(rect=[0,.17,1,.95]);fig.savefig(OUT/'classification_comparison.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(9.8,4.7));vals=cf.selection_regret_pp.to_numpy();ax.barh(yy,vals,color=[TEAL if v<1e-10 else RED for v in vals],height=.6);ax.set_yticks(yy,cf.dataset);ax.invert_yaxis();ax.set_xlabel('Accuracy lost versus the best tested candidate (percentage points)');ax.set_xlim(0,max(5,max(vals)*1.17));ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True)
for i,v in enumerate(vals):ax.text(v+.12,i,f'{v:.2f}',va='center',fontsize=10)
ax.set_title('Did CeSR choose the right model from its own pool?',fontweight='bold',pad=14)
fig.text(.18,.006,'Test-best candidate is an optimistic diagnostic; the frozen winner is never replaced with it.',fontsize=8,color=GRAY)
fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(OUT/'selection_regret.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(10.5,3.2))
for ax,n in zip(axes,RNAMES):
 e=R[n,42];p=pd.read_csv(RROOT/n/'seed_42/test_predictions.csv.gz');truth=p.truth.to_numpy();guess=p[e['selected']].to_numpy();ax.scatter(truth,guess,s=14,alpha=.6,color=TEAL);lo=min(truth.min(),guess.min());hi=max(truth.max(),guess.max());ax.plot([lo,hi],[lo,hi],color=GRAY,lw=1);ax.set_title(n,fontweight='bold');ax.set_xlabel('Observed target');ax.set_ylabel('Frozen prediction');ax.ticklabel_format(style='sci',scilimits=(-2,3),axis='both');ax.text(.03,.95,f"RMSE {e['selected_metrics']['rmse']:.4g}\nR² {e['selected_metrics']['r2']:.3f}",transform=ax.transAxes,va='top',fontsize=8)
fig.tight_layout();fig.savefig(OUT/'regression_predictions.png',dpi=180);plt.close(fig)
# Measured overview JSON used for independent verification and chat.
f=cf[cf.dataset.isin(fresh)]
summary={'primary_seed':42,'classification_datasets':8,'fresh_classification_datasets':6,'regression_datasets':3,
 'complete_searches':len(C)+len(R),'fresh_classification_wins_v11':int((f.delta_v11_pp>1e-9).sum()),'fresh_classification_ties_v11':int((f.delta_v11_pp.abs()<1e-9).sum()),'fresh_classification_losses_v11':int((f.delta_v11_pp< -1e-9).sum()),
 'fresh_macro_accuracy_v11':float(f.v11_accuracy.mean()),'fresh_macro_accuracy_v12':float(f.v12_accuracy.mean()),
 'fresh_meet_published':int((f.v12_accuracy>=f.published_accuracy-1e-12).sum()),'all_classification_meet_published':int((cf.v12_accuracy>=cf.published_accuracy-1e-12).sum()),
 'fresh_v11_meet_published':int((f.v11_accuracy>=f.published_accuracy-1e-12).sum()),
 'fresh_internal_best':int((f.selection_regret_pp<1e-9).sum()),'all_classification_internal_best':int((cf.selection_regret_pp<1e-9).sum()),
 'fresh_mean_regret_pp':float(f.selection_regret_pp.mean()),'regression_meet_published':int((rf.rmse<=rf.published_rmse+1e-12).sum()),'regression_internal_best':int((rf.relative_regret<1e-9).sum()),
 'audited_candidate_test_evaluations':sum(len(e.get('candidate_metrics',[])) for e in C.values())+sum(len(e.get('candidate_metrics',[])) for e in R.values()),
 'search_failures':sum(len(e['failed_candidates_search']) for e in C.values())+sum(len(e['failed_candidates_search']) for e in R.values()),
 'audit_failures':sum(len(e['failed_candidates_audit']) for e in C.values())+sum(len(e['failed_candidates_audit']) for e in R.values())}
summary['fresh_accuracy_holm_significant_datasets']=[d['dataset'] for d in EA['primary_accuracy_holm_fresh6']['comparisons'] if d['reject_equal_accuracy_at_0_05_after_holm']]
(OUT/'key_findings.json').write_text(json.dumps(summary,indent=2))
# PDF layout.
styles=getSampleStyleSheet()
styles.add(ParagraphStyle('TitleV',fontName='Helvetica-Bold',fontSize=29,leading=33,textColor=colors.HexColor(INK),spaceAfter=14))
styles.add(ParagraphStyle('DeckV',fontName='Helvetica',fontSize=13,leading=19,textColor=colors.HexColor(GRAY),spaceAfter=15))
styles.add(ParagraphStyle('BodyV',fontName='Helvetica',fontSize=9.6,leading=14,textColor=colors.HexColor(INK),spaceAfter=7))
styles.add(ParagraphStyle('SmallV',fontName='Helvetica',fontSize=8,leading=11,textColor=colors.HexColor(GRAY),spaceAfter=6))
styles.add(ParagraphStyle('H1V',fontName='Helvetica-Bold',fontSize=18,leading=22,textColor=colors.HexColor(INK),spaceBefore=3,spaceAfter=12))
styles.add(ParagraphStyle('H2V',fontName='Helvetica-Bold',fontSize=11.5,leading=15,textColor=colors.HexColor(TEAL),spaceBefore=10,spaceAfter=7,keepWithNext=True))
styles.add(ParagraphStyle('CellV',fontName='Helvetica',fontSize=7.9,leading=10.5,textColor=colors.HexColor(INK)))
styles.add(ParagraphStyle('HeadV',fontName='Helvetica-Bold',fontSize=7.9,leading=10.5,textColor=colors.white))
story=[]
def P(t,style='BodyV'):story.append(Paragraph(t,styles[style]))
def H(t):P(t,'H1V')
def H2(t):P(t,'H2V')
def page():story.append(PageBreak())
def table(head,rows,widths=None):
 data=[[Paragraph(escape(str(x)),styles['HeadV']) for x in head]]+[[Paragraph(escape(str(x)),styles['CellV']) for x in row] for row in rows]
 t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(INK)),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F1F6F8'),colors.white]),('LINEBELOW',(0,0),(-1,0),.4,colors.HexColor(TEAL))]))
 story.extend([t,Spacer(1,8)])
def picture(name,width=6.85*inch):
 from PIL import Image as PILImage
 p=OUT/name
 if p.exists():
  with PILImage.open(p) as im:w,h=im.size
  story.extend([Image(str(p),width=width,height=width*h/w),Spacer(1,7)])
def footer(c,doc):
 c.saveState();w,h=doc.pagesize;c.setStrokeColor(colors.HexColor('#D8E1E6'));c.line(42,37,w-42,37);c.setFont('Helvetica',8);c.setFillColor(colors.HexColor(GRAY));c.drawString(42,25,'CeSR v0.12 | Frozen benchmark and error audit | 17 November 2026');c.drawRightString(w-42,25,str(doc.page));c.restoreState()
P('CeSR v0.12','TitleV');P('Frozen benchmark<br/>and model-selection error audit','TitleV');P('Computationally Efficient Signal Regression<br/>Official public data partitions. Frozen training-only decisions. Complete failures and errors.','DeckV')
P('17 NOVEMBER 2026  /  PRIMARY SEED 42  /  STABILITY SEEDS 137, 271','SmallV')
H2('Decision')
P(f"<b>The experimental expansion did not improve classification accuracy overall.</b> On the six datasets unused in the recorded prior project, equal-dataset mean accuracy fell from {pct(summary['fresh_macro_accuracy_v11'])} to {pct(summary['fresh_macro_accuracy_v12'])}. The accuracy-configured policy matched or exceeded the strongest 2024 published point result on <b>{summary['fresh_meet_published']}/6</b>; the regression policy did so on <b>{summary['regression_meet_published']}/3</b> official tasks. The integrity checks and broader capabilities are useful advances, but the goal of reliable strongest-model selection is not met.")
table(['Question','Measured answer'],[
 ['Did accuracy improve over v0.11 on fresh classification tasks?',f"{summary['fresh_classification_wins_v11']} wins, {summary['fresh_classification_ties_v11']} ties, {summary['fresh_classification_losses_v11']} losses; equal-dataset mean {pct(summary['fresh_macro_accuracy_v11'])} to {pct(summary['fresh_macro_accuracy_v12'])}."],
 ['Did it select the best candidate in its own pool?',f"Primary seed: {summary['fresh_internal_best']}/6 fresh classification tasks, {summary['all_classification_internal_best']}/8 classification tasks overall, and {summary['regression_internal_best']}/3 regression tasks."],
 ['How much evidence was executed?',f"{summary['complete_searches']} full searches: 24 v0.11 classifier searches, 24 v0.12 classifier searches, 9 v0.12 regressor searches. Three seeds reuse each official test partition."],
 ['Did scheduled candidates fail to run?',f"{summary['search_failures']} recorded search failures and {summary['audit_failures']} audit failures. See detailed records; unavailable or failed models are never silently scored as zero."]],[2.05*inch,4.8*inch])
P('All CeSR performance figures in this report are computed from the delivered prediction files; published values come from the attributed source tables. The best test candidate and best published per-dataset result are hindsight diagnostic targets, not deployable selection policies. Matching a rounded point score is not statistical equivalence.','SmallV')
page();H('1. Study design and evidence boundary')
P('The classifier search was fixed before test scoring, then evaluated on official UCR partitions. ItalyPowerDemand and Earthquakes are development retests because the previous release had already exposed their results. The six fresh cases were not named in the original uploaded code, reports, or metadata; this means locally unused in the recorded artifact, not secret or globally unseen data.')
rows=[]
for n in NAMES:
 q=SC[n];rows.append([n,'Classification',q['train_n'],q['test_n'],q['length'],'Development' if n not in fresh else 'Fresh locally'])
for n in RNAMES:
 q=SR[n];rows.append([n,'Regression',q['train_n'],q['test_n'],q['length'],'Fresh locally'])
table(['Dataset','Task','Train','Test','Length','Role'],rows,[1.4*inch,.93*inch,.48*inch,.5*inch,.55*inch,1.6*inch])
P('All 16 classification files are byte-for-byte identical to the exact UCR archive linked by the paper (DOI 10.5281/zenodo.11198697). All six regression files likewise match the exact 2024 archive (DOI 10.5281/zenodo.11236865). The verification includes file and numeric hashes, row order, labels and dimensions. FloodModeling2 uses 466/201 observations from that publication; the older 389/167 version is not the comparator.')
H2('Selection and scoring sequence')
P('Each candidate uses five common folds, repeated twice, for each of three fixed seeds. Scaling, imputation, feature transforms and target transforms are fitted inside the training fold. Candidate ranking uses the average metric on pooled out-of-fold predictions within each repeat. The chosen pipeline is refitted on all official training observations and serialized. Test data are opened only after all three seed decisions for that dataset have been frozen. All candidates are also refitted for an audit; their test outcomes never replace the selected model.')
P('The paper classifier comparator is the highest official split (resample 0) accuracy among 40 methods from the 2024 Bake Off Redux archive. The regression comparator is the lowest matching split RMSE among 21 methods from the 2024 TSER study. Their aggregate 30-resample averages are not compared with our fixed-split results. Current reference reruns and the additional 2026 Sensors table are retained separately. [1-5]')
page();H('2. Implemented improvements and integrity checks')
table(['Area','What changed and why'],[
 ['Candidate coverage','Signal classification: 14 old candidates to 39 base candidates and two fixed votes. Adds SVM regularization, class weights, per-window normalization, derivatives, mixed raw/FFT features, neighbors, constrained DTW, and MultiROCKET.'],
 ['Regression','New blind signal regression with 26 candidates and numeric table regression with 22. Ridge, elastic net, target-scaled SVR, robust models, neighbors, forests, boosting, signal views and MiniROCKET are compared using held-out RMSE.'],
 ['Automatic objective','Default classification switches to balanced accuracy when the training class-size ratio is at least 1.5. Accuracy is explicitly retained for publication matching. Regression defaults to RMSE.'],
 ['Split integrity','Shared recorded splits, group-disjoint validation, and explicit expanding chronological validation with a row gap. Chronological repeats are rejected; unsupported combined grouped chronology fails explicitly.'],
 ['Correctness bugs','Unique candidate names prevent refitting a different estimator than the scored winner. A target named class_id is not treated as a leaking identifier. One-dimensional target checks and complete-candidate failure accounting are enforced.'],
 ['Frozen evaluation','File hashes, feature-row hashes, schemas and supplied groups are checked. Reordered/reformatted duplicate rows are detected. Explicit official-split overlap exceptions remain visible.'],
 ['Usable workflow','The default dashboard now uses the same train/freeze/evaluate CLI as the validated path. Its TEST uploader appears only after model freezing. Existing symbolic and competitor workspaces are preserved.']],[1.18*inch,5.67*inch])
P('Verification: 95 unique default tests passed across a full 91-test run and targeted follow-ups. The follow-ups comprised two new boundary/OOF alignment tests and four UI route/gating tests, two of which were already in the full run. The exact tests and validation record are included. Three optional slow/vendor tests were excluded by the project defaults. Native Windows execution and a manual full-browser visual audit were not performed.')
P('The fixed voting candidates reuse aligned member predictions with predetermined membership and equal weights. They do not optimize weights on the same OOF results. ROCKET exposes ridge margins for AUC without inventing probabilities. A conditional OOF utility bootstrap describes selection sensitivity; it is not a calibrated confidence that the chosen model is globally optimal.')
P(f"Completing CV is not a convergence certificate: {WARN['runs_with_captured_convergence_warnings']}/{WARN['completed_training_runs_audited']} training runs emitted {WARN['captured_convergence_warning_total']} captured convergence-warning messages. The detailed log audit attributes warnings to candidates; repeated warning suppression means these counts are a lower bound on emitted fit issues.",'SmallV')
page();H('3. Classification results: primary accuracy objective')
P('Higher is better. Each CeSR result is the frozen seed-42 choice, not the best of three seeds. The publication column is the strongest matching official-split method from the 2024 paper archive; hardware and tuning budgets were not matched. [1, 3]')
table(['Dataset','v0.11','v0.12','Published best','Delta v0.11','Gap to paper'],[[r.dataset,pct(r.v11_accuracy),pct(r.v12_accuracy),pct(r.published_accuracy),f'{r.delta_v11_pp:+.2f} pp',f'{r.gap_published_pp:+.2f} pp'] for _,r in cf.iterrows()],[1.35*inch,.68*inch,.68*inch,1.04*inch,1.02*inch,1.05*inch])
picture('classification_comparison.png')
P(f"On the six fresh datasets, equal-dataset mean accuracy changed from {pct(summary['fresh_macro_accuracy_v11'])} to {pct(summary['fresh_macro_accuracy_v12'])}. This mean gives each dataset one vote and avoids allowing the large ItalyPowerDemand test set to dominate. Fresh task win/tie/loss versus v0.11: {summary['fresh_classification_wins_v11']}/{summary['fresh_classification_ties_v11']}/{summary['fresh_classification_losses_v11']}. These six tasks are a small, deliberately manageable benchmark, not a representative estimate for every signal problem.")
P('The original v0.11 matches the strongest 2024 published point result on 3/6 fresh tasks: Coffee, Trace and Beef. The expanded v0.12 matches it on 2/6: Coffee and Trace. Both v0.12 matches were already achieved by v0.11, and expansion loses the earlier Beef match.','SmallV')
P('Four of the six fresh classification datasets are spectroscopy tasks, one is categorized as an image-outline problem, and one as a sensor problem. They are six datasets, not six independent application domains. Both flood tasks are also related.','SmallV')
page();H('3a. Additional published targets and score precision')
P('The previously used 2026 Sensors paper supplies a newer set of contextual results on six of the chosen tasks. Its Table A2 retains official test partitions but uses a different internal training/validation procedure and rounded scores. These are additional located targets, not the primary controlled-comparability archive. Values within 0.00005 accuracy of a four-decimal paper entry agree at its reported precision. [7]')
extra=[]
for _,r in cf.iterrows():
 q=SC[r.dataset]
 if 'sensors2026_best_accuracy' in q:
  v=q['sensors2026_best_accuracy'];extra.append([r.dataset,pct(r.v12_accuracy),pct(v),short_models(q['sensors2026_best_models']),f'{100*(r.v12_accuracy-v):+.2f} pp'])
table(['Dataset','CeSR accuracy','2026 paper best','Published method','Difference'],extra,[1.38*inch,.9*inch,1.12*inch,2.1*inch,.9*inch])
P('The primary 2024 best-method target remains explicitly reported; a stronger contextual result is not hidden by switching the comparator. No statistical superiority or equivalence is inferred from these rounded point estimates.')
H2('Position relative to all 40 original reference methods')
table(['Dataset','Published point results matched or exceeded','Selected model'],[[r.dataset,f'{int(r.published_methods_matched_or_beaten)}/{int(r.published_method_count)}',nice(r.selected)] for _,r in cf.iterrows()],[1.4*inch,2.6*inch,2.7*inch])
P('These are numerical comparisons to the paper methods on the matching split. They are not 40 paired statistical tests, and they do not account for variability across training samples or independent implementations.','SmallV')
page();H('4. Was the best available model selected?')
P('Selection regret is the best audited test accuracy in the prespecified pool minus the selected model\'s test accuracy. Zero means an empirical tie with the best tested candidate. Positive regret identifies a selection shortfall. The test-best value is itself optimistic because it is chosen after seeing test labels; it remains a diagnostic and is never substituted into deployment.')
picture('selection_regret.png')
table(['Dataset','Frozen selected model','Best audited candidate','Regret'],[[r.dataset,nice(r.selected),nice(r.internal_best_candidate),f'{r.selection_regret_pp:.2f} pp'] for _,r in cf.iterrows()],[1.15*inch,2.12*inch,2.12*inch,.65*inch])
P('A poor test winner can arise from a noisy training ranking even when a better candidate exists. When the best candidate in the whole pool still trails the publication, selection alone cannot close that gap: candidate coverage, implementation, tuning budget, preprocessing or statistical variation must also be considered. The delivered analysis separates these quantities rather than treating every shortfall as the same failure.')
page();H('4a. Where validation rankings break down')
table(['Dataset','Selected CV accuracy','Frozen test accuracy','CV minus test'],[[r.dataset,pct(r.cv_selected_accuracy),pct(r.v12_accuracy),f'{100*(r.cv_selected_accuracy-r.v12_accuracy):+.2f} pp'] for _,r in cf.iterrows()],[1.65*inch,1.65*inch,1.65*inch,1.65*inch])
P('Wine is the most severe validation-to-test discrepancy: the selected derivative SVM scores 97.37% in repeat-pooled CV but only 66.67% on the official test. Ham similarly drops from 89.91% to 67.62%. These observations are compatible with selection optimism, finite-sample variation and an unrepresentative training/test relationship. They do not by themselves establish which mechanism caused the error.')
P('Beef illustrates a different problem. Its selected MultiROCKET candidate scores 80.00% in CV and 76.67% on test, so its own error estimate is not grossly inflated. Yet a derivative-SVM candidate in the same fixed pool scores 100% on the test. With only 30 training cases across five classes, the relative ranking is unreliable even when the selected candidate\'s absolute accuracy estimate looks plausible.')
P('Earthquakes also has a measurable class-prior shift: class 1 represents 58/322 training examples (18.01%) and 35/139 test examples (25.18%). The majority-only accuracy decrease largely follows that change in prevalence. Balanced accuracy exposes the missed class, but selecting a different model with that objective does not guarantee useful minority recall.')
P('The expanded search is therefore explicitly labeled experimental in the dashboard and README. The exact original selector remains available through <font face="Courier">blind-legacy</font>. Neither version is described as a universal winner. No model or selection rule was adjusted after these results were inspected.')
page();H('5. Accuracy, imbalance and class-specific errors')
P('The publication comparison deliberately optimizes raw accuracy. The shipped automatic objective uses balanced accuracy on imbalanced training labels. These are different prespecified policies, not test-driven switches. Balanced accuracy averages recall across classes, giving the minority class equal importance; it does not guarantee that any one class will meet a required recall threshold.')
for n in ['Earthquakes','Herring']:
 e=C[n,42,'v12'];H2(n)
 rows=[]
 for policy in ['accuracy','balanced_accuracy']:
  p=e['policies'][policy];m=p['metrics'];recalls=', '.join(f"{lab}: {pct(m['classification_report'][lab]['recall'],1)}" for lab in m['labels'])
  rows.append([policy,nice(p['candidate']),pct(m['accuracy']),pct(m['balanced_accuracy']),recalls])
 table(['Selection objective','Frozen model','Accuracy','Balanced acc.','Recall by class'],rows,[1.0*inch,1.72*inch,.65*inch,.85*inch,1.85*inch])
 for policy in ['accuracy','balanced_accuracy']:
  p=e['policies'][policy];m=p['metrics'];P(f"{policy.replace('_',' ').title()} confusion matrix (true rows, predicted columns; labels {', '.join(m['labels'])}): {m['confusion_matrix']}. Unpredicted classes: {', '.join(m['unpredicted_classes']) or 'none'}.",'SmallV')
P('Earthquakes is a historical segmented-series benchmark. Its official split and row-level confidence intervals do not validate prospective earthquake prediction. The archive files lack grouping metadata sufficient to verify independent rows. No operational detection claim is made.')
H2('Other class failures')
failrows=[]
for n in NAMES:
 m=C[n,42,'v12']['policies']['accuracy']['metrics']
 for label in m['labels']:
  a=m['classification_report'][label]
  if a['recall']<.7:failrows.append([n,label,int(a['support']),pct(a['recall']),pct(a['precision'])])
if failrows:table(['Dataset','Class','Test support','Recall','Precision'],failrows,[1.4*inch,.6*inch,1.1*inch,1.2*inch,1.2*inch])
else:P('Every observed class had at least 70% recall under the frozen primary policy.')
page();H('6. Regression: official published-model comparisons')
P('Lower RMSE is better; it is computed in the distributed target units without test-fitted scaling. All three datasets use exactly the publication-linked TRAIN/TEST file bytes. The comparator is the best first-split result among all 21 archived methods, not a 30-split average. These tasks concern predicting a continuous outcome from a complete signal window, not validated future forecasting. [2, 4]')
table(['Dataset','Frozen method','CeSR RMSE','Paper RMSE','Paper method','Ratio'],[[r.dataset,nice(r.selected),fmt(r.rmse),fmt(r.published_rmse),r.published_models,f'{r.rmse_ratio_to_publication:.3f}x'] for _,r in rf.iterrows()],[1.13*inch,1.58*inch,.78*inch,.78*inch,1.13*inch,.55*inch])
picture('regression_predictions.png')
table(['Dataset','MAE','R-squared','Best pool RMSE','Selection excess'],[[r.dataset,fmt(r.mae),f'{r.r2:.4f}',fmt(r.internal_best_rmse),f'{100*r.relative_regret:.2f}%'] for _,r in rf.iterrows()],[1.4*inch,1.0*inch,1.0*inch,1.25*inch,1.25*inch])
P('The two flood tasks are related and must not be interpreted as independent domains. Covid3Month is an external dataset name and benchmark task; these computations do not establish clinical validity or prospective deployment. Different target scales make raw RMSE unsuitable for averaging across the three tasks; compare ratios or normalized errors instead.')
cv=ER['Covid3Month']['nonmatching_test_subset_sensitivity']
P(f"<b>Official-split overlap:</b> Covid3Month has one repeated training feature row and two test rows that exactly match training features and targets. The official 61-row partition is retained for the published comparison. Scoring the same frozen model on the remaining 59 rows, without refitting or reselection, gives RMSE {cv['rmse']:.8f} and R-squared {cv['r2']:.5f}. That sensitivity result does not change the qualitative failure, but it is not a matched comparison to the 61-row paper score. Repeated patterns alone do not prove repeated subjects.",'SmallV')
P('Across all archived published point results, CeSR numerically matches or beats '+', '.join(f"{int(r.published_methods_matched_or_beaten)}/{int(r.published_method_count)} methods on {r.dataset}" for _,r in rf.iterrows())+'. This is a point-score comparison, not a count of statistically established wins.','SmallV')
page();H('7. Regression error structure')
for n in RNAMES:
 if n=='Covid3Month':page();H('7a. Regression error structure continued')
 e=R[n,42];s=e['selected_metrics'];H2(n)
 P(f"The selected {escape(nice(e['selected']))} has mean signed error (prediction minus truth) {fmt(s['mean_signed_error'])}, median absolute error {fmt(s['median_absolute_error'])}, 90th-percentile absolute error {fmt(s['p90_absolute_error'])}, and maximum absolute error {fmt(s['max_absolute_error'])}. The best audited candidate is {escape(nice(e['test_oracle']['candidate']))}, with RMSE {fmt(e['test_oracle']['rmse'])}; the frozen selection has {100*e['relative_selection_regret']:.2f}% excess RMSE relative to that empirical best.")
 er=ER[n]
 P(f"The largest {er['top10pct_row_count']} errors (approximately 10% of test rows) contribute {pct(er['top10pct_rows_squared_error_share'])} of squared error. {er['outside_training_target_range_count']}/{er['n']} test targets lie outside the observed training-target range. These are post-test diagnostic slices, not a threshold used in training.",'SmallV')
 slices=er['target_quintile_slices']
 table(['Observed target band','n','RMSE','Mean signed error'],[[f"{fmt(x['target_min'])} to {fmt(x['target_max'])}",x['n'],fmt(x['rmse']),fmt(x['bias_prediction_minus_truth'])] for x in slices],[2.4*inch,.55*inch,1.2*inch,1.7*inch])
 if n=='FloodModeling2':
  mass=er['dominant_target_value_diagnostic']
  P(f"Tied targets collapse the ordinary quintiles: {mass['n']}/{er['n']} test outcomes ({pct(mass['fraction'])}) equal {mass['value']}. The following explicitly separate diagnostic avoids arbitrarily splitting identical target values. The largest errors include a case at the common target; rare-target errors alone do not explain the RMSE.",'SmallV')
  table(['Diagnostic target group','n','RMSE','Signed error','Squared-error share'],[[x['label'],x['n'],fmt(x['rmse']),fmt(x['bias_prediction_minus_truth']),pct(x['squared_error_share'])] for x in mass['slices']],[1.65*inch,.4*inch,1.1*inch,1.25*inch,1.45*inch])
 P('These target-quantile slices were defined for error inspection after evaluation; they do not influence the model or supply an independent validation set.','SmallV')
picture('regression_target_quintiles.png')
page();H('8. Selection stability and runtime')
P('Seeds 137 and 271 repeat the same official training and test partitions with different CV/model randomness. They measure procedural instability. They are not two additional independent tests and no best seed is reported as the primary result.')
rows=[]
for n in NAMES:
 es=[C[n,s,'v12'] for s in SEEDS];acc=[e['policies']['accuracy']['metrics']['accuracy'] for e in es];sels=[e['policies']['accuracy']['candidate'] for e in es]
 rows.append([n,f'{pct(min(acc))} - {pct(max(acc))}',len(set(sels)),f'{np.median([e["train_wall_seconds"] for e in es]):.1f} s',f'{np.mean([e["policies"]["accuracy"]["selection_regret"] for e in es])*100:.2f} pp'])
table(['Classification dataset','Three-seed accuracy range','Different winners','Median search time','Mean regret'],rows,[1.4*inch,1.5*inch,.95*inch,1.2*inch,1.0*inch])
rows=[]
for n in RNAMES:
 es=[R[n,s] for s in SEEDS];r=[e['selected_metrics']['rmse'] for e in es];rows.append([n,f'{min(r):.5g} - {max(r):.5g}',len(set(e['selected'] for e in es)),f'{np.median([e["train_wall_seconds"] for e in es]):.1f} s'])
table(['Regression dataset','Three-seed RMSE range','Different winners','Median search time'],rows,[1.55*inch,2.0*inch,1.3*inch,1.2*inch])
P('Times include CV search and selected refit on a shared Linux host with constrained per-worker threading. Multiple jobs ran concurrently and ROCKET may include first-use compilation. The improved and original systems have different candidate budgets. These observations quantify this implementation; they are not a controlled speed comparison against paper hardware or a universal wall-time guarantee.')
P('Execution accounting uses 57 unique searches and 57 saved audit records. Two FloodModeling2 diagnostic audits may have been redundantly executed while separate workers overlapped; no training or model selection was repeated. All 26 candidate predictions for both affected records were checked against their saved scores after completion. These extra diagnostic executions do not count as additional validation evidence or controlled timing trials.','SmallV')
H2('Statistical interpretation')
P('Paired row bootstrap intervals and exact McNemar tests compare fixed predictions on the same test rows. They condition on the fitted models and cannot account for unavailable subject clusters, temporal dependence or alternative training samples. The supplementary analysis applies Holm correction to the six fresh primary v0.12-versus-v0.11 accuracy tests. Published headline scores lack aligned per-row predictions, so no paired superiority or equivalence claim is made against them.')
page();H('8a. Paired uncertainty and test sample size')
P('The effect is v0.12 accuracy minus the paired v0.11 rerun, in percentage points. Bootstrap intervals are conditional on the fitted models and observed test rows. The p-values are exact two-sided McNemar tests, with Holm adjustment across the six fresh datasets. The interval itself is not multiplicity-adjusted.')
comparisons=EA['primary_accuracy_holm_fresh6']['comparisons']
table(['Fresh dataset','Effect','Paired bootstrap 95%','Raw p','Holm p'],[[d['dataset'],f"{d['accuracy_difference']*100:+.2f} pp",f"[{d['paired_bootstrap_95'][0]*100:+.2f}, {d['paired_bootstrap_95'][1]*100:+.2f}] pp",f"{d['mcnemar_exact_p_two_sided']:.4g}",f"{d['holm_adjusted_p_fresh6']:.4g}"] for d in comparisons],[1.25*inch,.95*inch,2.0*inch,1.05*inch,1.05*inch])
sig=summary['fresh_accuracy_holm_significant_datasets']
P('Datasets rejecting equal paired accuracy at 0.05 after Holm correction: '+(', '.join(sig) if sig else 'none')+'. Failure to reject is not proof of equivalence. Even a 100% observed score on a small test sample leaves substantial population uncertainty.')
P('The Wine rejection is a deterioration: -20.37 percentage points, Holm-adjusted p = 0.04431. Sparse discordant pairs also limit percentile bootstrap coverage: Beef has an interval excluding zero but an exact raw p = 0.125 and adjusted p = 0.625. Bootstrap interval exclusion is not equivalent to rejection by the adjusted exact test.','SmallV')
table(['Dataset','Correct / tested','Accuracy','Wilson 95% interval'],[[r.dataset,f"{C[r.dataset,42,'v12']['policies']['accuracy']['metrics']['correct']}/{r.test_n}",pct(r.v12_accuracy),f"[{pct(r.ci_low)}, {pct(r.ci_high)}]"] for _,r in cf.iterrows()],[1.6*inch,1.4*inch,1.15*inch,2.05*inch])
P('Wilson intervals assume independent Bernoulli outcomes and describe only test-sampling uncertainty for the fixed fitted model. They do not resolve the archive\'s unknown clustering, training uncertainty or repeated model selection. Earthquakes dependence makes its simple row-based interval especially limited.','SmallV')
page();H('9. Evidence limits and next development priorities')
P('The main conclusion is conditional: the software now performs broader, auditable training-only selection, but the benchmark does not establish that it reliably finds the strongest method for an arbitrary dataset. Improvements to the selector and improvements to its candidate pool are separate research questions.')
table(['Priority','Evidence-driven next step'],[
 ['1. Reduce selection regret','Use the frozen test audit to identify mechanisms of selection error, then develop changes on training data and a separate development suite. Compare selection policies with nested evaluation. Do not optimize a new policy against the six fresh test results and keep calling them untouched.'],
 ['2. Expand missing families','Dictionary/shapelet/interval methods and stronger hybrid families can fill representation gaps. Consider ROCKET-family regression and published top families under a declared compute budget. Their usefulness must be established on another frozen suite rather than inferred from a single dataset.'],
 ['3. Specify the real objective','For detection, encode minimum class recall, specificity or explicit error costs and tune thresholds inside training-only validation. Balanced accuracy is a useful default, not a substitute for a required sensitivity constraint.'],
 ['4. Increase the independent evidence','Use more datasets, additional independent sites or subjects, and prospective time splits where appropriate. Tiny training classes and 28-64-row tests make close rankings inherently uncertain.'],
 ['5. Enforce resources','The roster is bounded but runtime is not. Add per-candidate process isolation, explicit time/memory budgets and graceful complete-candidate accounting before claiming robust compute limits on large datasets.'],
 ['6. Validate other capabilities separately','These results do not validate symbolic equation identity, multivariate/unequal-length signals, categorical tables, probability calibration, distribution shift robustness or causal/clinical conclusions. The legacy PySR path needs its own frozen equation-discovery evaluation.']],[1.5*inch,5.3*inch])
P('The current artifact is usable for the tested data format and records failures openly. It must not be described as a universal model winner, a reproduced state-of-the-art benchmark across the whole archive, or proof that a small point difference establishes statistical superiority.')
page();H('10. Reproducibility and artifact map')
table(['Location','Contents'],[
 ['README_CESR_V0_12.md','Setup, UI/CLI instructions, supported inputs, objectives and scope.'],
 ['BENCHMARK_REPRODUCTION_V12.md','Complete download, register, training and frozen-evaluation commands.'],
 ['reports/v12_benchmark/','48 classification searches, protocol and source hashes, OOF predictions, frozen selected artifacts, all-candidate test predictions, metrics, logs and source comparisons.'],
 ['reports/v12_regression/','Nine regression searches and the equivalent frozen records.'],
 ['reports/v12_analysis/','This report, primary result CSVs, plots, machine-readable key findings, environment, error diagnostics and provenance sources.'],
 ['paretosignal/blind_search.py; blind_models.py','Frozen selector implementation and candidate definitions.'],
 ['paretosignal/blind_search_v11.py','Original uploaded selector retained for paired reruns.'],
 ['tests/test_blind_v12_integrity.py','Candidate identity, split isolation, chronological gaps, row overlap, regression and cached ensemble tests.']],[2.2*inch,4.6*inch])
P('The published primary result CSV combines all 11 datasets and explicitly records which direction is better. Individual-model files preserve exact precision; rounded display tables should not be used to reconstruct correct-case counts. New experiments should use new output directories; existing protocol hashes protect the delivered result history.')
P('Example classification command: <font face="Courier">python cesr.py blind train --data TRAIN.ts --kind signal_window --task classification --metric accuracy --out my_run/train</font>')
P('Independent evaluation: <font face="Courier">python cesr.py blind evaluate --model my_run/train/model.joblib --data TEST.ts --out my_run/test</font>')
P('For regression change the training task to <font face="Courier">regression</font> and objective to <font face="Courier">rmse</font>. For the imbalance-aware automatic objective use <font face="Courier">--metric auto</font>. Dataset structure, labels, groups, chronology and the intended objective should be supplied explicitly when their meaning is ambiguous.')
page();H('References and source provenance')
refs=[
 ('1','Middlehurst, Schafer and Bagnall (2024). Bake off redux: a review and experimental evaluation of recent time series classification algorithms. Data Mining and Knowledge Discovery 38, 1958-2031.','https://doi.org/10.1007/s10618-024-01022-1'),
 ('2','Guijo-Rubio et al. (2024). Unsupervised feature based algorithms for time series extrinsic regression. Data Mining and Knowledge Discovery 38, 2141-2185.','https://doi.org/10.1007/s10618-024-01027-w'),
 ('3','Author-maintained archived classification results: official resample 0; all 40 methods and both accuracy and balanced accuracy retained.','https://github.com/time-series-machine-learning/tsc-bakeoff-2024'),
 ('4','Author-maintained TSER results and exact publication-linked archive. All 21 archived methods were considered.','https://github.com/time-series-machine-learning/tser-archive-expansion-2024'),
 ('5','TSML Extended Time Series Extrinsic Regression Archive 2024. Exact original dataset files verified byte-for-byte.','https://doi.org/10.5281/zenodo.11236865'),
 ('6','UCR archive and official dataset/reference repository. Individual download links and file hashes are retained in the source manifests.','https://www.timeseriesclassification.com/'),
 ('7','Additional 2026 Sensors public UCR results, Table A2. Kept as contextual point comparisons; rounded values and a different internal validation protocol prevent controlled or paired inference.','https://doi.org/10.3390/s26175335'),
 ('8','MiniROCKET reference implementation and paper. This release uses the installed sktime transform with train-only ridge classification/regression.','https://doi.org/10.1145/3447548.3467231'),
 ('9','MultiROCKET: multiple pooling operators and transformations for fast and effective time series classification.','https://arxiv.org/abs/2102.00457')]
for idx,desc,url in refs:P(f'<b>[{idx}]</b> {escape(desc)}<br/><link href="{url}" color="{BLUE}">{escape(url)}</link>')
P('The sources directory contains downloaded score tables, retrieval manifests, per-file SHA-256 values, the classification freshness audit and the exact regression archive comparison. CeSR source hashes, input hashes and execution dates are in each registered protocol. The report uses the original paper archives for primary comparisons and does not conflate current reference reruns with original publication results.','SmallV')
pdf=OUT/'CeSR_v0_12_Analysis_and_Error_Report.pdf'
SimpleDocTemplate(str(pdf),pagesize=(612,792),rightMargin=42,leftMargin=42,topMargin=43,bottomMargin=50,title='CeSR v0.12: Frozen benchmark and model-selection error audit',author='CeSR research project').build(story,onFirstPage=footer,onLaterPages=footer)
print(json.dumps({'report':str(pdf),'key_findings':summary},indent=2))
