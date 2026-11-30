"""Fresh official-split validation of frozen v11, v12, and nested v13 engines.

Separate engine snapshots allow immutable baseline training to overlap v13
implementation checks. Test files are read only by evaluate, behind an explicit
gate and after every requested frozen training choice is complete.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
 os.environ[key]='1'
import argparse,concurrent.futures,contextlib,hashlib,importlib,importlib.metadata,inspect,json,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from threadpoolctl import threadpool_limits
from benchmark_v12 import clean,dump,sha,utc,metrics as classification_metrics,paired
from benchmark_regression_v12 import paired_rmse
from paretosignal.blind_search import read_data,row_fingerprints
OUT=ROOT/'reports/v13_fresh'
ENGINE_FILES={
 'v11':['paretosignal/blind_search_v11.py','paretosignal/blind_search.py','paretosignal/features.py'],
 'v12':['paretosignal/blind_search.py','paretosignal/blind_models.py','paretosignal/features.py'],
 'v13':['paretosignal/robust_search.py','paretosignal/strong_classification.py','paretosignal/strong_regression.py','paretosignal/blind_search.py','paretosignal/blind_models.py','paretosignal/features.py'],
}
BASE_DEPS=['numpy','pandas','scikit-learn','scipy','sktime','numba','PyWavelets','joblib']


def engine(v):return importlib.import_module('paretosignal.'+{'v11':'blind_search_v11','v12':'blind_search','v13':'robust_search'}[v])
def deps(v):
 out={}
 for n in BASE_DEPS+(['aeon','pycatch22'] if v=='v13' else []):
  try:out[n]=importlib.metadata.version(n)
  except importlib.metadata.PackageNotFoundError:out[n]=None
 return out

def plan(out):return json.loads((Path(out)/'study_plan.json').read_text())
def snapshot_path(out,v):return Path(out)/'frozen_engines'/f'{v}.json'

def verify(out,v):
 s=json.loads(snapshot_path(out,v).read_text())
 if s['study_plan_sha256']!=sha(Path(out)/'study_plan.json'):raise ValueError('Registered study plan changed')
 for p,h in s['code_sha256'].items():
  if sha(ROOT/p)!=h:raise ValueError(f'Frozen {v} model source changed: {p}')
 if deps(v)!=s['dependencies']:raise ValueError(f'Frozen {v} dependency versions changed')
 return s


def freeze(a):
 p=plan(a.out)
 for v in a.versions:
  target=snapshot_path(a.out,v)
  if target.exists():verify(a.out,v);print(json.dumps({'engine':v,'status':'already_frozen'}));continue
  m=engine(v);inventory={}
  for task in ['classification','regression']:
   if v=='v11' and task=='regression':continue
   extra={'task':task} if v!='v11' else {}
   inventory[task]=[{'candidate':n,'estimator':repr(e)} for n,e in m.candidates('signal_window',seed=p['seed'],include_rocket=True,**extra)]
  s={'frozen_utc':utc(),'engine':v,'study_plan_sha256':sha(Path(a.out)/'study_plan.json'),
   'code_sha256':{f:sha(ROOT/f) for f in ENGINE_FILES[v]},'dependencies':deps(v),'candidate_inventory':inventory,
   'policy':'No source, candidate, metric, seed or split adaptation after test opening. Snapshot contains no published scores or test predictions.'}
  dump(target,s);print(json.dumps({'engine':v,'status':'frozen','sha256':sha(target),'candidates':{k:len(x) for k,x in inventory.items()}}),flush=True)


def job_dir(out,n,v):return Path(out)/n/'seed_42'/v

def selection_records(out):
 """Validate every registered choice without opening any test examples."""
 p=plan(out);records=[]
 for v in sorted(set(p['classification_versions']+p['regression_versions'])):verify(out,v)
 missing=[f'{d["name"]}/{v}' for d in p['datasets'] for v in p[d['task']+'_versions'] if not (job_dir(out,d['name'],v)/'train_complete.json').exists()]
 if missing:raise RuntimeError('Entire registered comparison suite must finish before test access: '+', '.join(missing))
 for d in p['datasets']:
  if sha(ROOT/d['train']['path'])!=d['train']['sha256']:raise ValueError('Registered training source changed: '+d['name'])
  for v in p[d['task']+'_versions']:
   dest=job_dir(out,d['name'],v);s=json.loads((dest/'search.json').read_text());c=json.loads((dest/'train_complete.json').read_text())
   if c['selected']!=s['selected'] or c.get('selected_policy')!=s.get('selected_policy'):raise ValueError('Selection disagreement between search and completion record')
   policy=s.get('selected_policy') or s['selected']
   if sum(r['candidate']==policy for r in s['ranking'])!=1:raise ValueError('Frozen selected policy has no unique ranking entry')
   if v=='v13':
    if s['selected_policy']=='single_selected':
     if s['final_members']!=[s['selected']] or s['selected'] not in {r['candidate'] for r in s['base_ranking']}:raise ValueError('Single-selection policy/member mapping is inconsistent')
    elif s['selected']!=s['selected_policy'] or not s['final_members']:raise ValueError('Ensemble policy/member mapping is inconsistent')
   if s['benchmark_study_plan_sha256']!=sha(Path(out)/'study_plan.json') or s['benchmark_engine_snapshot_sha256']!=sha(snapshot_path(out,v)):raise ValueError('Search belongs to a different registered protocol')
   if c['model_sha256']!=sha(dest/'model.joblib'):raise ValueError('Frozen model bytes changed before test access')
   records.append({'dataset':d['name'],'task':d['task'],'version':v,'selected':s['selected'],'selected_policy':s.get('selected_policy'),
    'search_sha256':sha(dest/'search.json'),'train_complete_sha256':sha(dest/'train_complete.json'),'model_sha256':c['model_sha256'],
    'cv_predictions_sha256':sha(dest/'cv_predictions.csv.gz'),'train_sha256':d['train']['sha256'],'engine_snapshot_sha256':sha(snapshot_path(out,v))})
 return records


def seal(a):
 out=Path(a.out);records=selection_records(out);target=out/'sealed_selections.json';p=plan(out)
 versions=sorted(set(p['classification_versions']+p['regression_versions']))
 alignment=[]
 for d in p['datasets']:
  reference=None
  for v in p[d['task']+'_versions']:
   frame=pd.read_csv(job_dir(out,d['name'],v)/'cv_predictions.csv.gz',usecols=['repeat','fold','row'])
   unique=frame.drop_duplicates().sort_values(['repeat','row']).reset_index(drop=True)
   if len(unique)!=d['n_train']*p['repeats'] or unique.duplicated(['repeat','row']).any():raise ValueError('Outer CV row coverage is not complete exactly once per repeat')
   for rep,group in unique.groupby('repeat'):
    if not np.array_equal(group.row.to_numpy(),np.arange(d['n_train'])):raise ValueError('Outer CV row identifiers differ from training row sequence')
   if reference is not None and not unique.equals(reference):raise ValueError('Comparison engines did not use identical outer folds')
   reference=unique
  alignment.append({'dataset':d['name'],'versions':p[d['task']+'_versions'],'identical_outer_folds':True,'training_rows':d['n_train'],'fold_map_sha256':hashlib.sha256(reference.to_csv(index=False).encode()).hexdigest()})
 ancillary_files=['analysis_protocol.json','sources/published_comparators.json']
 if any(d['role'].startswith('fresh') for d in p['datasets']) and any(not (out/f).exists() for f in ancillary_files):raise RuntimeError('Fresh study analysis protocol and published comparator snapshot must be fixed before sealing')
 execution_files=['scripts/benchmark_v13.py','scripts/benchmark_v12.py','scripts/benchmark_regression_v12.py','scripts/source_comparators_v13.py','paretosignal/__init__.py','paretosignal/engine.py','paretosignal/datasets.py']
 value={'created_utc':utc(),'study_plan_sha256':sha(out/'study_plan.json'),'engine_snapshot_sha256':{v:sha(snapshot_path(out,v)) for v in versions},
  'execution_code_sha256':{f:sha(ROOT/f) for f in execution_files},'selections':records,
  'outer_split_alignment':alignment,
  'analysis_source_sha256':{f:sha(out/f) for f in ancillary_files if (out/f).exists()},
  'scope':'All registered dataset/version choices are frozen before any fresh TEST examples are parsed. This seal does not itself authorize evaluation.'}
 if target.exists():
  old=json.loads(target.read_text())
  if old['selections']!=records or old['execution_code_sha256']!=value['execution_code_sha256'] or old['analysis_source_sha256']!=value['analysis_source_sha256']:raise ValueError('Refuse to replace an incompatible sealed study')
 else:dump(target,value)
 print(json.dumps({'sealed_choices':len(records),'manifest_sha256':sha(target),'study_plan_sha256':value['study_plan_sha256'],'engine_snapshot_sha256':value['engine_snapshot_sha256'],'analysis_source_sha256':value['analysis_source_sha256']}),flush=True)


def validate_test_gate(out):
 """Enforce the global gate at the function that actually opens TEST files."""
 out=Path(out);gate_path=out/'TEST_EVALUATION_AUTHORIZED.json';manifest_path=out/'sealed_selections.json'
 if not gate_path.exists() or not manifest_path.exists():raise RuntimeError('Fresh test gate closed: bound authorization and sealed selections are required')
 gate=json.loads(gate_path.read_text());manifest=json.loads(manifest_path.read_text());p=plan(out)
 expected_snapshots={v:sha(snapshot_path(out,v)) for v in sorted(set(p['classification_versions']+p['regression_versions']))}
 if gate.get('authorized') is not True or gate.get('study_plan_sha256')!=sha(out/'study_plan.json') or gate.get('selection_manifest_sha256')!=sha(manifest_path) or gate.get('engine_snapshot_sha256')!=expected_snapshots:raise RuntimeError('Test authorization is not bound to this exact frozen study')
 if gate.get('analysis_source_sha256')!=manifest['analysis_source_sha256']:raise RuntimeError('Test authorization does not bind the registered analysis/comparators')
 if manifest['study_plan_sha256']!=sha(out/'study_plan.json') or manifest['engine_snapshot_sha256']!=expected_snapshots:raise ValueError('Sealed protocol identity changed')
 for f,h in manifest['execution_code_sha256'].items():
  if sha(ROOT/f)!=h:raise ValueError('Sealed evaluation code changed: '+f)
 for f,h in manifest['analysis_source_sha256'].items():
  if sha(out/f)!=h:raise ValueError('Sealed analysis/source changed: '+f)
 if manifest['selections']!=selection_records(out):raise ValueError('Registered frozen choices changed after sealing')
 return manifest


def train_one(job):
 out,record,v=job;n=record['name'];task=record['task'];dest=job_dir(out,n,v);dest.mkdir(parents=True,exist_ok=True)
 if (dest/'train_complete.json').exists():return {'dataset':n,'version':v,'status':'already_trained'}
 with (dest/'train.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(limits=1):
  try:
   p=plan(out);snapshot=verify(out,v);train=ROOT/record['train']['path']
   if sha(train)!=record['train']['sha256']:raise ValueError('Training input differs from registered source')
   X,y,g,names=read_data(train)
   if task=='regression':y=y.astype(float)
   extra={} if v=='v11' else {'task':task}
   if v=='v13':extra['inner_folds']=p['v13_inner_folds']
   metric='accuracy' if task=='classification' else 'rmse';start=time.perf_counter()
   fitted,report,oof=engine(v).fit_search(X,y,kind='signal_window',metric=metric,folds=p['folds'],repeats=p['repeats'],seed=p['seed'],**extra)
   report.update(benchmark_dataset=n,benchmark_role=record['role'],benchmark_version=v,benchmark_train_wall_seconds=time.perf_counter()-start,
    benchmark_train_sha256=record['train']['sha256'],benchmark_study_plan_sha256=sha(Path(out)/'study_plan.json'),
    benchmark_engine_snapshot_sha256=sha(snapshot_path(out,v)),benchmark_trained_utc=utc())
   dump(dest/'search.json',report);oof.to_csv(dest/'cv_predictions.csv.gz',index=False,compression='gzip')
   bundle={'estimator':fitted,'feature_names':names,'training_groups':None,'training_row_sha256':row_fingerprints(X),'train_rows':len(y),
    'train_sha256':record['train']['sha256'],'task':task,'metric':metric,'split':'stratified' if task=='classification' else 'kfold',
    'selected':report['selected'],'selected_policy':report.get('selected_policy'),'version':{'v11':'0.11.0','v12':'0.12.0','v13':'0.13.0'}[v],
    'source_sha256':snapshot['code_sha256'],'engine_snapshot_sha256':sha(snapshot_path(out,v))}
   joblib.dump(bundle,dest/'model.joblib',compress=3)
   result={'dataset':n,'task':task,'version':v,'selected':report['selected'],'selected_policy':report.get('selected_policy'),
    'wall_seconds':report['benchmark_train_wall_seconds'],'candidate_count_completed':report.get('candidate_count_completed',len(report['ranking'])),
    'failed_candidates':report.get('failed_candidates',[]),'completed_utc':utc(),'model_sha256':sha(dest/'model.joblib')}
   dump(dest/'train_complete.json',result);return result
  except Exception as exc:
   result={'dataset':n,'task':task,'version':v,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()};dump(dest/'train_failure.json',result);return result


def regression_metrics(y,pred):
 e=np.asarray(pred)-np.asarray(y)
 return {'rmse':float(np.sqrt(mean_squared_error(y,pred))),'mae':float(mean_absolute_error(y,pred)),'r2':float(r2_score(y,pred)),
  'mean_signed_error':float(e.mean()),'median_absolute_error':float(np.median(abs(e))),'p90_absolute_error':float(np.quantile(abs(e),.9)),
  'max_absolute_error':float(np.max(abs(e))),'n':len(y)}


def evaluate_one(job):
 out,record,v=job;n=record['name'];task=record['task'];dest=job_dir(out,n,v)
 validate_test_gate(out)
 if (dest/'evaluation.json').exists():return {'dataset':n,'version':v,'status':'already_evaluated'}
 with (dest/'evaluate.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(limits=1):
  try:
   p=plan(out);snapshot=verify(out,v);s=json.loads((dest/'search.json').read_text());complete=json.loads((dest/'train_complete.json').read_text())
   if s['benchmark_engine_snapshot_sha256']!=sha(snapshot_path(out,v)):raise ValueError('Search snapshot mismatch')
   if s['benchmark_study_plan_sha256']!=sha(Path(out)/'study_plan.json'):raise ValueError('Search plan mismatch')
   if complete['model_sha256']!=sha(dest/'model.joblib'):raise ValueError('Frozen selected artifact bytes changed before test')
   bundle=joblib.load(dest/'model.joblib')
   if bundle['selected']!=s['selected'] or complete['selected']!=s['selected'] or bundle.get('selected_policy')!=s.get('selected_policy') or complete.get('selected_policy')!=s.get('selected_policy') or bundle['source_sha256']!=snapshot['code_sha256']:raise ValueError('Frozen selection/policy/source mismatch')
   if sha(ROOT/record['train']['path'])!=record['train']['sha256'] or bundle['train_sha256']!=record['train']['sha256']:raise ValueError('Registered training bytes changed')
   test=ROOT/record['test']['path']
   if sha(test)!=record['test']['sha256']:raise ValueError('Test input differs from publication source')
   X,y,g,names=read_data(test,expected_features=bundle['feature_names'])
   if task=='regression':y=y.astype(float)
   if len(y)!=record['n_test']:raise ValueError('Official test size mismatch')
   start=time.perf_counter();pred=np.asarray(bundle['estimator'].predict(X));inference=time.perf_counter()-start
   if pred.shape!=y.shape:raise ValueError('Prediction shape mismatch')
   probabilities=None
   if task=='classification':m,probabilities=classification_metrics(y,pred,bundle['estimator'],X)
   else:
    if not np.isfinite(pred).all():raise ValueError('Nonfinite regression predictions')
    m=regression_metrics(y,pred)
   rows=pd.DataFrame({'row':np.arange(len(y)),'truth':y,'prediction':pred})
   if task=='classification':rows['correct']=np.asarray(y).astype(str)==pred.astype(str)
   else:rows['residual']=pred-y;rows['absolute_error']=abs(pred-y)
   rows.to_csv(dest/'test_predictions.csv.gz',index=False,compression='gzip')
   if probabilities is not None:
    frame=pd.DataFrame(probabilities,columns=[str(c) for c in bundle['estimator'].classes_]);frame.insert(0,'row',np.arange(len(y)));frame.to_csv(dest/'test_probabilities.csv.gz',index=False,compression='gzip')
   trained=set(bundle['training_row_sha256']);overlap=sum(h in trained for h in row_fingerprints(X))
   selection_name=s.get('selected_policy') or s['selected']
   selected_cv=next((r for r in s['ranking'] if r['candidate']==selection_name),None)
   if selected_cv is None:raise ValueError('Selected procedure missing from frozen ranking')
   result={'dataset':n,'task':task,'role':record['role'],'version':v,'seed':p['seed'],'selected':s['selected'],
    'selected_policy':s.get('selected_policy'),'final_members':s.get('final_members',[s['selected']]),'final_policy_state':s.get('final_policy_state'),
    'selected_validation':selected_cv,'validation_design':'Nested outer evaluation of selection/ensemble procedures' if v=='v13' else 'Non-nested candidate selection on cross-validation scores',
    'metrics':m,'train_rows':record['n_train'],'test_rows':len(y),'features':record['n_features'],
    'train_wall_seconds':s['benchmark_train_wall_seconds'],'predict_wall_seconds':inference,
    'test_feature_rows_matching_training':overlap,'official_split_retained':True,
    'failed_candidates':s.get('failed_candidates',[]),'training_warnings':s.get('warnings',[]),
    'study_plan_sha256':sha(Path(out)/'study_plan.json'),'engine_snapshot_sha256':sha(snapshot_path(out,v)),
    'train_sha256':record['train']['sha256'],'test_sha256':record['test']['sha256'],'model_sha256':complete['model_sha256'],
    'evaluated_utc':utc(),'test_oracle':'Not evaluated on this fresh study; only the frozen selected estimator was scored.',
    'note':'Public fixed-split comparison; no resampling, test-based winner/seed selection, or claim of subject/site independence.'}
   dump(dest/'evaluation.json',result);return {'dataset':n,'task':task,'version':v,'selected':s['selected'],'metrics':{k:m[k] for k in (['accuracy','balanced_accuracy'] if task=='classification' else ['rmse','mae','r2'])}}
  except Exception as exc:
   result={'dataset':n,'task':task,'version':v,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()};dump(dest/'evaluation_failure.json',result);return result


def claim(job,action):
 out,record,v=job;dest=job_dir(out,record['name'],v);dest.mkdir(parents=True,exist_ok=True)
 complete=dest/('train_complete.json' if action=='train' else 'evaluation.json');lock=dest/f'.{action}.lock';start=time.monotonic()
 while True:
  if complete.exists():return {'dataset':record['name'],'version':v,'status':'already_complete'}
  try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);break
  except FileExistsError:
   if time.monotonic()-start>7200:raise TimeoutError(f'Active claim did not finish: {lock}')
   time.sleep(1)
 try:
  with os.fdopen(fd,'w') as f:json.dump({'started_utc':utc(),'action':action},f)
  return (train_one if action=='train' else evaluate_one)(job)
 finally:lock.unlink(missing_ok=True)


def claimed_train(job):return claim(job,'train')
def claimed_evaluate(job):return claim(job,'evaluate')


def summarize(a):
 p=plan(a.out);out=Path(a.out);source_path=out/'sources/published_comparators.json'
 sources={}
 if source_path.exists():
  document=json.loads(source_path.read_text())
  if document['v13_engine_snapshot_sha256']!=sha(snapshot_path(out,'v13')):raise ValueError('Published comparator snapshot belongs to another engine study')
  sources={r['name']:r for r in document['datasets']}
  for d in p['datasets']:
   if d['name'] not in sources:raise ValueError('Missing registered published comparator')
   src=sources[d['name']]
   if src['train_sha256']!=d['train']['sha256'] or src['test_sha256']!=d['test']['sha256']:raise ValueError('Published comparator input identity differs')
   for table in src['source_tables']:
    if sha(ROOT/table['relative_path'])!=table['sha256']:raise ValueError('Published source table changed')
 rows=[];pairs=[]
 for rec in p['datasets']:
  n=rec['name'];task=rec['task'];versions=p[task+'_versions'];available={}
  for v in versions:
   dest=job_dir(out,n,v)
   if not (dest/'evaluation.json').exists():continue
   e=json.loads((dest/'evaluation.json').read_text());available[v]=e
   row={'dataset':n,'task':task,'version':v,'seed':p['seed'],'selected':e['selected'],'selected_policy':e['selected_policy'],
    'selected_cv_utility':e['selected_validation']['mean_score'],
    'selected_cv_metric_value':e['selected_validation'].get('metric_value',e['selected_validation']['mean_score']),
    'train_rows':e['train_rows'],'test_rows':e['test_rows'],'features':e['features'],'train_wall_seconds':e['train_wall_seconds'],
    'predict_wall_seconds':e['predict_wall_seconds'],'failed_candidates':len(e['failed_candidates']),'row_overlap':e['test_feature_rows_matching_training'],
    **{k:value for k,value in e['metrics'].items() if isinstance(value,(int,float))}}
   if n in sources:
    src=sources[n];metric='accuracy' if task=='classification' else 'rmse';ref=src['published_value']
    row.update(published_metric=metric,published_value=ref,published_models='; '.join(src['published_models']),difference_vs_published=row[metric]-ref,
      meets_published_point=bool(row[metric]>=ref-1e-12) if task=='classification' else bool(row[metric]<=ref+1e-12))
   rows.append(row)
  if 'v13' not in available:continue
  q=pd.read_csv(job_dir(out,n,'v13')/'test_predictions.csv.gz',dtype={'truth':str,'prediction':str} if task=='classification' else None).sort_values('row')
  for old in [v for v in versions if v!='v13']:
   if old not in available:continue
   b=pd.read_csv(job_dir(out,n,old)/'test_predictions.csv.gz',dtype={'truth':str,'prediction':str} if task=='classification' else None).sort_values('row')
   if q.row.duplicated().any() or b.row.duplicated().any() or not np.array_equal(q.row,b.row) or not np.array_equal(q.truth,b.truth):raise ValueError('Paired row identity mismatch')
   difference=paired(q.truth,q.prediction,b.prediction,replicates=5000) if task=='classification' else paired_rmse(q.truth.to_numpy(),q.prediction.to_numpy(),b.prediction.to_numpy(),replicates=5000)
   pairs.append({'dataset':n,'task':task,'new_version':'v13','baseline':old,**difference})
 classification_pairs=[r for r in pairs if r['task']=='classification']
 protocol_path=out/'analysis_protocol.json'
 if protocol_path.exists():
  analysis=json.loads(protocol_path.read_text());expected=analysis.get('classification_holm_family_size',0)
  if classification_pairs and len(classification_pairs)!=expected:raise ValueError('Joint Holm family incomplete; do not publish a partial corrected family')
  ordered=sorted(classification_pairs,key=lambda r:r['mcnemar_exact_p_two_sided'])
  running=0.0
  for i,r in enumerate(ordered):
   running=max(running,min(1.0,(len(ordered)-i)*r['mcnemar_exact_p_two_sided']))
   r['mcnemar_holm_p']=running;r['holm_family_size']=len(ordered);r['holm_family']='All v13-v11 and v13-v12 comparisons across the five fresh classification tasks'
   r['method']='Paired row bootstrap conditional on fitted models and this official test; no training/group uncertainty. Exact two-sided McNemar raw p and jointly Holm-adjusted p are both reported for the predeclared family.'
 frame=pd.DataFrame(rows);frame.to_csv(out/'summary.csv',index=False);dump(out/'paired_comparisons.json',pairs)
 if len(frame):
  frame[frame.version=='v13'].to_csv(out/'primary_v13.csv',index=False)
  print(frame.to_string(index=False))


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['freeze','train','seal','evaluate','summarize'])
 ap.add_argument('--out',default=str(OUT));ap.add_argument('--versions',nargs='+',choices=['v11','v12','v13'],default=['v11','v12','v13'])
 ap.add_argument('--datasets',nargs='+');ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
 if a.action=='freeze':freeze(a);return
 if a.action=='seal':seal(a);return
 if a.action=='summarize':summarize(a);return
 p=plan(a.out);records=[r for r in p['datasets'] if a.datasets is None or r['name'] in a.datasets]
 if a.datasets and set(a.datasets)-{r['name'] for r in records}:raise ValueError('Unregistered dataset')
 jobs=[(a.out,r,v) for r in records for v in a.versions if v in p[r['task']+'_versions']]
 for _,r,v in jobs:verify(a.out,v)
 if a.action=='evaluate':
  validate_test_gate(a.out)
  function=claimed_evaluate
 else:function=claimed_train
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
  futures=[pool.submit(function,j) for j in jobs]
  for f in concurrent.futures.as_completed(futures):
   try:print(json.dumps(clean(f.result())),flush=True)
   except Exception as exc:print(json.dumps({'error':repr(exc)}),flush=True)

if __name__=='__main__':main()
