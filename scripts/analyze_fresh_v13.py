"""Read-only selected-model error and integrity analysis of the fresh v13 suite."""
from pathlib import Path
import hashlib,json,sys
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,mean_squared_error,mean_absolute_error
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from benchmark_v13 import plan,verify,job_dir,regression_metrics,validate_test_gate,read_data
from benchmark_v12 import dump,sha
OUT=ROOT/'reports/v13_fresh'


def require(condition,message):
 if not condition:raise ValueError(message)


def main():
 validate_test_gate(OUT)
 p=plan(OUT);errors=[];checks=[];class_rows=[];reg_rows=[];compute=[];selection_rows=[];weight_rows=[]
 for d in p['datasets']:
  name=d['name'];task=d['task'];versions=p[task+'_versions'];loaded={}
  _,official_truth,_,_=read_data(ROOT/d['test']['path'])
  official_truth=official_truth.astype(str) if task=='classification' else official_truth.astype(float)
  for version in versions:
   path=job_dir(OUT,name,version);e=json.loads((path/'evaluation.json').read_text());r=json.loads((path/'search.json').read_text());complete=json.loads((path/'train_complete.json').read_text());snapshot=verify(OUT,version)
   q=pd.read_csv(path/'test_predictions.csv.gz',dtype={'truth':str,'prediction':str} if task=='classification' else None,float_precision='round_trip')
   require(len(q)==d['n_test'] and not q.row.duplicated().any() and np.array_equal(q.row,np.arange(len(q))), 'Saved row identifiers differ from official row sequence')
   require(np.array_equal(q.truth.to_numpy(),official_truth), 'Saved truth differs from exact official source label order')
   require(sha(ROOT/d['train']['path'])==d['train']['sha256']==e['train_sha256'], 'Training source hash mismatch')
   require(sha(ROOT/d['test']['path'])==d['test']['sha256']==e['test_sha256'], 'Test source hash mismatch')
   require(sha(path/'model.joblib')==complete['model_sha256']==e['model_sha256'], 'Frozen selected artifact hash mismatch')
   require(e['engine_snapshot_sha256']==r['benchmark_engine_snapshot_sha256']==sha(OUT/'frozen_engines'/f'{version}.json'), 'Engine snapshot mismatch')
   require(e['study_plan_sha256']==r['benchmark_study_plan_sha256']==sha(OUT/'study_plan.json'), 'Study plan mismatch')
   if task=='classification':
    values={'accuracy':accuracy_score(q.truth,q.prediction),'balanced_accuracy':balanced_accuracy_score(q.truth,q.prediction),'f1_macro':f1_score(q.truth,q.prediction,average='macro',zero_division=0)}
   else:values=regression_metrics(q.truth.to_numpy(),q.prediction.to_numpy())
   discrepancies={k:abs(float(v)-float(e['metrics'][k])) for k,v in values.items()}
   require(max(discrepancies.values(),default=0)<1e-10, 'Saved metric differs from reconstruction')
   fits=r.get('candidate_fit_calls')
   if fits is None and not r.get('failed_candidates'):
    fits=sum(row['folds_completed'] for row in r['ranking'] if not row.get('ensemble_members'))+1
   compute.append({'dataset':name,'version':version,'task':task,'candidate_estimator_fit_calls':fits,
    'candidate_count_completed':r.get('candidate_count_completed',len(r['ranking'])),'candidate_failures':len(r.get('failed_candidates',[])),
    'train_wall_seconds':e['train_wall_seconds'],'predict_wall_seconds':e['predict_wall_seconds'],
    'runtime_warning_lines':sum('Warning:' in line for line in (path/'train.log').read_text().splitlines())})
   checks.append({'dataset':name,'version':version,'prediction_rows':len(q),'code_snapshot_valid':True,'data_hashes_valid':True,'frozen_model_bytes_valid':True,'max_metric_reconstruction_discrepancy':max(discrepancies.values(),default=0)})
   loaded[version]=(e,r,q)
  e,r,new=loaded['v13'];entry={'dataset':name,'task':task,'selected':e['selected'],'selected_policy':e['selected_policy'],'training_rows':d['n_train'],'test_rows':d['n_test'],'final_policy_state':r['final_policy_state'],'final_members':r['final_members'],'failures':r['failed_candidates'],'warnings':r['warnings'],'nested_outer_procedure_scores':r['ranking'],'base_candidate_outer_scores':r['base_ranking'],'comparisons':[]}
  policy=e['selected_policy'];state=r['final_policy_state'];procedure_values={x['candidate']:x['metric_value'] for x in r['ranking']};best_base=r['base_ranking'][0]
  selection_rows.append({'dataset':name,'task':task,'metric':'accuracy' if task=='classification' else 'rmse','selected_policy':policy,'selected':r['selected'],
   'selected_procedure_outer_cv_metric':procedure_values[policy],**{n+'_outer_cv_metric':v for n,v in procedure_values.items()},
   'top_base_outer_cv_candidate':best_base['candidate'],'top_base_outer_cv_metric':best_base['metric_value'],
   'final_training_oof_single_choice':state['single_selected'],'final_member_count':len(r['final_members']),
   'final_stack_optimizer_success':state['stack_optimizer_success'],
   'stack_optimizer_failed_outer_folds':sum(not s['stack_optimizer_success'] for s in r['outer_policy_states']),
   'outer_fold_single_choices':json.dumps(dict(Counter(s['single_selected'] for s in r['outer_policy_states'])),sort_keys=True),
   'procedure_selection_utility_margin':r['ranking'][0]['mean_score']-r['ranking'][1]['mean_score']})
  specs={s['candidate']:s['family'] for s in r['candidate_specifications']};members={m['candidate']:m for m in state['members']}
  for member in r['final_members']:
   if member not in members:members[member]={'candidate':member,'family':specs[member],'weighted':0.0,'stacked':0.0}
  raw={n:(float(n==state['single_selected']) if policy=='single_selected' else float(m['weighted' if policy=='family_weighted' else 'stacked'])) for n,m in members.items()}
  total=sum(raw[n] for n in r['final_members'])
  require(total>0, 'Final selected member weights have no positive mass')
  for member,m in members.items():
   used=member in r['final_members'];weight_rows.append({'dataset':name,'task':task,'selected_policy':policy,'candidate':member,'family':m['family'],
    'used_in_final_model':used,'actual_selected_weight':raw[member]/total if used else 0.0,'alternative_family_weighted_weight':m['weighted'],'alternative_family_stacked_weight':m['stacked']})
  for version in versions:
   if version=='v13':continue
   old=loaded[version][2]
   require(np.array_equal(new.row,old.row) and np.array_equal(new.truth,old.truth), 'Paired engine rows or truth differ')
   comparison={'baseline':version}
   if task=='classification':
    ca=(new.truth==new.prediction).to_numpy();cb=(old.truth==old.prediction).to_numpy()
    comparison.update(rescued_baseline_errors=int((ca&~cb).sum()),new_errors_on_baseline_correct=int((~ca&cb).sum()),both_wrong=int((~ca&~cb).sum()),both_correct=int((ca&cb).sum()))
   else:
    a=abs(new.prediction-new.truth).to_numpy();b=abs(old.prediction-old.truth).to_numpy()
    comparison.update(smaller_absolute_error_rows=int((a<b).sum()),larger_absolute_error_rows=int((a>b).sum()),equal_absolute_error_rows=int((a==b).sum()))
   entry['comparisons'].append(comparison)
  if task=='classification':
   for label in sorted(new.truth.unique()):
    ix=new.truth==label;correct=new.loc[ix,'prediction']==label
    cr={'dataset':name,'class':label,'test_support':int(ix.sum()),'v13_recall':float(correct.mean()),'v13_prediction_count':int((new.prediction==label).sum())}
    for version in ['v11','v12']:cr[version+'_recall']=float((loaded[version][2].loc[ix,'prediction']==label).mean())
    class_rows.append(cr)
   counts=new.truth.value_counts();entry['test_majority_class_accuracy']=float(counts.max()/len(new));entry['unpredicted_classes']=e['metrics']['unpredicted_classes']
  else:
   truth=new.truth.to_numpy();pred=new.prediction.to_numpy();se=(pred-truth)**2;order=np.argsort(-se);top=max(1,int(np.ceil(.1*len(new))))
   tr={'dataset':name,'rmse':e['metrics']['rmse'],'mae':e['metrics']['mae'],'r2':e['metrics']['r2'],'mean_signed_error':float((pred-truth).mean()),'test_target_min':float(truth.min()),'test_target_max':float(truth.max()),'train_target_min':d['target_min_train'],'train_target_max':d['target_max_train'],'test_targets_outside_training_range':int(((truth<d['target_min_train'])|(truth>d['target_max_train'])).sum()),'top_10pct_rows_count':top,'top_10pct_rows_share_squared_error':float(se[order[:top]].sum()/se.sum()) if se.sum() else 0.0}
   reg_rows.append(tr);entry['regression_error_summary']=tr;entry['largest_error_rows']=new.iloc[order[:min(10,len(new))]].to_dict('records')
  errors.append(entry)
 pd.DataFrame(class_rows).to_csv(OUT/'per_class_recall.csv',index=False)
 pd.DataFrame(reg_rows).to_csv(OUT/'regression_errors.csv',index=False)
 pd.DataFrame(selection_rows).to_csv(OUT/'selection_evidence.csv',index=False)
 pd.DataFrame(weight_rows).to_csv(OUT/'final_family_weights.csv',index=False)
 dump(OUT/'error_analysis.json',{'datasets':errors,'analysis_scope':'Frozen selected models only. Individual base candidate outer-CV scores diagnose training-stage evidence; no fresh test oracle was computed. Error analysis is descriptive and is not fed back into this registered selection.'})
 dump(OUT/'artifact_verification.json',{'unique_training_jobs':len(checks),'unique_test_evaluations':len(checks),'all_frozen_model_and_source_hashes_match':True,'all_prediction_metrics_reconstruct':True,'jobs':checks})
 pd.DataFrame(compute).to_csv(OUT/'compute_accounting.csv',index=False)
 dump(OUT/'compute_accounting.json',{'jobs':compute,'candidate_estimator_fit_calls_total':sum(r['candidate_estimator_fit_calls'] for r in compute) if all(r['candidate_estimator_fit_calls'] is not None for r in compute) else None,
  'definition':'Top-level candidate estimator fitting calls, including nested/outer validation and final member fitting. Excludes supervised calibrator/meta-regressor fits, internal ridge-CV/trees/kernel operations, and inference. Cached v12 ensemble OOF aggregation is not counted as fitting.',
  'timing_scope':'Observed wall time under concurrent execution, including first-use compilation where incurred. These are operational timings, not isolated hardware-normalized CPU or latency benchmarks. Summed job wall time is not elapsed experiment time or CPU time.'})
 print(json.dumps({'verified_jobs':len(checks),'classification_classes':len(class_rows),'regression_tasks':len(reg_rows),'no_additional_models_fit':True}))

if __name__=='__main__':main()
