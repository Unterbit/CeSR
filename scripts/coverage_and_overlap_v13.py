"""Post-test, read-only portfolio coverage and exact-overlap diagnostics.

The registered headlines and inference family remain unchanged. No estimators
are fitted and no test-best candidate is sought by these diagnostics.
"""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import benchmark_v13 as b
from benchmark_v12 import dump,sha
OUT=ROOT/'reports/v13_fresh'


def main():
 b.validate_test_gate(OUT);plan=b.plan(OUT);sources=json.loads((OUT/'sources/published_comparators.json').read_text())
 rosters={v:dict(b.engine(v).candidates('signal_window',seed=42,include_rocket=True,**({} if v=='v11' else {'task':'classification'}))) for v in ['v11','v12','v13']}
 view_parameters={n:{k:v for k,v in estimator.get_params(deep=True).items() if k.endswith('view') and isinstance(v,str)} for n,estimator in rosters['v13'].items()}
 equivalent=[n for n,views in view_parameters.items() if 'autocorr' in views.values()]
 if equivalent:raise ValueError('Coverage assumption must be reviewed: a direct autocorrelation view exists')
 sony={}
 for version in ['v11','v12','v13']:
  directory=b.job_dir(OUT,'SonyAIBORobotSurface2',version);s=json.loads((directory/'search.json').read_text());e=json.loads((directory/'evaluation.json').read_text())
  sony[version]={'selected':s['selected'],'test_accuracy':e['metrics']['accuracy']}
 old1=pd.read_csv(b.job_dir(OUT,'SonyAIBORobotSurface2','v11')/'test_predictions.csv.gz',dtype={'truth':str,'prediction':str})
 old2=pd.read_csv(b.job_dir(OUT,'SonyAIBORobotSurface2','v12')/'test_predictions.csv.gz',dtype={'truth':str,'prediction':str})
 same_predictions=bool(np.array_equal(old1.prediction,old2.prediction))
 incumbents={}
 for version in ['v11','v12']:
  model=rosters[version]['autocorr_logistic'];params=model.get_params(deep=True)
  learner=params['model'];incumbents[version]={'name':'autocorr_logistic','pipeline':repr(model),'classifier':'LogisticRegression','C':learner.C,'max_iter':learner.max_iter,'random_state':learner.random_state,
   'feature_definition':'FeatureView autocorr: per-window centered normalized autocorrelation at lags1 through min(12,length-1), followed by StandardScaler.'}
 related_class={'MiniROCKET':'minirocket_10k','MR':'multirocket_50k','STC':'stc_2000_rotf64','DrCIF':'drcif_64','WEASEL-2':'weasel2_30k'}
 related_reg={'ROCKET':'rocket_ridge','MiniROCKET':'minirocket_ridge','MultiROCKET':'multirocket_ridge','DrCIF':'drcif'}
 coverage=[]
 for d in sources['datasets']:
  mapping=related_class if d['task']=='classification' else related_reg
  for method in d['published_models']:
   present=method in mapping
   reason='Same named algorithm family is represented, with bounded local settings; exact publication implementation/configuration equivalence is not claimed.' if present else 'The named published method is absent from the registered task-specific portfolio.'
   if method=='FreshPRINCE':reason=('FreshPRINCE is absent as an exact named regression pipeline. catch24_summary_rotation_forest is a distinct 60-feature pipeline (36 custom summaries +24 canonical catch24 features), training-fitted imputation and100-tree RotationForest; it must not be relabeled FreshPRINCE.' if d['task']=='regression' else 'The FreshPRINCE classifier is absent. The custom catch24_summary_rotation_forest exists only in the regression portfolio and is a different pipeline.')
   if method=='TSF':reason='Time Series Forest (TSF) is absent. DrCIF is an interval-family alternative, not an equivalent TSF implementation.'
   if method in ['ResNet','InceptionTime','H-InceptionTime']:reason='This learned deep-convolution architecture is absent. Random-kernel MiniROCKET/MultiROCKET are different algorithms.'
   coverage.append({'dataset':d['name'],'task':d['task'],'published_winner':method,'related_named_method_in_v13':present,'candidate_if_related':mapping.get(method),'interpretation':reason})
 dump(OUT/'candidate_coverage.json',{'diagnostic_scope':'Post-test read-only coverage audit; zero new fitting and no changes to registered scores or procedures.',
   'frozen_engine_snapshot_sha256':{v:sha(b.snapshot_path(OUT,v)) for v in ['v11','v12','v13']},'v13_classification_candidates':list(rosters['v13']),
   'v13_explicit_signal_views':view_parameters,'incumbent_autocorrelation_logistic':incumbents,'direct_v13_autocorrelation_logistic_equivalents':equivalent,
   'sony_observed_results':sony,'sony_incumbent_test_predictions_identical':same_predictions,
   'conclusion':'The v13 classification roster is a changed compact portfolio, not a strict superset of prior versions. It omits the incumbent autocorrelation-logistic representation that outperformed its selected Sony model. Sony therefore cannot be described as a pure selection-policy ablation; portfolio coverage and selection procedure both changed. Autocorrelation-related descriptors inside other model families are not the same pipeline. No fresh candidate oracle was evaluated.',
   'published_winner_coverage':coverage})
 pd.DataFrame(coverage).to_csv(OUT/'published_winner_coverage.csv',index=False)
 rec=next(d for d in plan['datasets'] if d['name']=='SwedishLeaf');Xtr,ytr,_,_=b.read_data(ROOT/rec['train']['path']);Xte,yte,_,_=b.read_data(ROOT/rec['test']['path']);tr=b.row_fingerprints(Xtr);te=b.row_fingerprints(Xte)
 lookup={}
 for i,h in enumerate(tr):lookup.setdefault(h,[]).append(i)
 overlaps=[{'test_row':i,'test_label':str(yte[i]),'matching_training_rows':lookup[h],'matching_training_labels':[str(ytr[j]) for j in lookup[h]],'all_matching_labels_equal':all(str(ytr[j])==str(yte[i]) for j in lookup[h])} for i,h in enumerate(te) if h in lookup]
 keep=np.asarray([h not in lookup for h in te]);scores=[]
 for version in ['v11','v12','v13']:
  q=pd.read_csv(b.job_dir(OUT,'SwedishLeaf',version)/'test_predictions.csv.gz',dtype={'truth':str,'prediction':str})
  if not np.array_equal(q.row,np.arange(len(yte))) or not np.array_equal(q.truth,yte.astype(str)):raise ValueError('Saved SwedishLeaf row identity differs')
  ok=(q.truth==q.prediction).to_numpy();scores.append({'version':version,'official_n':len(q),'official_correct':int(ok.sum()),'official_accuracy':float(ok.mean()),'nonmatching_n':int(keep.sum()),'nonmatching_correct':int(ok[keep].sum()),'nonmatching_accuracy':float(ok[keep].mean()),'overlap_rows_correct':int(ok[~keep].sum())})
 dump(OUT/'overlap_diagnostic.json',{'dataset':'SwedishLeaf','diagnostic_scope':'Post-test description using saved predictions only. Official rows remain in every headline, publication comparison and registered paired analysis. No refitting or new p-value family.',
   'exact_test_feature_matches_to_training':overlaps,'matching_test_rows':len(overlaps),'all_labels_match':all(r['all_matching_labels_equal'] for r in overlaps),'versions':scores})
 probability=[]
 for version in ['v11','v12','v13']:
  e=json.loads((b.job_dir(OUT,'ECGFiveDays',version)/'evaluation.json').read_text())
  probability.append({'version':version,'selected':e['selected'],**{k:e['metrics'].get(k) for k in ['accuracy','roc_auc','brier_score','log_loss']},'predict_wall_seconds':e['predict_wall_seconds']})
 dump(OUT/'probability_tradeoff.json',{'dataset':'ECGFiveDays','diagnostic_scope':'Descriptive proper-scoring-rule comparison on the frozen selected predictors. All accuracy headlines and selection objectives remain unchanged.',
   'versions':probability,'interpretation':'All three models achieve100% classification accuracy on these rows, but the v13 ensemble has worse observed Brier score and log loss. Training-OOF calibration is not a guarantee of superior held-out probability scores. This diagnostic is not a formal calibration-equivalence test.'})
 print(json.dumps({'coverage_methods':len(coverage),'swedish_overlap_rows':len(overlaps),'swedish_matching_labels':all(r['all_matching_labels_equal'] for r in overlaps),'models_fit':0,'registered_outputs_changed':False}))

if __name__=='__main__':main()
