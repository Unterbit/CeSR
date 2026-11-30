"""Evaluate the whole CeSR selection process on untouched outer folds."""
import argparse
from pathlib import Path
import pandas as pd
from .evaluation import evaluate_search,write_evaluation
from .workbench import WorkbenchSettings
from .output_paths import fresh_run_directory


def main(argv=None):
    p=argparse.ArgumentParser(description='Outer-fold evaluation of the entire CeSR model search')
    p.add_argument('--data',required=True);p.add_argument('--target',required=True);p.add_argument('--features',help='Comma-separated predictors; omit to infer numeric predictors')
    p.add_argument('--groups');p.add_argument('--task',choices=['classification','regression'],required=True)
    p.add_argument('--input-kind',choices=['tabular','signal_window'],required=True)
    p.add_argument('--views',default='auto');p.add_argument('--backends',default='adaptive,sklearn')
    p.add_argument('--outer-folds',type=int,default=3);p.add_argument('--outer-repeats',type=int,default=1);p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--split-strategy',choices=['random','chronological'],default='random');p.add_argument('--embargo-rows',type=int,default=0)
    p.add_argument('--metric',choices=['balanced_accuracy','accuracy','f1_macro','sensitivity','specificity'],default='balanced_accuracy')
    p.add_argument('--positive-label');p.add_argument('--min-accuracy',type=float);p.add_argument('--min-sensitivity',type=float);p.add_argument('--min-specificity',type=float)
    p.add_argument('--max-rmse',type=float);p.add_argument('--max-model-kib',type=float);p.add_argument('--max-latency-ms',type=float)
    p.add_argument('--adaptive-trials',type=int,default=10);p.add_argument('--adaptive-seconds',type=float,default=20)
    p.add_argument('--pysr-iterations',type=int,default=45);p.add_argument('--pysr-seconds',type=int,default=120);p.add_argument('--pysr-seeds',type=int,default=1);p.add_argument('--pysr-maxsize',type=int,default=22);p.add_argument('--pysr-preset',choices=['general','polynomial'],default='general')
    p.add_argument('--impute-missing',action='store_true');p.add_argument('--group-metric',action='store_true')
    p.add_argument('--selection-policy',choices=['best_accuracy','fastest_near_best','smallest_near_best'],default='best_accuracy')
    p.add_argument('--strict-backends',action='store_true');p.add_argument('--seed',type=int,default=42);p.add_argument('--out',required=True)
    a=p.parse_args(argv);df=pd.read_csv(a.data)
    if a.target not in df or (a.groups and a.groups not in df):raise ValueError('Target or group column not found')
    if a.groups is None:
        possible=[str(c) for c in df.columns if str(c).lower() in ('subject','subject_id','patient','patient_id','participant_id','group','group_id','recording_id') and df[c].duplicated().any()]
        if possible:raise ValueError('Repeated subject/record identifiers detected; specify --groups: '+', '.join(possible))
    if a.features:
        features=[c.strip() for c in a.features.split(',')]
    else:
        reserved={'id','subject','subject_id','patient','patient_id','participant_id','group','group_id','recording_id','ground_truth_target','noiseless_target','truth_noiseless','target','label','diagnosis','class','outcome'}
        features=[c for c in df.columns if c not in (a.target,a.groups) and str(c).lower() not in reserved and not str(c).lower().endswith('_id')]
        bad=[c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
        copies=[c for c in features if df[c].equals(df[a.target])]
        if bad:raise ValueError('Categorical/text columns need explicit processing or --features: '+', '.join(bad))
        if copies:raise ValueError('Predictor exactly duplicates target: '+', '.join(copies))
        if not features:raise ValueError('No numeric predictors inferred')
        print('Automatically inferred numeric features:',','.join(features))
    if a.impute_missing and a.input_kind!='tabular':raise ValueError('Imputation requires tabular input')
    if len(set(features))!=len(features) or set(features)&{a.target,a.groups}:raise ValueError('Features must be unique and exclude target/group')
    for c in features+[a.target]+([a.groups] if a.groups else []):
        if c not in df:raise ValueError(f'Missing column: {c}')
    if df[a.target].isna().any() or (a.groups and df[a.groups].isna().any()):raise ValueError('Target/group contains missing values')
    X=df[features].to_numpy(dtype=float);y=df[a.target].to_numpy();g=df[a.groups].to_numpy() if a.groups else None
    if a.task=='regression': y=y.astype(float)
    if a.task=='regression' and any(v is not None for v in (a.min_accuracy,a.min_sensitivity,a.min_specificity)):raise ValueError('Classification constraints require classification')
    if a.task=='classification' and a.max_rmse is not None:raise ValueError('RMSE constraint requires regression')
    settings=WorkbenchSettings(task=a.task,backend_names=tuple(a.backends.split(',')),views=tuple(a.views.split(',')),
       input_kind=a.input_kind,inner_folds=a.inner_folds,split_strategy=a.split_strategy,embargo_rows=a.embargo_rows,
       classification_metric=a.metric,positive_label=a.positive_label,min_accuracy=a.min_accuracy,
       min_sensitivity=a.min_sensitivity,min_specificity=a.min_specificity,max_validation_error=a.max_rmse,
       max_model_kb=a.max_model_kib,max_latency_ms=a.max_latency_ms,adaptive_trials=a.adaptive_trials,adaptive_seconds=a.adaptive_seconds,
       pysr_iterations=a.pysr_iterations,pysr_timeout_seconds=a.pysr_seconds,pysr_seed_count=a.pysr_seeds,pysr_maxsize=a.pysr_maxsize,pysr_operator_preset=a.pysr_preset,
       impute_missing=a.impute_missing,strict_backends=a.strict_backends,selection_policy=a.selection_policy,profile_repeats=3,max_rows=1000000)
    result=evaluate_search(X,y,settings,groups=g,outer_folds=a.outer_folds,outer_repeats=a.outer_repeats,seed=a.seed,group_metric=a.group_metric)
    dest=write_evaluation(fresh_run_directory(Path(a.out)),result)
    print('Saved outer evaluation to',dest.resolve(),'status:',result[0]['status'])
    return 0 if result[0]['status'].startswith('COMPLETED') else 2

if __name__=='__main__':raise SystemExit(main())
