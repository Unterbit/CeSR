"""Headless full error-analysis interface.

Examples:
python -m paretosignal.workbench_cli generate --out benchmarks
python -m paretosignal.workbench_cli run --data benchmarks/quadratic.csv --features x \
  --target target --truth ground_truth_target --backends sklearn,flaml,pysr --out reports/quadratic
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .synthetic import generate_reference
from .workbench import Workbench,WorkbenchSettings


def parser_spec():
    p=argparse.ArgumentParser(description='CeSR: complete model discovery and resource/error analysis')
    subs=p.add_subparsers(dest='action',required=True)
    gen=subs.add_parser('generate',help='Write reproducible labeled datasets including noiseless ground truth')
    gen.add_argument('--out',default='benchmarks');gen.add_argument('--n',type=int,default=500)
    gen.add_argument('--seed',type=int,default=42);gen.add_argument('--noise',type=float,default=.025)
    r=subs.add_parser('run',help='Fit candidates, select by validation, report held-out diagnostics')
    r.add_argument('--data',required=True);r.add_argument('--target',default='target')
    r.add_argument('--truth',default=None,help='Optional noiseless target column (regression only)')
    r.add_argument('--groups',default=None,help='Optional subject/session id column')
    r.add_argument('--features',default=None,help='Comma-separated numeric feature column names')
    r.add_argument('--formula',default=None,help='Ground-truth equation string, DOCUMENTATION ONLY')
    r.add_argument('--task',choices=['regression','classification'],default='regression')
    r.add_argument('--views',default='auto');r.add_argument('--backends',default='adaptive,flaml,pysr')
    r.add_argument('--adaptive-seconds',type=float,default=45)
    r.add_argument('--adaptive-trials',type=int,default=35)
    r.add_argument('--adaptive-top-k',type=int,default=5)
    r.add_argument('--inner-folds',type=int,default=3)
    r.add_argument('--impute-missing',action='store_true',help='Median imputation fit within each training fold; tabular raw only')
    r.add_argument('--metric',choices=['balanced_accuracy','accuracy','f1_macro','sensitivity','specificity'],default='balanced_accuracy')
    r.add_argument('--positive-label',default=None)
    r.add_argument('--min-sensitivity',type=float,default=None)
    r.add_argument('--min-specificity',type=float,default=None)
    r.add_argument('--input-kind',choices=['auto','tabular','signal_window'],default='auto')
    r.add_argument('--flaml-seconds',type=int,default=30)
    r.add_argument('--pysr-iterations',type=int,default=45)
    r.add_argument('--pysr-seeds',type=int,default=1,help='Independent searches per view; time budget applies to each seed')
    r.add_argument('--pysr-maxsize',type=int,default=22)
    r.add_argument('--pysr-preset',choices=['general','polynomial'],default='general')
    r.add_argument('--pysr-timeout-seconds',type=int,default=120)
    r.add_argument('--max-pysr-features',type=int,default=8)
    r.add_argument('--max-validation-rmse',type=float,default=None)
    r.add_argument('--min-balanced-accuracy',type=float,default=None)
    r.add_argument('--min-accuracy',type=float,default=None,help='Minimum validation accuracy, e.g. 0.95')
    r.add_argument('--max-latency-ms',type=float,default=None)
    r.add_argument('--max-model-kib',type=float,default=None)
    r.add_argument('--max-train-seconds',type=float,default=None)
    r.add_argument('--selection-policy',choices=['fastest_near_best','smallest_near_best','best_accuracy'],default='fastest_near_best')
    r.add_argument('--error-tolerance',type=float,default=.05)
    r.add_argument('--split-strategy',choices=['random','chronological'],default='random')
    r.add_argument('--embargo-rows',type=int,default=0)
    r.add_argument('--validation-fraction',type=float,default=.20)
    r.add_argument('--test-fraction',type=float,default=.20)
    r.add_argument('--seed',type=int,default=42);r.add_argument('--repeat',type=int,default=1)
    r.add_argument('--strict-backends',action='store_true');r.add_argument('--audit-all-test-models',action='store_true')
    r.add_argument('--out',default='reports/cli_run')
    return p


def main(argv=None):
    args=parser_spec().parse_args(argv)
    if args.action=='generate':
        meta=generate_reference(args.out,args.n,args.seed,args.noise)
        print('Generated',len(meta),'ground-truth benchmark datasets in',Path(args.out).resolve())
        return 0
    # Direct workbench runs reserve a fresh output folder. The goal adapter
    # creates a manifest first; it passes an explicitly reserved empty run.
    from .output_paths import fresh_run_directory
    out_path=Path(args.out)
    if out_path.exists() and any(p.name not in ('interpreted_goal.json','dataset_profile.json') for p in out_path.iterdir()):
        new_out=fresh_run_directory(out_path)
        print('Existing output preserved; writing new run to',new_out)
        args.out=str(new_out)
    df=pd.read_csv(args.data)
    special=[args.target,args.truth,args.groups]
    feat=args.features.split(',') if args.features else [c for c in df.columns if c not in special]
    feat=[f.strip() for f in feat]
    if len(set(feat))!=len(feat):raise ValueError('Duplicate feature columns')
    if set(feat)&{c for c in special if c is not None}:raise ValueError('Target, ground truth and group columns cannot be input features')
    for col in feat+[x for x in special if x is not None]:
        if col not in df.columns:raise ValueError(f'Missing column: {col}')
    if args.task=='regression' and (args.min_balanced_accuracy is not None or args.min_accuracy is not None or args.min_sensitivity is not None or args.min_specificity is not None):
        raise ValueError('min-balanced-accuracy only applies to classification')
    if args.task=='classification' and args.max_validation_rmse is not None:
        raise ValueError('max-validation-rmse only applies to regression')
    X=df[feat].to_numpy(dtype=float)
    y=df[args.target].to_numpy()
    if args.task=='regression':y=y.astype(float)
    groups=df[args.groups].to_numpy() if args.groups else None
    truth=df[args.truth].to_numpy(dtype=float) if args.truth else None
    rows=[]
    for trial in range(args.repeat):
        st=WorkbenchSettings(task=args.task,views=tuple(args.views.split(',')),
          backend_names=tuple(args.backends.split(',')),
          adaptive_seconds=args.adaptive_seconds,adaptive_trials=args.adaptive_trials,
          adaptive_top_k=args.adaptive_top_k,input_kind=args.input_kind,inner_folds=args.inner_folds,
          classification_metric=args.metric,positive_label=args.positive_label,impute_missing=args.impute_missing,
          flaml_seconds=args.flaml_seconds,pysr_iterations=args.pysr_iterations,pysr_timeout_seconds=args.pysr_timeout_seconds,pysr_seed_count=args.pysr_seeds,pysr_maxsize=args.pysr_maxsize,pysr_operator_preset=args.pysr_preset,
          max_pysr_features=args.max_pysr_features,
          max_validation_error=args.max_validation_rmse,
          min_balanced_accuracy=args.min_balanced_accuracy,min_accuracy=args.min_accuracy,
          min_sensitivity=args.min_sensitivity,min_specificity=args.min_specificity,
          max_latency_ms=args.max_latency_ms,max_model_kb=args.max_model_kib,
          max_training_seconds=args.max_train_seconds,
          selection_policy=args.selection_policy,error_tolerance=args.error_tolerance,
          validation_fraction=args.validation_fraction,test_fraction=args.test_fraction,
          seed=args.seed+trial,strict_backends=args.strict_backends,
          split_strategy=args.split_strategy,embargo_rows=args.embargo_rows,
          audit_all_test_models=args.audit_all_test_models,max_rows=1000000)
        engine=Workbench(st).fit(X,y,groups=groups,ground_truth=truth,
                                   feature_columns=feat,formula=args.formula)
        output=Path(args.out)/f'seed_{st.seed}'
        engine.save(output)
        from .plots import result_plot
        try:result_plot(engine,output/'pareto_plot.png')
        except Exception:pass
        summary=engine.summary()
        print('Seed',st.seed,'status:',summary['selection_status'],'model:',summary['selected'],
              'validation:',round(summary['validation_error'],6),'test:',round(summary['test_error'],6))
        row={'seed':st.seed,'status':summary['selection_status'],'selected':summary['selected'],
             'backend':summary['backend'],'view':summary['view'],
             'validation_error':summary['validation_error'],'test_error':summary['test_error'],
             'batch_ms_per_row':summary['latency_ms_per_sample_batched']}
        if truth is not None:row['noiseless_rmse']=summary['test_metrics']['rmse_vs_noiseless_truth']
        rows.append(row)
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'run_summary.csv',index=False)
    print('Wrote reports to',dest.resolve())
    return 0

if __name__=='__main__':raise SystemExit(main())
