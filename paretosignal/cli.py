"""Command line interface: python -m paretosignal.cli --help"""
import argparse
from pathlib import Path
import json
import pandas as pd
import numpy as np
from .datasets import generate
from .engine import SearchEngine, Settings
from .plots import gallery, result_plot


def main(argv=None):
    parser=argparse.ArgumentParser(description='ParetoSignal: PySR + FLAML + resource-aware model selection')
    commands=parser.add_subparsers(dest='command',required=True)
    gen=commands.add_parser('generate',help='Generate synthetic data and a ground-truth manifest')
    gen.add_argument('--out',default='data')
    gen.add_argument('--n',type=int,default=480)
    gen.add_argument('--seed',type=int,default=42)
    run=commands.add_parser('run',help='Benchmark and select a model using unseen validation/test data')
    run.add_argument('--data',required=True,help='CSV path')
    run.add_argument('--target',default='target')
    run.add_argument('--groups',default=None,help='Optional group column for subject-independent splits')
    run.add_argument('--features',default=None,help='Comma-separated input feature column names (default: all but target/groups)')
    run.add_argument('--task',choices=['regression','classification'],default='regression')
    run.add_argument('--views',default='auto',help='raw,stats,fft,raw_fft,wavelet; use signal windows for transforms')
    run.add_argument('--backends',default='adaptive,flaml,pysr',help='sklearn,flaml,pysr,dtw')
    run.add_argument('--strict-backends',action='store_true',help='Fail rather than skip missing optional backends')
    run.add_argument('--out',default='results/run')
    run.add_argument('--seed',type=int,default=42)
    run.add_argument('--adaptive-seconds',type=float,default=45)
    run.add_argument('--adaptive-trials',type=int,default=35)
    run.add_argument('--input-kind',choices=['auto','tabular','signal_window'],default='auto')
    run.add_argument('--flaml-seconds',type=int,default=20)
    run.add_argument('--pysr-iterations',type=int,default=45)
    run.add_argument('--max-latency-ms',type=float,default=None)
    run.add_argument('--max-model-kb',type=float,default=None)
    run.add_argument('--error-tolerance',type=float,default=.05)
    args=parser.parse_args(argv)
    if args.command=='generate':
        m=generate(args.out,args.n,args.seed)
        dest=Path(args.out)
        gallery(dest,Path(args.out)/'ground_truth_gallery.png')
        print(f'Generated {len(m)} synthetic datasets in {dest.resolve()}')
        return
    df=pd.read_csv(args.data)
    if args.target not in df.columns: raise ValueError(f'Target not found: {args.target}')
    if args.features:
        feature_cols=[c.strip() for c in args.features.split(',')]
    else:
        feature_cols=[c for c in df.columns if c not in (args.target,args.groups)]
    if args.groups and args.groups not in df.columns:
        raise ValueError(f'Group column not found: {args.groups}')
    X=df[feature_cols].to_numpy(dtype=float)
    y=df[args.target].to_numpy()
    groups=df[args.groups].to_numpy() if args.groups else None
    st=Settings(task=args.task,backend_names=tuple(args.backends.split(',')),
                views=tuple(args.views.split(',')),seed=args.seed,
                adaptive_seconds=args.adaptive_seconds,adaptive_trials=args.adaptive_trials,input_kind=args.input_kind,
                flaml_seconds=args.flaml_seconds,pysr_iterations=args.pysr_iterations,
                max_latency_ms=args.max_latency_ms,max_model_kb=args.max_model_kb,
                error_tolerance=args.error_tolerance,
                strict_backends=args.strict_backends)
    eng=SearchEngine(st).fit(X,y,groups=groups)
    out=eng.save(args.out)
    (out/'feature_columns.json').write_text(json.dumps(feature_cols,indent=2))
    result_plot(eng,out/'pareto_plot.png')
    print(json.dumps(eng.summary(),indent=2))
    print('Files:',out.resolve())

if __name__=='__main__': main()
