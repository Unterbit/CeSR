"""A deliberately limited text-to-settings adapter, with explicit dataset schema."""
import argparse
import json
import re
from pathlib import Path
from .workbench_cli import main as run_workbench


def parse_goal(text):
    text=text.lower()
    classification=bool(re.search(r'\b(classif\w*|diagnos\w*)\b',text))
    regression=bool(re.search(r'\b(regress\w*|predict\s+(a\s+)?(continuous|numeric))\b',text))
    if classification==regression:
        raise ValueError('State exactly one task: classifier/classification or regression.')
    if classification and re.search(r'\b(at most|maximum|no more than|below|less than)\b',text):
        raise ValueError('Upper-bound classification constraints are not supported by the text adapter.')
    accuracy=re.search(r'(\d+(?:\.\d+)?)\s*%\s*(?:accurate|accuracy)',text)
    rmse=re.search(r'(?:rmse)\s*(?:<=|<|at most|of)?\s*(\d+(?:\.\d+)?)',text)
    if classification and rmse or regression and accuracy:
        raise ValueError('The requested metric does not match the task.')
    def percent_metric(name):
        m=re.search(r'(\d+(?:\.\d+)?)\s*%\s*'+name+r'\b',text)
        if re.search(r'\b'+name+r'\b',text) and not m:
            raise ValueError(f'State {name} as a percentage before the metric, e.g. 95% {name}.')
        return float(m.group(1))/100 if m else None
    sensitivity=percent_metric('sensitivity')
    specificity=percent_metric('specificity')
    if regression and (sensitivity is not None or specificity is not None): raise ValueError('Sensitivity and specificity require classification.')
    if re.search(r'\b(recall|precision|f1|auc|latency|memory)\b',text):
        raise ValueError('This text adapter does not support that constraint; use explicit workbench settings.')
    for value in (sensitivity,specificity):
        if value is not None and not 0<=value<=1: raise ValueError('Percentages must be between 0% and 100%.')
    return {'task':'classification' if classification else 'regression',
            'min_accuracy':float(accuracy.group(1))/100 if accuracy else None,
            'min_sensitivity':sensitivity,'min_specificity':specificity,
            'max_rmse':float(rmse.group(1)) if rmse else None,
            'original_goal':text}


def main(argv=None):
    p=argparse.ArgumentParser(description='Translate a limited goal into an auditable search. Supply actual labeled CSV data and columns.')
    p.add_argument('--goal',required=True);p.add_argument('--data',required=True);p.add_argument('--target',required=True)
    p.add_argument('--features',help='Comma-separated numeric columns in order; omitted = infer numeric inputs and exclude obvious IDs')
    p.add_argument('--groups');p.add_argument('--positive-label');p.add_argument('--impute-missing',action='store_true');p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--input-kind',choices=['tabular','signal_window'],required=True)
    p.add_argument('--split-strategy',choices=['random','chronological'],default='random');p.add_argument('--embargo-rows',type=int,default=0)
    p.add_argument('--backends',default='adaptive,symbolic,sklearn',help='Optional: add flaml,pysr,dtw when installed and appropriate')
    p.add_argument('--adaptive-seconds',type=float,default=45);p.add_argument('--adaptive-trials',type=int,default=35)
    p.add_argument('--pysr-seeds',type=int,default=1);p.add_argument('--pysr-maxsize',type=int,default=22);p.add_argument('--pysr-preset',choices=['general','polynomial'],default='general');p.add_argument('--pysr-iterations',type=int,default=45);p.add_argument('--pysr-timeout-seconds',type=int,default=120)
    p.add_argument('--max-pysr-features',type=int,default=8)
    p.add_argument('--out',required=True)
    args=p.parse_args(argv); goal=parse_goal(args.goal)
    if (goal['min_sensitivity'] is not None or goal['min_specificity'] is not None) and args.positive_label is None:
        raise ValueError('Specify --positive-label to define the positive class for sensitivity/specificity.')
    if goal['min_accuracy'] is not None and not 0<=goal['min_accuracy']<=1:raise ValueError('Accuracy must be between 0% and 100%.')
    import pandas as pd
    from .profile import profile_dataset
    dataset=pd.read_csv(args.data)
    if args.target not in dataset:raise ValueError(f'Target {args.target!r} not found')
    if args.groups and args.groups not in dataset:raise ValueError(f'Group column {args.groups!r} not found')
    if args.groups is None:
        possible=[]
        for col in dataset.columns:
            if str(col).lower() in ('subject','subject_id','patient','patient_id','participant_id','group','group_id','recording_id') and dataset[col].duplicated().any():
                possible.append(str(col))
        if possible:raise ValueError('Repeated subject/record identifiers detected; specify the correct independent --groups column: '+', '.join(possible))
    if args.features is None:
        exclude={args.target,args.groups,None}
        for col in dataset.columns:
            name=str(col).lower()
            if name in ('id','subject','subject_id','patient','patient_id','participant_id','group','group_id','recording_id','ground_truth_target','noiseless_target','truth_noiseless','target','label','diagnosis','class','outcome') or name.endswith('_id'):
                exclude.add(col)
        fields=[c for c in dataset.columns if c not in exclude]
        non_numeric=[c for c in fields if not pd.api.types.is_numeric_dtype(dataset[c])]
        if non_numeric:raise ValueError('Categorical/text columns require explicit handling; specify numeric --features or preprocess: '+', '.join(non_numeric))
        duplicates=[c for c in fields if dataset[c].equals(dataset[args.target])]
        if duplicates:raise ValueError('Input exactly duplicates target; remove suspected leakage: '+', '.join(duplicates))
        if not fields:raise ValueError('No numeric input features could be inferred')
        args.features=','.join(fields)
        print('Automatically inferred numeric features:',args.features)
    backend_names=args.backends
    if goal['task']=='regression' and args.backends=='adaptive,symbolic,sklearn': backend_names+=',pysr'
    if args.input_kind=='signal_window' and goal['task']=='classification' and args.backends=='adaptive,symbolic,sklearn': backend_names+=',dtw'
    command=['run','--data',args.data,'--target',args.target,'--features',args.features,'--task',goal['task'],
             '--input-kind',args.input_kind,'--backends',backend_names,'--split-strategy',args.split_strategy,
             '--embargo-rows',str(args.embargo_rows),'--adaptive-seconds',str(args.adaptive_seconds),
             '--adaptive-trials',str(args.adaptive_trials),'--pysr-iterations',str(args.pysr_iterations),
             '--pysr-seeds',str(args.pysr_seeds),'--pysr-maxsize',str(args.pysr_maxsize),'--pysr-preset',args.pysr_preset,'--pysr-timeout-seconds',str(args.pysr_timeout_seconds),'--max-pysr-features',str(args.max_pysr_features),'--out',args.out]
    command.extend(['--inner-folds',str(args.inner_folds)])
    if args.impute_missing:command.append('--impute-missing')
    if args.groups:command.extend(['--groups',args.groups])
    if args.positive_label is not None:command.extend(['--positive-label',args.positive_label])
    if goal['min_sensitivity'] is not None:command.extend(['--min-sensitivity',str(goal['min_sensitivity'])])
    if goal['min_specificity'] is not None:command.extend(['--min-specificity',str(goal['min_specificity'])])
    if goal['min_sensitivity'] is not None:command.extend(['--metric','sensitivity'])
    elif goal['min_accuracy'] is not None:command.extend(['--metric','accuracy'])
    elif goal['min_specificity'] is not None:command.extend(['--metric','specificity'])
    if goal['min_accuracy'] is not None:command.extend(['--min-accuracy',str(goal['min_accuracy'])])
    if goal['max_rmse'] is not None:command.extend(['--max-validation-rmse',str(goal['max_rmse'])])
    print('Interpreted goal:',json.dumps(goal));print('Input schema:',json.dumps({'target':args.target,'features':args.features,'groups':args.groups,'input_kind':args.input_kind}))
    from .output_paths import fresh_run_directory
    path=fresh_run_directory(args.out)
    if str(path)!=args.out: print('Existing output preserved; writing new run to',path)
    args.out=str(path)
    command[command.index('--out')+1]=str(path)
    path.mkdir(parents=True,exist_ok=True)
    (path/'dataset_profile.json').write_text(json.dumps(profile_dataset(dataset,target=args.target,groups=args.groups),indent=2),encoding='utf-8')
    (path/'interpreted_goal.json').write_text(json.dumps({'goal':goal,'schema':vars(args)},indent=2),encoding='utf-8')
    return run_workbench(command)

if __name__=='__main__':raise SystemExit(main())
