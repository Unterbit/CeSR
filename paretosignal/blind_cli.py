"""Train on labeled data, freeze the selected model, then evaluate another file."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from .blind_search import read_data, fit_search as fit_search_v12, evaluate, digest, row_fingerprints


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='action',required=True)
    tr=sp.add_parser('train',help='Training-only repeated CV and full-training refit')
    tr.add_argument('--data',required=True); tr.add_argument('--target'); tr.add_argument('--groups')
    tr.add_argument('--kind',required=True,choices=['tabular','signal_window'])
    tr.add_argument('--task',default='auto',choices=['auto','classification','regression'])
    tr.add_argument('--engine',default='nested',choices=['nested','v12'],help='Nested family selection, or the preserved v0.12 flat search')
    tr.add_argument('--metric',default='auto',choices=['auto','accuracy','balanced_accuracy','f1_macro','rmse','mae','r2'])
    tr.add_argument('--split',default='auto',choices=['auto','stratified','kfold','group','chronological'])
    tr.add_argument('--gap',type=int,default=0,help='Rows excluded between past training and future validation')
    tr.add_argument('--folds',type=int,default=5); tr.add_argument('--repeats',type=int,default=1)
    tr.add_argument('--inner-folds',type=int,default=3,help='Inner folds for nested procedure selection')
    tr.add_argument('--seed',type=int,default=42); tr.add_argument('--without-minirocket',action='store_true',help='Exclude MiniROCKET and MultiROCKET optional candidates')
    tr.add_argument('--out',required=True)
    ev=sp.add_parser('evaluate',help='Evaluate a frozen model without reselection')
    ev.add_argument('--model',required=True); ev.add_argument('--data',required=True)
    ev.add_argument('--target'); ev.add_argument('--groups'); ev.add_argument('--out',required=True)
    ev.add_argument('--allow-row-overlap',action='store_true',help='Keep known repeated feature rows in an official split and record the overlap')
    ev.add_argument('--published-accuracy',type=float); ev.add_argument('--published-rmse',type=float)
    ev.add_argument('--published-model'); ev.add_argument('--published-source')
    a=p.parse_args(argv)
    out=Path(a.out)
    if out.exists(): raise FileExistsError('Output path already exists: '+str(out))
    if a.action=='train':
        X,y,g,names=read_data(a.data,a.target,a.groups)
        if a.engine=='nested':
            from .robust_search import fit_search
            extra={'inner_folds':a.inner_folds}
        else:
            fit_search=fit_search_v12;extra={}
        model,report,rows=fit_search(X,y,kind=a.kind,task=a.task,metric=a.metric,groups=g,
            folds=a.folds,repeats=a.repeats,seed=a.seed,split=a.split,gap=a.gap,
            include_rocket=not a.without_minirocket,**extra)
        out.mkdir(parents=True,exist_ok=False)
        report['train_sha256']=digest(a.data); report['feature_names']=names
        joblib.dump({'estimator':model,'feature_names':names,'train_sha256':report['train_sha256'],
            'training_groups':None if g is None else sorted(set(str(v) for v in g)),
            'training_row_sha256':row_fingerprints(X),'train_rows':int(len(y)),
            'task':report['task'],'metric':report['metric'],'selected':report['selected'],
            'split':report['split'],'version':report['version'],'engine':a.engine},out/'model.joblib')
        (out/'search.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        rows.to_csv(out/'cv_predictions.csv',index=False)
        print('Selected:',report['selected'],'; saved',out)
        return 0
    bundle=joblib.load(a.model)
    if digest(a.data)==bundle['train_sha256']: raise ValueError('Test file is identical to training file')
    X,y,g,names=read_data(a.data,a.target,a.groups,bundle['feature_names'])
    if bundle['training_groups'] is not None:
        if g is None: raise ValueError('Training used groups; test requires --groups to check independence')
        if set(str(v) for v in g)&set(bundle['training_groups']): raise ValueError('Train and test groups overlap')
    overlap=None
    if 'training_row_sha256' in bundle:
        trained=set(bundle['training_row_sha256'])
        overlap=sum(h in trained for h in row_fingerprints(X))
        if overlap and not a.allow_row_overlap:
            raise ValueError(f'{overlap} test feature rows exactly match training rows; verify independence or explicitly use --allow-row-overlap for an established official protocol')
    report,pred=evaluate(bundle['estimator'],X,y,task=bundle.get('task'))
    if overlap: report['warnings'].append(f'{overlap} test feature rows exactly match training rows; overlap was explicitly allowed')
    report['test_feature_rows_matching_training']=overlap
    if a.published_accuracy is not None and a.published_rmse is not None:
        raise ValueError('Provide only the published metric matching this task')
    published=a.published_accuracy if a.published_accuracy is not None else a.published_rmse
    if published is not None:
        metric='accuracy' if a.published_accuracy is not None else 'rmse'
        if metric not in report or published<0 or (metric=='accuracy' and published>1) or not a.published_model or not a.published_source:
            raise ValueError('Published comparison requires a valid matching metric, model, and source')
        report['published_comparison']={'model':a.published_model,'source':a.published_source,
            'metric':metric,'published_value':published,'cesr_minus_published':report[metric]-published,
            'note':'Point comparison only; verify identical split, label definition, preprocessing, and protocol. No statistical superiority is established from a headline score.'}
    report.update(test_sha256=digest(a.data),train_sha256=bundle['train_sha256'],
        selected=bundle.get('selected'),note='Frozen-model test evaluation. Byte/row/group checks cannot establish all forms of independence.')
    out.mkdir(parents=True,exist_ok=False)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    pd.DataFrame({'row':range(len(y)),'truth':y,'prediction':pred}).to_csv(out/'predictions.csv',index=False)
    print(json.dumps(report,indent=2)); return 0

if __name__=='__main__': raise SystemExit(main())
