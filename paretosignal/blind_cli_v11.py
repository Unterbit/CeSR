"""Train on one file, freeze the selected model; evaluate on another file."""
import argparse,json
from pathlib import Path
import joblib
import pandas as pd
from .blind_search_v11 import read_data,fit_search,evaluate,digest

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='action',required=True)
 tr=sp.add_parser('train',help='Training data only: repeated CV and refit')
 tr.add_argument('--data',required=True);tr.add_argument('--target');tr.add_argument('--groups');tr.add_argument('--kind',required=True,choices=['tabular','signal_window']);tr.add_argument('--metric',default='accuracy',choices=['accuracy','balanced_accuracy','f1_macro']);tr.add_argument('--folds',type=int,default=5);tr.add_argument('--repeats',type=int,default=2);tr.add_argument('--seed',type=int,default=42);tr.add_argument('--without-minirocket',action='store_true');tr.add_argument('--out',required=True)
 ev=sp.add_parser('evaluate',help='Evaluate previously frozen model; never reselect')
 ev.add_argument('--model',required=True);ev.add_argument('--data',required=True);ev.add_argument('--target');ev.add_argument('--groups');ev.add_argument('--out',required=True);ev.add_argument('--published-accuracy',type=float);ev.add_argument('--published-model');ev.add_argument('--published-source')
 a=p.parse_args(argv)
 if a.action=='train':
  X,y,g,names=read_data(a.data,a.target,a.groups);model,report,rows=fit_search(X,y,kind=a.kind,metric=a.metric,groups=g,folds=a.folds,repeats=a.repeats,seed=a.seed,include_rocket=not a.without_minirocket)
  out=Path(a.out);out.mkdir(parents=True,exist_ok=False);report['train_sha256']=digest(a.data);report['feature_names']=names
  joblib.dump({'estimator':model,'feature_names':names,'train_sha256':report['train_sha256'],'training_groups':None if g is None else sorted(set(str(v) for v in g)), 'train_rows':int(len(y))},out/'model.joblib')
  (out/'search.json').write_text(json.dumps(report,indent=2));rows.to_csv(out/'cv_predictions.csv',index=False)
  print('Selected:',report['selected'],'; saved',out);return 0
 bundle=joblib.load(a.model)
 if digest(a.data)==bundle['train_sha256']:raise ValueError('Test file is identical to training file')
 X,y,g,names=read_data(a.data,a.target,a.groups,bundle['feature_names'])
 if bundle['training_groups'] is not None:
  if g is None:raise ValueError('Training used groups; test requires --groups to check independence')
  if set(str(v) for v in g)&set(bundle['training_groups']):raise ValueError('Train and test groups overlap')
 report,pred=evaluate(bundle['estimator'],X,y)
 if a.published_accuracy is not None:
  if not 0<=a.published_accuracy<=1 or not a.published_model or not a.published_source:raise ValueError('Published comparison requires an accuracy in [0,1], model name and source')
  report['published_comparison']={'model':a.published_model,'source':a.published_source,'published_accuracy':a.published_accuracy,'absolute_accuracy_difference':report['accuracy']-a.published_accuracy,'note':'Point estimates only; verify matching split, preprocessing and protocol. This does not establish statistical superiority.'}
 report['test_sha256']=digest(a.data);report['train_sha256']=bundle['train_sha256'];report['note']='One fixed-model test evaluation; identical-file and provided-group checks do not prove independence.'
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'evaluation.json').write_text(json.dumps(report,indent=2));pd.DataFrame({'row':range(len(y)),'truth':y,'prediction':pred}).to_csv(out/'predictions.csv',index=False)
 print(json.dumps(report,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
