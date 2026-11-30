"""Evaluate the selected search procedure on ECG200's published test split.

Obtain the two .ts files yourself from the Zenodo reference below. All model
selection uses only TRAIN; TEST is evaluated once on the selected model. The
archive does not expose patient IDs, so no patient-independence is claimed.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from paretosignal.workbench import Workbench,WorkbenchSettings,metrics_for
from paretosignal.output_paths import fresh_run_directory


def read_ts(path):
    lines=Path(path).read_text(encoding='utf-8-sig').splitlines();started=False;rows=[];labels=[]
    for line in lines:
        line=line.strip()
        if not line or line.startswith('#'):continue
        if not started:
            if line.lower()=='@data':started=True
            continue
        parts=line.rsplit(':',1)
        if len(parts)!=2:raise ValueError('Expected univariate ECG200 .ts format')
        vals=np.asarray([float(v) for v in parts[0].split(',')],dtype=float)
        if len(vals)!=96 or not np.isfinite(vals).all():raise ValueError('Expected 96 finite values per beat')
        rows.append(vals);labels.append(parts[1].strip())
    if not rows:raise ValueError('No ECG200 data rows found')
    return np.stack(rows),np.asarray(labels)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',required=True);p.add_argument('--test',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    x,y=read_ts(a.train);xt,yt=read_ts(a.test)
    if len(x)!=100 or len(xt)!=100:raise ValueError('Expected the official 100/100 ECG200 split')
    if set(np.unique(y))!=set(np.unique(yt)):raise ValueError('Train/test class mismatch')
    s=WorkbenchSettings(task='classification',backend_names=('sklearn',),views=('stats','fft','autocorr','timefreq'),
        input_kind='signal_window',selection_policy='best_accuracy',profile_repeats=3,seed=42)
    e=Workbench(s).fit(x,y,feature_columns=[f's_{i:03}' for i in range(96)])
    root=fresh_run_directory(Path(a.out));e.save(root/'train_selection')
    pred=e.selected_.estimator.predict(xt)
    metrics=metrics_for('classification',yt,pred)
    classes,counts=np.unique(y,return_counts=True)
    majority=classes[np.argmax(counts)]
    baseline=metrics_for('classification',yt,np.full(len(yt),majority,dtype=y.dtype))
    labels=np.unique(np.concatenate([yt,pred]));cm=confusion_matrix(yt,pred,labels=labels)
    report={'dataset':'UCR/UEA ECG200','data_source':'https://doi.org/10.5281/zenodo.11186675',
        'protocol':'Search and selection used only official 100 training series; official 100 test series evaluated once on selected model.',
        'train_size':len(x),'test_size':len(xt),'train_classes':{str(v):int((y==v).sum()) for v in np.unique(y)},
        'selected':e.selected_.label,'backend':e.selected_.backend,'view':e.selected_.view,
        'validation_error':e.selected_.val_error,'selection_status':e.selection_status,'test_metrics':metrics,
        'training_majority_label':str(majority),'majority_baseline_test_metrics':baseline,
        'confusion_labels':labels.tolist(),'test_confusion_matrix':cm.tolist(),
        'limitation':'The archive provides no patient identifiers here; this is not evidence of independent patients, external clinical validation, or clinically safe performance. This public test set can be overused.'}
    (root/'benchmark_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
