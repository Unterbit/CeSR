#!/usr/bin/env python3
"""Compare opt-in confirmation with discovery-only on synthetic development data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from paretosignal.automl import AutoML, SearchSettings, TaskSpec, load_bundle
from paretosignal.automl.audits import summarize_run

ROOT = Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path)
    out=p.parse_args().out.expanduser().absolute()
    if out.exists() or out.is_symlink() or any(x.is_symlink() for x in out.parents if x.exists()):
        raise ValueError('Choose a new safe output directory')
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'.local-validation'):
        raise ValueError('Repository-local output must be under .local-validation')
    out.mkdir(parents=True)
    ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')]
    results={'scope':'synthetic development TRAIN-CV only; confirmation and discovery scores use different folds',
             'matching':{'budget_s':35,'max_trials':10,'folds':3,'seed':42,'threads':1,'candidate_ids':ids},'runs':[]}
    for data_seed, separation in ((31,.8),(103,1.3)):
        X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,
                                class_sep=separation,random_state=data_seed)
        X=pd.DataFrame(X,columns=[f'feature_{i}' for i in range(5)])
        for mode in ('off','common_cv'):
            settings=SearchSettings(search_policy='adaptive_multifidelity',confirmation_mode=mode,confirmation_repeats=2,
                time_budget_s=35,trial_timeout_s=10,max_trials=10,shortlist_size=5,anchor_count=2,finalists=2,
                folds=3,candidate_ids=ids,symbolic='off',signal_backends=False,ensemble=False,seed=42,threads_per_trial=1)
            start=time.monotonic()
            model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
            path=model.save(out/f'{data_seed}-{mode}');elapsed=time.monotonic()-start
            if not np.array_equal(model.predict(X),load_bundle(path).predict(X)):
                raise RuntimeError('Model reload mismatch')
            report=model.report_; audit=summarize_run(report,model.leaderboard_,model.routing_)
            if report['confirmation']['status']=='complete' and audit['selection']['confirmation_audit']['status']!='verified':
                raise RuntimeError('Confirmation audit failed')
            selected=next(row for row in model.leaderboard_ if row['trial']==report['selected_pipeline']['trial'])
            results['runs'].append({'dataset_seed':data_seed,'class_sep':separation,'confirmation_mode':mode,
                'selected':report['selected_pipeline']['id'],'discovery_cv_selected':selected['score'],
                'reported_score':report['validation_score'],'reported_score_kind':report['validation_score_kind'],
                'confirmation_status':report['confirmation']['status'], 'confirmation_reason':report['confirmation'].get('reason'),
                'confirmation_attempts':len(report['confirmation']['attempts']),
                'search_trials_including_confirmation':report['search']['n_trials'],'fit_and_save_s':elapsed,
                'reload_verified':True,'test_data_used_for_selection':report['test_data_used_for_selection']})
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
