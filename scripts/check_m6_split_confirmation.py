#!/usr/bin/env python3
"""Bounded development checks for chronological and grouped confirmation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from paretosignal.automl import AutoML, SearchSettings, TaskSpec, load_bundle
from paretosignal.automl.audits import summarize_run

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    out=parser.parse_args().out.expanduser().absolute()
    if out.exists() or out.is_symlink() or any(p.is_symlink() for p in out.parents if p.exists()):
        raise ValueError('Choose a new safe output directory')
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'.local-validation'):
        raise ValueError('Repository-local output must be under .local-validation')
    out.mkdir(parents=True)
    rng=np.random.default_rng(91);X=rng.normal(size=(120,5));labels=np.tile([0,1],60);X[:,0]+=labels*.7
    X=pd.DataFrame(X,columns=[f'feature_{i}' for i in range(5)])
    groups=np.repeat(np.arange(30),4);group_offsets=rng.normal(scale=.3,size=30)
    regression=X['feature_0'].to_numpy()-.3*X['feature_1'].to_numpy()+group_offsets[groups]
    datasets=[('time_classification',TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='time',gap=1),
               labels,None,np.arange(120),('logistic','decision_tree','gaussian_nb','lda','qda')),
              ('group_regression',TaskSpec(task='regression',input_kind='tabular',metric='rmse',split='group'),
               regression,groups,None,('ridge','decision_tree','huber','elastic_net','bayesian_ridge')),
              ('group_classification',TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='group'),
               labels,groups,None,('logistic','decision_tree','gaussian_nb','lda','qda')),
              ('time_regression',TaskSpec(task='regression',input_kind='tabular',metric='rmse',split='time',gap=1),
               regression,None,np.arange(120),('ridge','decision_tree','huber','elastic_net','bayesian_ridge'))]
    result={'scope':'synthetic development TRAIN-CV; no independent test; score protocols differ',
            'matching':{'budget_s':35,'max_trials':10,'folds':3,'seed':42,'threads':1,'repeats':2},'runs':[]}
    for name,task,y,group,time_values,families in datasets:
        ids=[f'{task.task}.tabular.raw.{family}' for family in families]
        for mode in ('off','common_cv'):
            settings=SearchSettings(search_policy='adaptive_multifidelity',confirmation_mode=mode,confirmation_repeats=2,
                time_budget_s=35,trial_timeout_s=10,max_trials=10,shortlist_size=5,anchor_count=2,finalists=2,
                folds=3,candidate_ids=ids,symbolic='off',signal_backends=False,ensemble=False,seed=42,threads_per_trial=1)
            start=time.monotonic();model=AutoML(task,settings).fit(X,y,groups=group,times=time_values)
            path=model.save(out/f'{name}-{mode}');elapsed=time.monotonic()-start
            if not np.array_equal(model.predict(X),load_bundle(path).predict(X)):
                raise RuntimeError('Model reload mismatch')
            report=model.report_;audit=summarize_run(report,model.leaderboard_,model.routing_)
            if mode=='common_cv' and (report['confirmation']['status']!='complete' or
                    audit['selection']['confirmation_audit']['status']!='verified'):
                raise RuntimeError('Confirmation did not complete with a verified audit')
            for protocol in report['confirmation'].get('protocols',[]):
                for fold in protocol['membership']:
                    train,valid=fold['train'],fold['validation']
                    if group is not None and not set(group[train]).isdisjoint(set(group[valid])):
                        raise RuntimeError('Group overlap')
                    if time_values is not None and max(train)+task.gap>=min(valid):
                        raise RuntimeError('Chronological boundary violated')
            result['runs'].append({'dataset':name,'mode':mode,'selected':report['selected_pipeline']['id'],
                'score':report['validation_score'],'score_kind':report['validation_score_kind'],
                'confirmation_status':report['confirmation']['status'],
                'protocols':[{'rule':p['rule'],'time_test_size':p['time_test_size']} for p in report['confirmation'].get('protocols',[])],
                'trials':report['search']['n_trials'],'fit_and_save_s':elapsed,'reload_verified':True,
                'test_data_used_for_selection':report['test_data_used_for_selection']})
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
