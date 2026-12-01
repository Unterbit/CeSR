"""Bounded synthetic development check for warm-start finalist confirmation."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from sklearn.datasets import make_classification
from paretosignal.automl import AutoML,SearchSettings,TaskSpec
from paretosignal.automl.artifacts import load_bundle
from paretosignal.automl.audits import summarize_run


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    path=args.out/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    def settings(**changes):
        data=dict(search_policy='adaptive_multifidelity',confirmation_mode='common_cv',confirmation_repeats=1,
            ensemble=False,selection_tolerance=0,time_budget_s=45,trial_timeout_s=12,max_trials=10,
            shortlist_size=5,finalists=3,folds=3,symbolic='off',signal_backends=False,threads_per_trial=1,
            experience_mode='read_write',experience_path=str(path),resume_mode='off',lineage_id='fixture-warm',
            candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')])
        data.update(changes);return SearchSettings(**data)
    initial=AutoML(task,settings(confirmation_mode='off')).fit(X,y)
    def incumbents():
        with closing(sqlite3.connect(path)) as db:
            return db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()
    before=incumbents()
    started=time.monotonic()
    model=AutoML(task,settings(resume_mode='warm_start')).fit(X,y)
    model.save(args.out/'model')
    verified=np.array_equal(model.predict(X),load_bundle(args.out/'model').predict(X))
    report=model.report_;confirmation=report['confirmation'];audit=summarize_run(report,model.leaderboard_,model.routing_)
    if (not before or before!=incumbents() or not verified or confirmation['status']!='complete' or
        not report['experience']['incumbent']['revalidated'] or
        confirmation['incumbent_trial'] not in confirmation['frozen_trials'] or
        audit['selection']['confirmation_audit']['status']!='verified'):
        raise ValueError('Warm confirmation evidence failed validation')
    result={'kind':'warm_confirmation_synthetic_development','rows':len(y),'seed':21,
        'search_allowance_s':45,'threads':1,'folds':3,'trials_limit':10,
        'initial_discovery_cv':initial.report_['validation_score'],
        'warm_confirmation_cv':report['validation_score'],'selected':report['selected_pipeline']['id'],
        'incumbent_revalidated':True,'incumbent_frozen':True,'incumbent_unchanged':True,
        'audit_verified':True,'reload_verified':True,'fit_save_wall_s':time.monotonic()-started,
        'independent_test_used':False,'limitation':'Different training folds; no independent performance or transfer claim.'}
    (args.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
