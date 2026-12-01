"""Exercise frozen local neighbor evidence with training-only confirmation."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import numpy as np
    from sklearn.datasets import make_classification
    from paretosignal.automl import AutoML, SearchSettings, TaskSpec, load_bundle
    from paretosignal.automl.audits import summarize_run
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    source_X,source_y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=7)
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    with tempfile.TemporaryDirectory(prefix='neighbor-confirmation-',dir=out) as temp:
        path=Path(temp)/'experience.sqlite3'
        def settings(**overrides):
            values=dict(search_policy='adaptive_multifidelity',confirmation_mode='common_cv',confirmation_repeats=1,
                ensemble=False,selection_tolerance=0,time_budget_s=45,trial_timeout_s=12,max_trials=10,shortlist_size=5,
                finalists=2,folds=3,symbolic='off',signal_backends=False,experience_mode='read_write',experience_path=str(path),
                resume_mode='off',meta_routing='neighbors',lineage_id='fixture-target',threads_per_trial=1,
                candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')])
            values.update(overrides);return SearchSettings(**values)
        source=AutoML(task,settings(confirmation_mode='off',meta_routing='heuristic',lineage_id='fixture-source')).fit(source_X,source_y)
        with closing(sqlite3.connect(path)) as db:
            before=db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()
        arms=[]
        for label,excluded in (('excluded',['fixture-source']),('available',[])):
            started=time.monotonic();model=AutoML(task,settings(excluded_lineages=excluded)).fit(X,y)
            saved=model.save(Path(temp)/label);elapsed=time.monotonic()-started
            if not np.array_equal(model.predict(X),load_bundle(saved).predict(X)):raise ValueError('Model reload mismatch.')
            audit=summarize_run(model.report_,model.leaderboard_,model.routing_);report=model.report_
            if report['confirmation']['status']!='complete' or audit['selection']['confirmation_audit']['status']!='verified':
                raise ValueError('Confirmation did not complete with a verified audit.')
            arms.append({'mode':label,'transfer_lineages':report['experience']['transfer_lineages'],
                'pipelines_with_history':sum(row['history_datasets']>0 for row in model.routing_),
                'selected_pipeline':report['selected_pipeline']['pipeline_id'],'confirmation_score':report['validation_score'],
                'confirmation_status':report['confirmation']['status'],'audit_status':audit['selection']['confirmation_audit']['status'],
                'incumbent_decision':report['experience']['incumbent']['decision'],'fit_and_save_elapsed_s':elapsed,
                'reload_predictions':len(model.predict(X))})
        with closing(sqlite3.connect(path)) as db:
            after=db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()
            confirmation_rows=db.execute("select count(*) from trials where evidence_kind like '%confirmation%'").fetchone()[0]
        if before!=after or confirmation_rows or arms[0]['transfer_lineages']!=0 or arms[1]['transfer_lineages']!=1:
            raise ValueError('Prior exclusion, ledger or incumbent verification failed.')
        summary={'kind':'synthetic_neighbor_confirmation_development','source_seed':7,'target_seed':21,
            'task':'classification','metric':'accuracy','rows_per_dataset':120,'budget_s':45,'max_trials':10,
            'folds':3,'threads':1,'source_completed_full_cv':sum(row['status']=='complete' and row['stage']!='screen' for row in source.leaderboard_),
            'arms':arms,'incumbents_unchanged':True,'confirmation_rows_in_ledger':confirmation_rows,'independent_test_used':False,
            'limitation':'Related synthetic generator variants with fixture lineage labels; this checks exclusion mechanics, not independent transfer or performance.'}
    (out/'receipt.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
