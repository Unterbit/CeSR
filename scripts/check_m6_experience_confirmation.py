"""Verify discovery-only experience from a synthetic confirmation run."""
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
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    with tempfile.TemporaryDirectory(prefix='confirmation-experience-',dir=out) as temp:
        path=Path(temp)/'experience.sqlite3'
        settings=SearchSettings(search_policy='adaptive_multifidelity',confirmation_mode='common_cv',confirmation_repeats=2,
            ensemble=False,selection_tolerance=0,time_budget_s=45,trial_timeout_s=12,max_trials=10,shortlist_size=5,
            finalists=2,folds=3,symbolic='off',signal_backends=False,experience_mode='read_write',experience_path=str(path),
            resume_mode='off',meta_routing='heuristic',lineage_id='synthetic-confirmation-development',
            candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')])
        started=time.monotonic()
        model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
        saved=model.save(Path(temp)/'model');elapsed=time.monotonic()-started
        if not np.array_equal(model.predict(X),load_bundle(saved).predict(X)):raise ValueError('Model reload mismatch.')
        audit=summarize_run(model.report_,model.leaderboard_,model.routing_)
        with closing(sqlite3.connect(path)) as db:
            rows=db.execute('select attempt_no,status,evidence_kind,score from trials where run_id=?',(model.experience_run_id_,)).fetchall()
            run=db.execute('select status,settings_json from runs where run_id=?',(model.experience_run_id_,)).fetchone()
            incumbents=db.execute('select count(*) from incumbents').fetchone()[0]
        trace={row['trial']:row for row in model.leaderboard_}
        if (run[0]!='complete' or json.loads(run[1])['confirmation_mode']!='common_cv' or incumbents or
                not rows or any(kind not in {'full_training_cv','screening_cv','not_evaluated','resource_only'} for _,_,kind,_ in rows) or
                any(status=='complete' and not np.isclose(score,trace[trial]['score']) for trial,status,_,score in rows)):
            raise ValueError('Experience ledger does not match discovery-only evidence.')
        report=model.report_;selected=report['selected_pipeline']['trial'];discovery=trace[selected]['score']
        if report['confirmation']['status']!='complete' or audit['selection']['confirmation_audit']['status']!='verified':
            raise ValueError('Confirmation did not complete with a verified audit.')
        evidence={kind:sum(row[2]==kind for row in rows) for kind in sorted({row[2] for row in rows})}
        summary={'kind':'synthetic_confirmation_experience_development','rows':len(y),'dataset_seed':21,
            'task':'classification','metric':'accuracy','budget_s':45,'max_trials':10,'folds':3,'confirmation_repeats':2,
            'selected_pipeline':report['selected_pipeline']['pipeline_id'],'discovery_score':discovery,
            'confirmation_score':report['validation_score'],'confirmation_status':report['confirmation']['status'],
            'experience_evidence_counts':evidence,'experience_trials':len(rows),'incumbents_written':incumbents,
            'incumbent_decision':report['experience']['incumbent']['decision'],'confirmation_scores_written_to_ledger':False,
            'audit_status':audit['selection']['confirmation_audit']['status'],'reload_predictions':len(model.predict(X)),
            'fit_and_save_elapsed_s':elapsed,'independent_test_used':False,
            'limitation':'Synthetic TRAIN-only integration check; no independent performance or transfer claim.'}
    (out/'receipt.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
