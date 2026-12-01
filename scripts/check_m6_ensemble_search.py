"""Compare two synthetic TRAIN-only search workflows under declared budgets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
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

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,help='New directory for a sanitized synthetic receipt')
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=24)
    arms=[]
    with tempfile.TemporaryDirectory(prefix='ensemble-search-',dir=out) as temp:
        for enabled in (False,True):
            settings=SearchSettings(search_policy='adaptive_multifidelity',confirmation_mode='common_cv',
                confirmation_ensemble=enabled,confirmation_repeats=1,ensemble=enabled,selection_tolerance=0,
                time_budget_s=60,trial_timeout_s=15,max_trials=12,shortlist_size=5,finalists=3,folds=3,
                candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')],
                symbolic='off',signal_backends=False,threads_per_trial=1,seed=42)
            started=time.monotonic()
            model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
            saved=model.save(Path(temp)/('ensemble' if enabled else 'single'))
            elapsed=time.monotonic()-started
            reloaded=load_bundle(saved)
            if not np.array_equal(model.predict(X),reloaded.predict(X)):
                raise RuntimeError('Selected model reload predictions differ.')
            audit=summarize_run(model.report_,model.leaderboard_,model.routing_)
            if audit['selection']['confirmation_audit']['status'] != 'verified':
                raise RuntimeError('Confirmation audit failed: '+str(audit['selection']['confirmation_audit']))
            report=model.report_;confirmation=report['confirmation']
            arms.append({'mode':'nested_ensemble' if enabled else 'single_model',
                'selected_pipeline':report['selected_pipeline']['pipeline_id'],'score':report['validation_score'],
                'score_kind':report['validation_score_kind'],'confirmation_status':confirmation['status'],
                'frozen_candidates':[{'pipeline_id':row['pipeline_id'],'score':row['score']} for row in confirmation['candidates']],
                'ensemble_candidate_status':confirmation.get('ensemble_candidate_status'),
                'ensemble_refit_accepted':confirmation.get('ensemble_refit',{}).get('accepted'),
                'trial_attempts':report['search']['n_trials'],'confirmation_accounting':report['search']['stages']['confirmation'],
                'fit_and_save_elapsed_s':elapsed,'search_elapsed_s':report['search']['elapsed_s'],
                'peak_worker_tree_rss_mb':report['search']['peak_worker_tree_rss_mb'],
                'audit_status':audit['selection']['confirmation_audit']['status'],'reload_predictions':len(model.predict(X))})
    receipt={'kind':'synthetic_ensemble_search_development','data':'generated TRAIN only; no held-out TEST',
        'dataset_seed':24,'dataset_selection':'Chosen during development to exercise the ensemble-winner path.',
        'rows':120,'metric':'accuracy','seed':42,'folds':3,'confirmation_repeats':1,'time_budget_s':60,
        'max_trials':12,'trial_timeout_s':15,'threads':1,'arms':arms,
        'limitation':'One selected development case; different discovery allocations and selected candidates. No independent performance, regret or speed claim.'}
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
