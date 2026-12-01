"""Use a local development snapshot in one bounded synthetic search."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.datasets import make_classification
from paretosignal.automl import AutoML,SearchSettings,TaskSpec
from paretosignal.automl.artifacts import load_bundle


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--experience',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    before=hashlib.sha256(args.experience.read_bytes()).hexdigest()
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=36)
    cfg=SearchSettings(time_budget_s=30,trial_timeout_s=8,max_trials=7,shortlist_size=5,finalists=2,
        folds=3,seed=42,threads_per_trial=1,symbolic='off',signal_backends=False,ensemble=False,
        experience_mode='read',experience_path=str(args.experience),meta_routing='neighbors',
        lineage_id='fixture-new-synthetic-family',
        candidate_ids=['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree','classification.tabular.raw.gaussian_nb'])
    started=time.monotonic()
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),cfg).fit(X,y)
    model.save(args.out/'model')
    same=np.array_equal(model.predict(X),load_bundle(args.out/'model').predict(X))
    after=hashlib.sha256(args.experience.read_bytes()).hexdigest()
    if not same or before!=after or model.experience_run_id_ is not None:
        raise ValueError('Reload or read-only snapshot verification failed')
    result={'source_lineages':model.report_['experience']['transfer_lineages'],
            'training_cv_score':model.report_['validation_score'],'selected':model.report_['selected_pipeline']['id'],
            'reload_verified':same,'snapshot_unchanged':before==after,'fit_save_wall_s':time.monotonic()-started,
            'independent_test_used':False,
            'limitation':'Single synthetic development integration check; not transfer-effectiveness evidence.'}
    (args.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    main()
