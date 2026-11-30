#!/usr/bin/env python3
"""Run a bounded, training-CV-only development comparison of M6 scheduling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from paretosignal.automl import AutoML, SearchSettings, TaskSpec, load_bundle

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    output = args.out.expanduser().absolute()
    if output.exists() or output.is_symlink() or any(p.is_symlink() for p in output.parents if p.exists()):
        raise ValueError('Choose a new safe output directory')
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT/'.local-validation'):
        raise ValueError('Repository-local output must be under .local-validation')
    output.mkdir(parents=True)
    ids = [f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')]
    result = {'scope':'synthetic development training CV only; not independent evaluation',
              'matching':{'budget_s':25,'max_trials':8,'folds':3,'seed':42,'threads':1,
                          'ensemble':False,'candidate_ids':ids}, 'runs':[]}
    for dataset_seed, separation in ((31, .8), (103, 1.3)):
        X, y = make_classification(n_samples=120, n_features=5, n_informative=4, n_redundant=0,
                                   class_sep=separation, random_state=dataset_seed)
        X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(5)])
        for policy in ('coverage_first', 'adaptive_multifidelity'):
            settings = SearchSettings(search_policy=policy,time_budget_s=25,trial_timeout_s=10,max_trials=8,
                shortlist_size=5,anchor_count=2,finalists=3,folds=3,candidate_ids=ids,symbolic='off',
                signal_backends=False,ensemble=False,seed=42,threads_per_trial=1)
            start = time.monotonic()
            model = AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
            path = model.save(output / f'{dataset_seed}-{policy}')
            elapsed = time.monotonic() - start
            if not np.array_equal(model.predict(X),load_bundle(path).predict(X)):
                raise RuntimeError('Export/reload prediction mismatch')
            search = model.report_['search']
            result['runs'].append({'dataset_seed':dataset_seed,'class_sep':separation,'policy':policy,
                'training_cv':model.report_['validation_score'], 'selected':model.report_['selected_pipeline']['id'],
                'end_to_end_fit_and_save_s':elapsed,'search_elapsed_s':search['elapsed_s'],
                'physical_trials':search['n_trials'],'full_cv_candidates':search['n_completed'],
                'screened_completed':search['n_screened'],'stop_reason':search['stop_reason'],
                'selected_verified':True,'test_data_used_for_selection':model.report_['test_data_used_for_selection']})
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
