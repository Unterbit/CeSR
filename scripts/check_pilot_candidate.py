#!/usr/bin/env python3
"""Compare an empty installation's cold and verified pilot-guided searches.

Use --local-release for a pre-publication check, or --source for the actual
HTTPS release channel after explicit publication approval. Output is private.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from paretosignal.automl.artifacts import load_bundle
from paretosignal.automl.contracts import SearchSettings, TaskSpec
from paretosignal.automl.engine import AutoML
from paretosignal.collective.outbox import Outbox
from paretosignal.cortex.activation import PackageStore, verify_index
from paretosignal.cortex.packages import read_bounded_file
from paretosignal.cortex.trust import load_trusted_keys
from paretosignal.cortex.update import check_update

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--local-release', type=Path)
    source.add_argument('--source', help='Approved HTTPS release asset directory')
    parser.add_argument('--trusted-keys', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.out.expanduser().absolute()
    if output.exists() or output.is_symlink() or any(p.is_symlink() for p in output.parents if p.exists()):
        raise ValueError('Choose a new safe output directory')
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT/'.local-validation'):
        raise ValueError('Repository-local demo outputs must be under .local-validation')
    keys = load_trusted_keys(args.trusted_keys)
    output.mkdir(parents=True)
    box = Outbox(output/'receive.sqlite3')
    store = PackageStore(output/'intelligence.sqlite3', keys)
    try:
        box.configure('receive_only')
        if args.local_release:
            release = args.local_release.expanduser().absolute()
            if release.is_symlink() or any(p.is_symlink() for p in release.parents if p.exists()):
                raise ValueError('Unsafe local release directory')
            index = read_bounded_file(release/'index.json', 5*1024*1024)
            seq = verify_index(index, keys)['active_sequence']
            if not seq:
                raise ValueError('No active pilot package')
            body = read_bounded_file(release/f'cesr-intelligence-pilot-{seq}.json', 5*1024*1024)
            store.activate(index, body)
            channel = 'local pre-publication candidate'
        else:
            check_update(box, store, args.source)
            channel = 'HTTPS release channel'
        snapshot = store.active()
        if snapshot is None:
            raise ValueError('No verified active policy')
        X, y = make_classification(n_samples=130, n_features=6, n_informative=4, n_redundant=0,
                                   class_sep=1.1, random_state=103)
        X = pd.DataFrame(X, columns=['private_canary_'+str(i) for i in range(6)])
        settings = SearchSettings(time_budget_s=22, trial_timeout_s=8, max_trials=7, shortlist_size=5,
                                  finalists=3, folds=2, seed=42, symbolic='off', signal_backends=False,
                                  ensemble=False, experience_mode='off', lineage_id='dev.synthetic.003',
                                  candidate_ids=['classification.tabular.raw.logistic',
                                                 'classification.tabular.raw.decision_tree',
                                                 'classification.tabular.raw.gaussian_nb'])
        task = TaskSpec(task='classification', input_kind='tabular', metric='accuracy', split='iid')
        cold = AutoML(task, settings).fit(X, y)
        guided = AutoML(task, settings, policy_snapshot=snapshot).fit(X, y)
        result = {'channel': channel, 'fresh_local_experience': True, 'seed': 42, 'folds': 2,
                  'max_trials': 7, 'time_budget_s': 22}
        for name, model in (('cold', cold), ('guided', guided)):
            path = output/(name+'-model')
            model.save(path)
            if not np.array_equal(model.predict(X), load_bundle(path).predict(X)):
                raise RuntimeError('Reloaded model predictions differ')
            result[name] = {'validation_score': model.report_['validation_score'],
                            'selection': model.report_['selected_pipeline']['id'],
                            'search_elapsed_s': model.report_['search']['elapsed_s'],
                            'trials': model.report_['search']['n_trials'],
                            'route': [row['id'] for row in model.report_['routing']],
                            'evaluated': [{'pipeline_id': row['pipeline_id'], 'params': row['params'],
                                           'status': row['status']} for row in model.leaderboard_],
                            'global_intelligence': model.report_['global_intelligence'],
                            'model_reload_verified': True}
        if not result['guided']['global_intelligence']['enabled']:
            raise RuntimeError('Verified global policy was not used')
        result['traceable_decision_changed'] = (
            result['cold']['route'] != result['guided']['route'] or
            result['cold']['evaluated'] != result['guided']['evaluated'])
        if not result['traceable_decision_changed']:
            raise RuntimeError('The policy did not change an evaluated search decision')
        (output/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print(json.dumps(result, indent=2, allow_nan=False))
    finally:
        store.close()
        box.close()


if __name__ == '__main__':
    main()
