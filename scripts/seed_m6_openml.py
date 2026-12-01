"""Seed a private local experience ledger from the reviewed OpenML development files."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

from acquire_m6_openml import DATASETS
from paretosignal.automl import AutoML, SearchSettings, TaskSpec
from paretosignal.automl.artifacts import load_bundle
from paretosignal.automl.data import dataset_fingerprint
from paretosignal.automl.experience_identity import environment_identity
from forge.queue import source_digest


def checked_data(folder, item):
    path = folder / f"openml_{item['id']}.arff"
    if path.stat().st_size > 1024 * 1024:
        raise ValueError(f"Development data changed: {item['id']}")
    data = path.read_bytes()
    if len(data) > 1024 * 1024 or hashlib.md5(data).hexdigest() != item['md5']:
        raise ValueError(f"Development data changed: {item['id']}")
    records, metadata = arff.loadarff(str(path))
    frame = pd.DataFrame(records)
    target = item['target']
    if target not in frame or metadata[target][0] != 'nominal':
        raise ValueError('Unexpected target schema')
    X = frame.drop(columns=[target])
    if not all(metadata[name][0] == 'numeric' for name in X.columns):
        raise ValueError('Unexpected nonnumeric feature')
    y = np.array([value.decode('utf-8') if isinstance(value, bytes) else str(value) for value in frame[target]])
    return X, y, hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=20, choices=range(10, 61))
    parser.add_argument('--exclude-lineage', action='append', default=[])
    args = parser.parse_args()
    known = {item['lineage'] for item in DATASETS}
    if set(args.exclude_lineage) - known:
        raise ValueError('Unknown lineage exclusion')
    # Revalidate all inputs before launching any fits.
    items = [(item, *checked_data(args.data, item)) for item in DATASETS if item['lineage'] not in args.exclude_lineage]
    if not items:
        raise ValueError('No development datasets selected')
    args.out.mkdir(parents=True, exist_ok=False)
    database = args.out / 'experience.sqlite3'
    environment, registry = environment_identity()
    source = source_digest()
    receipt = {'format': 1, 'purpose': 'local development only', 'source_digest': source,
               'environment_digest': environment, 'registry_digest': registry,
               'seeding_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'acquisition_script_sha256': hashlib.sha256((Path(__file__).parent/'acquire_m6_openml.py').read_bytes()).hexdigest(),
               'independent_test_used': False, 'network_used_during_fit': False,
               'budget_s_per_dataset': args.budget, 'threads': 1, 'datasets': []}
    for item, X, y, file_sha in items:
        started = time.monotonic()
        config = SearchSettings(time_budget_s=args.budget, trial_timeout_s=min(8, args.budget),
            max_trials=7, shortlist_size=5, finalists=2, folds=3, seed=42, threads_per_trial=1,
            symbolic='off', signal_backends=False, ensemble=False, experience_mode='read_write',
            experience_path=str(database), lineage_id=item['lineage'],
            candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb')])
        model = AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),config).fit(X,y)
        bundle = args.out / f"model_{item['id']}"
        model.save(bundle)
        if not np.array_equal(model.predict(X), load_bundle(bundle).predict(X)):
            raise RuntimeError('Reload predictions do not match')
        if model.experience_run_id_ is None or model.report_['experience']['warnings']:
            raise RuntimeError('Experience recording did not succeed')
        receipt['datasets'].append({'openml_id': item['id'], 'lineage': item['lineage'],
            'source_sha256': file_sha, 'training_fingerprint': dataset_fingerprint(X,y),
            'rows': len(y), 'features': X.shape[1], 'cv_score': model.report_['validation_score'],
            'selected_pipeline': model.report_['selected_pipeline']['id'], 'run_id': model.experience_run_id_,
            'wall_s': time.monotonic()-started, 'export_reload_verified': True})
        (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'datasets_completed':len(receipt['datasets']),'receipt':str(args.out/'receipt.json')}))


if __name__ == '__main__':
    main()
