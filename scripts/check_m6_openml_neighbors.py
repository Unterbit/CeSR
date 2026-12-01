"""Small descriptive leave-one-family-out comparison, using training CV only."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from acquire_m6_openml import DATASETS
from seed_m6_openml import checked_data
from paretosignal.automl import AutoML, SearchSettings, TaskSpec
from paretosignal.automl.artifacts import load_bundle
from paretosignal.automl.audits import summarize_run
from paretosignal.automl.experience import ExperienceStore


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_results(rows, *, datasets=DATASETS):
    pairs = []
    for item in datasets:
        pair = [r for r in rows if r['openml_id'] == item['id']]
        cold = next((r for r in pair if r['arm'] == 'cold'),None)
        guided = next((r for r in pair if r['arm'] == 'neighbors'),None)
        comparable = bool(cold and guided and all(r.get('status') == 'complete' and
            r.get('confirmation_status') == 'complete' and r.get('confirmation_audit') == 'verified' and
            r.get('score_kind') == 'confirmation_cv' for r in (cold,guided)) and
            cold.get('discovery_split_sha256') and
            cold['discovery_split_sha256'] == guided.get('discovery_split_sha256') and
            cold.get('confirmation_split_sha256') and
            cold['confirmation_split_sha256'] == guided.get('confirmation_split_sha256'))
        pairs.append({'openml_id':item['id'],'comparable':comparable,
            'neighbor_minus_cold':guided['score']-cold['score'] if comparable else None})
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--data-extra',type=Path,help='Optional reviewed five-dataset extension directory')
    parser.add_argument('--experience',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--budget',type=int,default=30,choices=range(20,61))
    args = parser.parse_args()
    datasets=list(DATASETS)
    items=[(item,*checked_data(args.data,item)) for item in DATASETS]
    if args.data_extra is not None:
        from acquire_m6_openml_extension import DATASETS as extension
        datasets.extend(extension)
        items.extend((item,*checked_data(args.data_extra,item)) for item in extension)
    args.out.mkdir(parents=True,exist_ok=False)
    snapshot = args.out/'experience_snapshot.sqlite3'
    store = ExperienceStore(args.experience,read_only=True)
    try:
        store.backup(snapshot)
    finally:
        store.close()
    sha = file_sha(snapshot)
    result = {'kind':'openml_leave_one_family_out_development', 'budget_s':args.budget,
              'threads':1, 'folds':3, 'snapshot_sha256':sha, 'independent_test_used':False,
              'limitations':f'{len(datasets)} familiar development datasets, one seed, training CV only; no independent performance or speed claim. Lineage declarations cannot detect all related data.',
              'runs':[]}
    task = TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    for index,(item,X,y,source_sha) in enumerate(items):
        # Alternate ordering to reduce, but not eliminate, order effects.
        order = ('cold','neighbors') if index % 2 == 0 else ('neighbors','cold')
        for arm in order:
            row = {'openml_id':item['id'],'lineage':item['lineage'],'source_sha256':source_sha,'arm':arm}
            started = time.monotonic()
            try:
                options = dict(search_policy='adaptive_multifidelity',confirmation_mode='common_cv',
                    confirmation_repeats=1,ensemble=False,selection_tolerance=0,time_budget_s=args.budget,
                    trial_timeout_s=8,max_trials=10,shortlist_size=5,finalists=2,folds=3,seed=42,
                    threads_per_trial=1,symbolic='off',signal_backends=False,
                    candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')])
                if arm == 'neighbors':
                    options.update(experience_mode='read',experience_path=str(snapshot),
                        experience_snapshot_path=str(snapshot),experience_snapshot_sha256=sha,
                        meta_routing='neighbors',lineage_id=item['lineage'])
                model = AutoML(task,SearchSettings(**options)).fit(X,y)
                bundle = args.out/f"model_{item['id']}_{arm}"
                model.save(bundle)
                if not np.array_equal(model.predict(X),load_bundle(bundle).predict(X)):
                    raise ValueError('Export prediction mismatch')
                report = model.report_
                audit = summarize_run(report,model.leaderboard_,model.routing_)
                status = report['confirmation']['status']
                check = audit['selection']['confirmation_audit']
                if status == 'complete' and (not check or check['status'] != 'verified'):
                    raise ValueError('Confirmation audit failed')
                if arm == 'neighbors' and report['experience']['transfer_lineages'] != len(datasets)-1:
                    raise ValueError('Unexpected eligible prior lineage count')
                row.update(status='complete',confirmation_status=status,
                    score_kind=report['validation_score_kind'],score=report['validation_score'],
                    selected=report['selected_pipeline']['id'],transfer_lineages=report['experience']['transfer_lineages'],
                    confirmation_audit=None if check is None else check['status'],reload_verified=True,
                    discovery_split_sha256=report['validation']['split_sha256'],
                    confirmation_split_sha256=[p['split_sha256'] for p in report['confirmation']['protocols']])
            except Exception as exc:
                row.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            row['fit_save_wall_s']=time.monotonic()-started
            result['runs'].append(row)
            (args.out/'receipt.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    if file_sha(snapshot) != sha:
        raise ValueError('Read-only experience snapshot changed')
    result['pairs'] = paired_results(result['runs'],datasets=datasets)
    (args.out/'receipt.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'runs':len(result['runs']),'failed':sum(r['status']!='complete' for r in result['runs']),
                      'receipt':str(args.out/'receipt.json')}))


if __name__ == '__main__':
    main()
