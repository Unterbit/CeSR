"""Verify local Forge synthetic seed receipts and write a sanitized summary."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from urllib.parse import quote

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def readonly(path):
    return sqlite3.connect('file:'+quote(str(Path(path).resolve()))+'?mode=ro',uri=True)


def generator_family(spec):
    """Conservatively group seed variants of the same synthetic generator."""
    data=spec['dataset']
    return data['generator']


def main():
    from forge.queue import validate_job,validate_receipt
    from paretosignal.automl import load_bundle
    from paretosignal.automl.experience import lineage_digest
    from paretosignal.collective.contracts import encode
    from paretosignal.collective.public_data import dataset

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();root=args.workspace.resolve();output=args.out
    if output.exists():raise ValueError('Choose a new output file.')
    with closing(readonly(root/'queue.sqlite3')) as db:
        db.row_factory=sqlite3.Row
        rows=db.execute("select job_id,spec_json,status,attempts,elapsed_s,reason,receipt_sha256 from jobs order by rowid").fetchall()
    success=[];failures=[];families=set()
    for row in rows:
        if row['status'] != 'succeeded':
            failures.append({'status':row['status'],'reason':row['reason'],'attempts':row['attempts']})
            continue
        spec=validate_job(json.loads(row['spec_json']))
        expected=hashlib.sha256(encode(spec)).hexdigest()
        if expected != row['job_id']:raise ValueError('Stored job identity does not match its specification.')
        folder=root/'runs'/row['job_id']/('attempt-'+str(row['attempts']))
        raw=(folder/'receipt.json').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['receipt_sha256']:raise ValueError('Seed receipt hash changed.')
        receipt=validate_receipt(json.loads(raw),spec,row['job_id'])
        families.add(generator_family(spec))
        with closing(readonly(folder/'experience.sqlite3')) as db:
            run=db.execute('select r.status,d.lineage_id,d.content_fingerprint from runs r join datasets d on d.dataset_id=r.dataset_id').fetchall()
            evidence=dict(db.execute('select evidence_kind,count(*) from trials group by evidence_kind').fetchall())
            complete=db.execute("select count(*) from trials where evidence_kind='full_training_cv' and status='complete' and n_folds_completed=n_folds_expected and export_verified=1").fetchone()[0]
        if (len(run)!=1 or run[0][0]!='complete' or run[0][1]!=lineage_digest(receipt['catalogue_id'])
                or run[0][2]!=receipt['training_fingerprint'] or not complete
                or set(evidence)-{'full_training_cv','screening_cv','resource_only','not_evaluated'}):
            raise ValueError('Seed ledger does not match its approved training-only receipt.')
        X,_=dataset(receipt['catalogue_id']);model=load_bundle(folder/'model');predictions=model.predict(X)
        if len(predictions)!=len(X):raise ValueError('Reloaded seed model did not predict all rows.')
        success.append({'catalogue_id':receipt['catalogue_id'],'job_id':row['job_id'],'attempts':row['attempts'],
            'source_digest':receipt['source_digest'],'environment_digest':receipt['environment_digest'],
            'registry_digest':receipt['registry_digest'],'training_fingerprint':receipt['training_fingerprint'],
            'training_cv_accuracy':receipt['training_cv_accuracy'],'selected':receipt['selected'],
            'search_elapsed_s':receipt['search_elapsed_s'],'queue_elapsed_s':row['elapsed_s'],'trials':receipt['trials'],
            'training_evidence_counts':evidence,'eligible_full_cv_trials':complete,'reload_predictions':len(predictions)})
    if not success:raise ValueError('No successful seed jobs to verify.')
    summary={'kind':'forge_synthetic_seed_development','successes':success,'other_jobs':failures,
             'learned_controller_readiness':{'catalogue_ids':len({row['catalogue_id'] for row in success}),
                 'conservative_generator_families':len(families),'suggested_minimum_families':50,
                 'status':'insufficient_support' if len(families)<50 else 'requires_independent_validation',
                 'note':'Grouping seed variants avoids counting them as independent; it does not establish scientific independence.'},
             'independent_test_used':False,'network_or_contribution_used':False,
             'limitation':'Approved synthetic development jobs only; no trained v2 controller or scientific performance claim.'}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as stream:json.dump(summary,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
