#!/usr/bin/env python3
"""Run an explicitly approved, bounded synthetic Nexus pilot against HTTPS.

The output contains local models, local experience and an accepted-evidence
snapshot. Keep it private. This script neither signs nor publishes a package.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import sqlite3
import statistics
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from forge.nexus_reader import NexusReader
from paretosignal.automl.artifacts import load_bundle
from paretosignal.automl.contracts import SearchSettings, TaskSpec
from paretosignal.automl.engine import AutoML
from paretosignal.collective.client import _NoRedirect, USER_AGENT, sync_once, validate_endpoint
from paretosignal.collective.contracts import encode
from paretosignal.collective.credentials import valid_token
from paretosignal.collective.outbox import Outbox
from paretosignal.collective.privacy import project_run
from paretosignal.cortex.empirical import fit


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ['classification.tabular.raw.logistic', 'classification.tabular.raw.decision_tree',
              'classification.tabular.raw.gaussian_nb']


def request(endpoint, path, token=None, data=None):
    headers = {'User-Agent': USER_AGENT}
    if token is not None:
        headers['Authorization'] = 'Bearer ' + token
    if data is not None:
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(endpoint + path, data=encode(data) if data is not None else None, headers=headers)
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(req, timeout=15) as response:
            status, raw = response.status, response.read(32769)
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read(32769)
    if len(raw) > 32768:
        raise ValueError('Oversized API response')
    try:
        body = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError):
        body = {}
    return status, body


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--credentials-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--confirm-remote-tests', action='store_true', required=True,
                        help='Confirm authorization for real contributions and the bounded 12-client test')
    args = parser.parse_args(argv)
    endpoint = validate_endpoint(args.endpoint)
    credentials = args.credentials_dir.expanduser().resolve()
    output = args.out.expanduser().absolute()
    if credentials.is_relative_to(ROOT):
        raise ValueError('Keep test credentials outside the source repository')
    if output.exists() or output.is_symlink() or any(p.is_symlink() for p in output.parents if p.exists()):
        raise ValueError('Choose a new, safe output directory')
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / '.local-validation'):
        raise ValueError('Repository-local demo outputs must be under .local-validation')
    receipts = json.loads((credentials / 'receipts.json').read_text(encoding='utf-8'))
    ids = {row['name']: row['installation_id'] for row in receipts}
    names = ['operator', 'reader', 'A', 'B'] + [f'L{i:02}' for i in range(12)]
    require(set(names) <= ids.keys() and len({ids[name] for name in names}) == len(names), 'Separate test installations required')
    tokens = {}
    for name in names:
        path = credentials / (name + '.token')
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 128:
            raise ValueError('Invalid credential file')
        tokens[name] = path.read_text(encoding='ascii').strip()
        if not valid_token(tokens[name]):
            raise ValueError('Invalid credential')
    output.mkdir(parents=True)
    summary = {'endpoint': endpoint, 'worker': 'live HTTPS D1', 'scope': 'synthetic pilot; not a public release',
               'stages': {}, 'publication': 'not_run'}

    def save():
        (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    try:
        require(request(endpoint, '/v1/health')[0] == 200, 'Health check failed')
        require(request(endpoint, '/v1/forge/watermark')[0] == 401, 'Anonymous request was not rejected')
        require(request(endpoint, '/v1/forge/watermark', tokens['A'])[0] == 403, 'Contributor role isolation failed')
        require(request(endpoint, '/v1/operator/status', tokens['reader'])[0] == 403, 'Reader role isolation failed')
        require(request(endpoint, '/v1/operator/status', tokens['operator'])[0] == 200, 'Operator authentication failed')
        reader = NexusReader(endpoint, tokens['reader'])
        require(not reader.export()['records'], 'Expected a new service without accepted evidence')
        summary['stages']['authentication'] = 'passed'
        save()
        task = TaskSpec(task='classification', input_kind='tabular', metric='accuracy', split='iid')
        runs, batches = [], []
        for i, name in enumerate(('A', 'B')):
            folder = output / name
            folder.mkdir()
            box = Outbox(folder / 'outbox.sqlite3')
            try:
                box.configure('contribute', authorized=True, endpoint=endpoint)
                X, y = make_classification(n_samples=130, n_features=6, n_informative=4, n_redundant=0,
                                           class_sep=1.1, random_state=101+i)
                X = pd.DataFrame(X, columns=['private_canary_'+str(j) for j in range(6)])
                settings = SearchSettings(time_budget_s=22, trial_timeout_s=8, max_trials=7, shortlist_size=5,
                                          finalists=3, folds=2, seed=42, symbolic='off', signal_backends=False,
                                          ensemble=False, experience_mode='read_write',
                                          experience_path=str(folder/'experience.sqlite3'),
                                          lineage_id='synthetic-lineage-'+name, candidate_ids=CANDIDATES)
                model = AutoML(task, settings).fit(X, y)
                model.save(folder/'model')
                require(np.array_equal(model.predict(X), load_bundle(folder/'model').predict(X)), 'Model reload mismatch')
                with sqlite3.connect(folder/'experience.sqlite3') as db:
                    run_id = db.execute('SELECT run_id FROM runs').fetchone()[0]
                projected = project_run(folder/'experience.sqlite3', run_id, box, 'dev.synthetic.00'+str(i+1))
                require(len(projected) == 1 and b'private_canary' not in encode(projected[0]), 'Invalid projection')
                batch = projected[0]
                box.enqueue(batch)
                result = sync_once(box, endpoint, tokens[name])
                require(result['status'] == 'acknowledged', 'Contribution failed: ' + result['status'])
                row = box.db.execute('SELECT receipt FROM batches WHERE batch_id=?', (batch['batch_id'],)).fetchone()
                receipt = json.loads(row[0])
                require(receipt['status'] == 'quarantined', 'New evidence was not quarantined')
                code, duplicate = request(endpoint, '/v1/contributions', tokens[name], batch)
                require(code == 200 and duplicate.get('receipt_id') == receipt['receipt_id'], 'Duplicate retry failed')
                require(not reader.export()['records'] if i == 0 else len(reader.export()['records']) == 1,
                        'Quarantined evidence leaked into accepted export')
                code, result = request(endpoint, '/v1/operator/moderate', tokens['operator'],
                                       {'installation_id': ids[name], 'batch_id': batch['batch_id'],
                                        'status': 'accepted', 'reason': 'reviewed'})
                require(code == 200 and result.get('status') == 'accepted', 'Moderation failed')
                batches.append(batch)
                runs.append({'installation': name, 'training_cv': model.report_['validation_score'],
                             'trials': model.report_['search']['n_trials'], 'projected_trials': len(batch['trials']),
                             'receipt_id': receipt['receipt_id'], 'batch_id': batch['batch_id'],
                             'model_reload_verified': True})
                summary['stages']['contributors'] = runs
                save()
            finally:
                box.close()
        require(request(endpoint, '/v1/contributions/'+batches[0]['batch_id'], tokens['B'])[0] == 404,
                'Tenant isolation failed')
        conflict = copy.deepcopy(batches[0])
        trial = conflict['trials'][0]
        trial['runtime_s_bin'] = 10 if trial['runtime_s_bin'] != 10 else 15
        require(request(endpoint, '/v1/contributions', tokens['A'], conflict)[0] == 409, 'Conflict was not rejected')
        malformed = copy.deepcopy(batches[0]); malformed['raw_rows'] = [[1, 2]]
        require(request(endpoint, '/v1/contributions', tokens['A'], malformed)[0] == 422, 'Forbidden field was not rejected')
        summary['stages']['role_idempotency_and_schema'] = 'passed'
        save()

        jobs = []
        for i in range(12):
            batch = copy.deepcopy(batches[0])
            for key in ('batch_id', 'run_token', 'task_token'):
                batch[key] = str(uuid.uuid4())
            for trial in batch['trials']:
                trial['event_id'] = str(uuid.uuid4())
            jobs.extend([(f'L{i:02}', batch), (f'L{i:02}', batch)])

        def send(job):
            started = time.monotonic()
            code, body = request(endpoint, '/v1/contributions', tokens[job[0]], job[1])
            return job[0], code, body.get('receipt_id'), (time.monotonic()-started)*1000

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(send, jobs))
        errors = sum(code != 200 for _, code, _, _ in results)
        latencies = sorted(row[3] for row in results)
        summary['stages']['load'] = {'clients': 12, 'requests': len(results), 'http_errors': errors,
                                      'distinct_receipts': len({row[2] for row in results if row[2]}),
                                      'median_ms': statistics.median(latencies),
                                      'p95_ms': latencies[math.ceil(.95*len(latencies))-1]}
        save()
        require(errors == 0, 'Load test returned errors; stopped before additional traffic')
        for i in range(12):
            pair = [row[2] for row in results if row[0] == f'L{i:02}']
            require(len(pair) == 2 and pair[0] == pair[1] and pair[0], 'Load retry receipts differed')
        require(summary['stages']['load']['distinct_receipts'] == 12, 'Unexpected load receipt count')

        for i in range(12):
            name = f'L{i:02}'
            data = {'request_id': str(uuid.uuid4()), 'scope': 'all', 'token': 'all'}
            code, body = request(endpoint, '/v1/withdrawals', tokens[name], data)
            require(code == 200 and body.get('status') == 'complete', 'Test withdrawal failed')
            if i == 0:
                require(request(endpoint, '/v1/withdrawals', tokens[name], data)[0] == 200,
                        'Withdrawal retry failed')
                require(request(endpoint, '/v1/contributions', tokens[name], jobs[0][1])[0] == 401,
                        'Withdrawn credential remained active')
        summary['stages']['load_withdrawal'] = 'passed'
        save()
        snapshot = reader.export()
        reader.assert_current(snapshot)
        require(len(snapshot['records']) == 2 and {r['installation_id'] for r in snapshot['records']} == {ids['A'], ids['B']},
                'Accepted snapshot does not contain exactly A and B')
        raw = encode(snapshot)
        policy = fit(snapshot['records'])
        reader.assert_current(snapshot)
        (output/'accepted_snapshot.json').write_bytes(raw)
        (output/'candidate.json').write_bytes(encode({'format': 1, 'snapshot_sha256': hashlib.sha256(raw).hexdigest(),
                                                       'exclusions': [], 'policy': policy}))
        summary['stages']['forge'] = {'source_counts': policy['source_counts'],
                                      'snapshot_sha256': hashlib.sha256(raw).hexdigest(),
                                      'eligibility_epoch': snapshot['watermark']['eligibility_epoch']}
        summary['status'] = 'passed_through_candidate_fit'
        save()
        print(json.dumps(summary, indent=2, allow_nan=False))
    except Exception as exc:
        summary['status'] = 'failed'
        summary['failure_type'] = type(exc).__name__
        summary['failure'] = str(exc)[:300]
        save()
        raise


if __name__ == '__main__':
    main()
