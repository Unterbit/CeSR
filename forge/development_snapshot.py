"""Build a new local development ledger from verified, isolated Forge jobs."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from urllib.parse import quote

from paretosignal.automl.experience import ExperienceStore, lineage_digest
from paretosignal.collective.contracts import encode
from .openml_seed import CATALOGUE
from .queue import validate_job, validate_receipt

TABLES = ('datasets','configurations','runs','trials','fold_observations')
KEYS = {'datasets':('dataset_id',),'configurations':('config_id',),'runs':('run_id',),
        'trials':('trial_id',),'fold_observations':('trial_id','repeat_index','fold_index')}


def _insert_checked(destination,table,row):
    columns=list(row.keys());values=tuple(row)
    names=','.join(columns);marks=','.join('?' for _ in columns)
    destination.execute(f'INSERT OR IGNORE INTO {table} ({names}) VALUES ({marks})',values)
    keys=KEYS[table]
    prior=destination.execute(f"SELECT {names} FROM {table} WHERE " + ' AND '.join(f'{key}=?' for key in keys),
                              tuple(row[key] for key in keys)).fetchone()
    # Dataset creation times can differ across separately seeded runs of the
    # same immutable content. Every other field must match.
    ignored={'created_at'} if table=='datasets' else set()
    if prior is None or any(prior[index]!=row[column] for index,column in enumerate(columns) if column not in ignored):
        raise ValueError(f'Conflicting {table} identity in development snapshots')


def build_snapshot(workspace,out,*,excluded=(),max_jobs=100):
    root=Path(workspace).expanduser().absolute();out=Path(out).expanduser().absolute()
    if root.is_symlink() or any(p.is_symlink() for p in root.parents if p.exists()):
        raise ValueError('Unsafe Forge workspace')
    if type(max_jobs) is not int or not 1<=max_jobs<=100:
        raise ValueError('Use a maximum of 1 to 100 jobs')
    known={v['lineage'] for v in CATALOGUE.values()}
    if any(value not in known for value in excluded):
        raise ValueError('Unknown excluded development lineage')
    queue_path=root/'queue.sqlite3'
    if queue_path.is_symlink() or not queue_path.is_file():raise ValueError('Forge queue is unavailable')
    queue=sqlite3.connect('file:'+quote(str(queue_path))+'?mode=ro',uri=True)
    queue.row_factory=sqlite3.Row
    try:rows=queue.execute("SELECT job_id,spec_json,attempts,receipt_sha256 FROM jobs WHERE status='succeeded' ORDER BY rowid").fetchall()
    finally:queue.close()
    selected=[]
    for row in rows:
        spec=json.loads(row['spec_json'])
        if spec.get('dataset',{}).get('kind')!='openml_development':continue
        validate_job(spec)
        if hashlib.sha256(encode(spec)).hexdigest()!=row['job_id']:raise ValueError('Queued job identity changed')
        if spec['dataset']['lineage'] in excluded:continue
        selected.append((dict(row),spec))
    omitted=max(0,len(selected)-max_jobs);selected=selected[:max_jobs]
    if not selected:raise ValueError('No eligible completed public development jobs')
    if out.is_symlink() or any(p.is_symlink() for p in out.parents if p.exists()):raise ValueError('Unsafe snapshot output path')
    out.mkdir(parents=True,exist_ok=False)
    build=out/'building.sqlite3';final=out/'experience.sqlite3'
    target=ExperienceStore(build)
    counts={table:0 for table in TABLES};sources=[]
    try:
        target.db.execute('BEGIN')
        for row,spec in selected:
            folder=root/'runs'/row['job_id']/f"attempt-{row['attempts']}"
            if folder.is_symlink() or any(p.is_symlink() for p in folder.parents if p.exists()):
                raise ValueError('Unsafe job output path')
            receipt_path=folder/'receipt.json';snapshot_path=folder/'ev.db'
            if receipt_path.is_symlink() or snapshot_path.is_symlink() or receipt_path.stat().st_size>65536 or snapshot_path.stat().st_size>64*1024*1024:
                raise ValueError('Unsafe or oversized job evidence')
            raw=receipt_path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['receipt_sha256']:raise ValueError('Job receipt changed')
            receipt=validate_receipt(json.loads(raw),spec,row['job_id'])
            if hashlib.sha256(snapshot_path.read_bytes()).hexdigest()!=receipt['experience_sha256']:
                raise ValueError('Frozen job experience changed')
            source=ExperienceStore(snapshot_path,read_only=True)
            try:
                if source.db.execute('PRAGMA quick_check').fetchone()[0]!='ok' or source.db.execute('PRAGMA foreign_key_check').fetchone():
                    raise ValueError('Invalid job experience database')
                datasets=source.db.execute('SELECT * FROM datasets').fetchall()
                runs=source.db.execute('SELECT * FROM runs').fetchall()
                d=spec['dataset']
                if (len(datasets)!=1 or len(runs)!=1 or runs[0]['status']!='complete' or
                    datasets[0]['content_fingerprint']!=receipt['training_fingerprint'] or
                    datasets[0]['lineage_id']!=lineage_digest(d['lineage']) or
                    datasets[0]['task']!='classification' or datasets[0]['input_kind']!='tabular' or
                    runs[0]['metric']!='accuracy' or runs[0]['split_strategy']!='iid' or
                    runs[0]['dataset_id']!=datasets[0]['dataset_id'] or runs[0]['registry_digest']!=spec['registry_digest']):
                    raise ValueError('Job experience does not match its receipt')
                trial_count=source.db.execute('SELECT count(*) FROM trials').fetchone()[0]
                selected_trial=source.db.execute("""SELECT count(*) FROM trials t JOIN configurations c ON c.config_id=t.config_id
                    WHERE t.run_id=? AND t.status='complete' AND t.evidence_kind='full_training_cv'
                      AND t.n_folds_expected=3 AND t.n_folds_completed=3 AND t.export_verified=1
                      AND c.pipeline_id=? AND ABS(t.score-?)<1e-10""",
                    (runs[0]['run_id'],receipt['selected'],receipt['training_cv_accuracy'])).fetchone()[0]
                if trial_count!=receipt['trials'] or not selected_trial:
                    raise ValueError('Job trials do not match the recorded delivered model')
                for table in TABLES:
                    records=source.db.execute(f'SELECT * FROM {table}').fetchall()
                    if len(records)>10000:raise ValueError('Job experience exceeds row limit')
                    for record in records:_insert_checked(target.db,table,record)
                    counts[table]+=len(records)
                sources.append({'job_id':row['job_id'],'openml_id':d['openml_id'],
                                'lineage':d['lineage'],'receipt_sha256':row['receipt_sha256'],
                                'experience_sha256':receipt['experience_sha256'],
                                'data_sha256':d['sha256'],'source_digest':spec['source_digest'],
                                'environment_digest':spec['environment_digest'],'registry_digest':spec['registry_digest']})
            finally:source.close()
            if hashlib.sha256(snapshot_path.read_bytes()).hexdigest()!=receipt['experience_sha256']:
                raise ValueError('Frozen job experience changed during snapshot')
        if target.db.execute('PRAGMA foreign_key_check').fetchone():raise ValueError('Merged experience has broken references')
        target.db.commit()
        target.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    except BaseException:
        target.db.rollback()
        raise
    finally:target.close()
    os.replace(build,final)
    result={'format':1,'kind':'local_public_development_snapshot','experience_sha256':hashlib.sha256(final.read_bytes()).hexdigest(),
            'jobs':len(sources),'omitted_by_limit':omitted,'excluded_lineages':list(excluded),
            'source_row_counts':counts,'sources':sources,'checkpoint_imported':False,
            'incumbent_imported':False,'independent_test_used':False,
            'notice':'Local training-CV development evidence only; no policy or publication approval.'}
    (out/'receipt.json').write_bytes(encode(result))
    return result
