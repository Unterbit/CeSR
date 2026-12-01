"""Small local, resumable developer queue for explicitly approved development jobs."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
import psutil
from paretosignal.collective.contracts import encode

ROOT=Path(__file__).resolve().parents[1]


def validate_manifest(m):
    from paretosignal.collective.public_data import SEEDS
    if not isinstance(m,dict) or set(m)!={'format','datasets'} or type(m['format']) is not int or m['format']!=1 or not isinstance(m['datasets'],list) or not 1<=len(m['datasets'])<=20:raise ValueError('Invalid manifest')
    seen=set()
    for d in m['datasets']:
        if not isinstance(d,dict) or set(d)!={'catalogue_id','generator','generator_seed','rows','features','role'}:raise ValueError('Invalid dataset entry')
        if not isinstance(d['catalogue_id'],str) or d['catalogue_id'] not in SEEDS or d['catalogue_id'] in seen:raise ValueError('Unsupported or duplicate dataset')
        seen.add(d['catalogue_id'])
        if d['generator']!='sklearn_make_classification' or d['role'] not in ('meta_train','development'):raise ValueError('Only explicitly authorized development TRAIN jobs are allowed')
        if (type(d['generator_seed']) is not int or d['generator_seed']!=SEEDS[d['catalogue_id']] or
                type(d['rows']) is not int or d['rows']!=130 or type(d['features']) is not int or d['features']!=6):
            raise ValueError('Generator parameters do not match the approved catalogue identity')
    return m


def source_digest():
    parts = sorted([path.relative_to(ROOT).as_posix() for path in (ROOT/'paretosignal').rglob('*.py')]
                   + ['forge/worker.py','forge/queue.py','forge/openml_seed.py','paretosignal/collective/public_catalogue_v1.json','pyproject.toml'])
    digest=hashlib.sha256()
    for part in parts:
        name=part.encode('utf-8');raw=(ROOT/part).read_bytes()
        digest.update(len(name).to_bytes(8,'big'));digest.update(name)
        digest.update(len(raw).to_bytes(8,'big'));digest.update(raw)
    return digest.hexdigest()


def job_environment_identity():
    from paretosignal.automl.experience_identity import environment_identity
    core,registry=environment_identity()
    return hashlib.sha256(encode({'core':core,'python':sys.version,'platform':sys.platform})).hexdigest(),registry


def plan_jobs(manifest, *, budget, seeds=1, threads=1, max_datasets=None, excluded=()):
    from paretosignal.collective.public_data import SEEDS
    validate_manifest(manifest)
    if type(seeds) is not int or not 1<=seeds<=10 or type(threads) is not int or not 1<=threads<=8 or type(budget) not in (int,float) or not 5<=budget<=3600:raise ValueError('Invalid job limits')
    if max_datasets is not None and (type(max_datasets) is not int or not 1<=max_datasets<=20):raise ValueError('Invalid maximum dataset count')
    if not isinstance(excluded,(list,tuple)) or any(not isinstance(item,str) or item not in SEEDS for item in excluded):raise ValueError('Unknown excluded catalogue ID')
    datasets=[row for row in manifest['datasets'] if row['catalogue_id'] not in set(excluded)]
    if max_datasets is not None:datasets=datasets[:max_datasets]
    source=source_digest();environment,registry=job_environment_identity();jobs=[]
    for dataset in datasets:
        for seed in range(seeds):
            spec={'dataset':dict(dataset),'budget_s':budget,'seed':42+seed,'threads':threads,'source_digest':source,
                  'environment_digest':environment,'registry_digest':registry,'policy':'cold'}
            jobs.append((hashlib.sha256(encode(spec)).hexdigest(),spec))
    return jobs


def plan_openml_jobs(data, *, budget, seeds=1, threads=1, max_datasets=None, excluded=(), identifiers=None):
    from .openml_seed import CATALOGUE, DEFAULT_IDS, dataset_spec, read_checked, parse_checked
    if type(seeds) is not int or not 1<=seeds<=10 or type(threads) is not int or not 1<=threads<=8 or type(budget) not in (int,float) or not 5<=budget<=3600:
        raise ValueError('Invalid job limits')
    if max_datasets is not None and (type(max_datasets) is not int or not 1<=max_datasets<=len(CATALOGUE)):
        raise ValueError('Invalid maximum dataset count')
    if not isinstance(excluded,(list,tuple)) or any(not isinstance(item,str) or item not in {v['lineage'] for v in CATALOGUE.values()} for item in excluded):
        raise ValueError('Unknown excluded development lineage')
    if identifiers is None:identifiers=list(DEFAULT_IDS)
    if (not isinstance(identifiers,(list,tuple)) or not identifiers or
            any(type(identifier) is not int or identifier not in CATALOGUE for identifier in identifiers) or
            len(identifiers)!=len(set(identifiers))):
        raise ValueError('Choose unique reviewed OpenML dataset IDs')
    identifiers=[key for key in identifiers if CATALOGUE[key]['lineage'] not in excluded]
    if max_datasets is not None:identifiers=identifiers[:max_datasets]
    inputs={}
    for identifier in identifiers:
        raw=read_checked(data,identifier);parse_checked(raw,identifier)
        inputs[identifier]=raw
    source=source_digest();environment,registry=job_environment_identity();jobs=[]
    for identifier in identifiers:
        for seed in range(seeds):
            spec={'dataset':dataset_spec(identifier),'budget_s':budget,'seed':42+seed,'threads':threads,
                  'source_digest':source,'environment_digest':environment,'registry_digest':registry,'policy':'cold'}
            jobs.append((hashlib.sha256(encode(spec)).hexdigest(),spec))
    return jobs,inputs


def validate_job(spec):
    required={'dataset','budget_s','seed','threads','source_digest','environment_digest','registry_digest','policy'}
    if not isinstance(spec,dict) or set(spec)!=required:raise ValueError('Invalid seed job')
    dataset=spec['dataset']
    if isinstance(dataset,dict) and dataset.get('kind')=='openml_development':
        from .openml_seed import dataset_spec
        if dataset != dataset_spec(dataset.get('openml_id')):
            raise ValueError('Invalid reviewed development identity')
    else:
        validate_manifest({'format':1,'datasets':[dataset]})
    if (type(spec['seed']) is not int or not 0<=spec['seed']<=2**31-1 or type(spec['threads']) is not int
            or not 1<=spec['threads']<=8 or type(spec['budget_s']) not in (int,float)
            or not 5<=spec['budget_s']<=3600 or spec['policy']!='cold'):
        raise ValueError('Invalid seed job limits or policy')
    for name in ('source_digest','environment_digest','registry_digest'):
        value=spec[name]
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError('Invalid seed job identity')
    return spec


def validate_receipt(receipt, spec, job_id):
    """Check the worker's bounded synthetic receipt against its frozen job."""
    from paretosignal.collective.public_data import approved_fingerprints
    public=spec['dataset'].get('kind')=='openml_development'
    if not isinstance(receipt,dict) or receipt.get('job_type')!=('openml_development' if public else 'synthetic_development'):raise ValueError('Invalid seed receipt')
    identifier_key='openml_id' if public else 'catalogue_id'
    for key,expected in (('job_id',job_id),(identifier_key,spec['dataset'][identifier_key]),('seed',spec['seed']),
                         ('budget_s',spec['budget_s']),('source_digest',spec['source_digest']),
                         ('environment_digest',spec['environment_digest']),('registry_digest',spec['registry_digest'])):
        if receipt.get(key)!=expected:raise ValueError('Seed receipt does not match its frozen job')
    if public:
        from .openml_seed import CATALOGUE
        expected_fingerprints={CATALOGUE[spec['dataset']['openml_id']]['fingerprint']}
    else:
        expected_fingerprints=approved_fingerprints(spec['dataset']['catalogue_id'])
    if (receipt.get('training_fingerprint') not in expected_fingerprints or
            receipt.get('model_export_verified') is not True or receipt.get('independent_test_used') is not False):
        raise ValueError('Seed receipt lacks approved training provenance or verified export')
    if public and (receipt.get('source_sha256')!=spec['dataset']['sha256'] or receipt.get('lineage')!=spec['dataset']['lineage']):
        raise ValueError('Seed receipt does not match its development source')
    if public:
        value=receipt.get('experience_sha256')
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Seed receipt lacks frozen experience identity')
    score,elapsed,trials=receipt.get('training_cv_accuracy'),receipt.get('search_elapsed_s'),receipt.get('trials')
    if (type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=1 or
            type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0 or
            type(trials) is not int or not 1<=trials<=7 or not isinstance(receipt.get('selected'),str)):
        raise ValueError('Seed receipt contains invalid training measurements')
    return receipt


def _alive(pid,created):
    try:
        process=psutil.Process(pid)
        return process.is_running() and abs(process.create_time()-created)<.01 and process.status()!=psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess,psutil.ZombieProcess):return False
    except (psutil.AccessDenied,ValueError):return True


class Queue:
    def __init__(self,workspace):
        self.root=Path(workspace).expanduser().absolute()
        if self.root.is_symlink() or any(p.is_symlink() for p in self.root.parents if p.exists()):raise ValueError('Unsafe workspace path')
        self.root.mkdir(mode=0o700,parents=True,exist_ok=True);self.path=self.root/'queue.sqlite3'
        if self.path.is_symlink():raise ValueError('Unsafe queue path')
        fd=os.open(self.path,os.O_CREAT|os.O_RDWR,0o600);os.close(fd)
        self.db=sqlite3.connect(self.path,timeout=5);self.db.row_factory=sqlite3.Row;self.db.execute('PRAGMA busy_timeout=5000')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY, spec_json TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, owner_pid INTEGER,owner_created REAL, started_at TEXT,finished_at TEXT,elapsed_s REAL,reason TEXT,receipt_sha256 TEXT);
          CREATE TABLE IF NOT EXISTS attempts(job_id TEXT NOT NULL,number INTEGER NOT NULL,started_at TEXT NOT NULL,finished_at TEXT,status TEXT NOT NULL,elapsed_s REAL,reason TEXT,PRIMARY KEY(job_id,number));''');self.db.commit()

    def close(self):self.db.close()
    def enqueue(self,manifest,*,budget,seeds=1,threads=1,max_datasets=None,excluded=()):
        jobs=plan_jobs(manifest,budget=budget,seeds=seeds,threads=threads,max_datasets=max_datasets,excluded=excluded);added=0
        with self.db:
            for jid,spec in jobs:
                cursor=self.db.execute("INSERT OR IGNORE INTO jobs(job_id,spec_json,status) VALUES(?,?,'pending')",(jid,encode(spec).decode()))
                added+=cursor.rowcount
        return added

    def enqueue_openml(self,data,*,budget,seeds=1,threads=1,max_datasets=None,excluded=(),identifiers=None):
        jobs,inputs=plan_openml_jobs(data,budget=budget,seeds=seeds,threads=threads,max_datasets=max_datasets,excluded=excluded,identifiers=identifiers)
        directory=self.root/'development-inputs'
        if directory.is_symlink():raise ValueError('Unsafe development input directory')
        directory.mkdir(mode=0o700,exist_ok=True)
        for identifier,raw in inputs.items():
            path=directory/f'openml_{identifier}.arff'
            if path.is_symlink():raise ValueError('Unsafe development input path')
            try:
                fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            except FileExistsError:
                from .openml_seed import read_checked
                read_checked(directory,identifier)
            else:
                with os.fdopen(fd,'wb') as stream:stream.write(raw)
        added=0
        with self.db:
            for jid,spec in jobs:
                added+=self.db.execute("INSERT OR IGNORE INTO jobs(job_id,spec_json,status) VALUES(?,?,'pending')",(jid,encode(spec).decode())).rowcount
        return added

    def status(self):return {'counts':dict(self.db.execute('SELECT status,count(*) FROM jobs GROUP BY status').fetchall()),'jobs':[dict(r) for r in self.db.execute('SELECT job_id,status,attempts,elapsed_s,reason,receipt_sha256 FROM jobs ORDER BY rowid')]}

    def recover(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            for row in self.db.execute("SELECT job_id,owner_pid,owner_created,attempts FROM jobs WHERE status='running'").fetchall():
                if not _alive(row['owner_pid'],row['owner_created']):
                    self.db.execute("UPDATE jobs SET status='interrupted',reason='owner_gone',finished_at=? WHERE job_id=?",(datetime.now(timezone.utc).isoformat(),row['job_id']))
                    self.db.execute("UPDATE attempts SET status='interrupted',reason='owner_gone',finished_at=? WHERE job_id=? AND number=?",(datetime.now(timezone.utc).isoformat(),row['job_id'],row['attempts']))
            self.db.commit()
        except BaseException:self.db.rollback();raise

    def run(self,*,max_hours,resume=False,max_jobs=20):
        if type(max_hours) not in (int,float) or not 0<max_hours<=24 or type(max_jobs) is not int or not 1<=max_jobs<=100:raise ValueError('Invalid queue limits')
        if resume:self.recover()
        deadline=time.monotonic()+max_hours*3600;owner=psutil.Process();completed=0
        while completed<max_jobs:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                statuses="('pending','interrupted')" if resume else "('pending')"
                row=self.db.execute('SELECT * FROM jobs WHERE status IN '+statuses+' ORDER BY rowid LIMIT 1').fetchone()
                if row is None:self.db.commit();break
                try:
                    spec=json.loads(row['spec_json'])
                    if not isinstance(spec,dict) or hashlib.sha256(encode(spec)).hexdigest()!=row['job_id']:
                        raise ValueError('Job identity mismatch')
                except (ValueError,TypeError,json.JSONDecodeError):
                    self.db.execute("UPDATE jobs SET status='failed',reason='invalid_spec' WHERE job_id=?",(row['job_id'],));self.db.commit();completed+=1;continue
                if spec.get('source_digest')!=source_digest():
                    self.db.execute("UPDATE jobs SET status='failed',reason='source_changed' WHERE job_id=?",(row['job_id'],));self.db.commit();completed+=1;continue
                try:validate_job(spec)
                except (ValueError,KeyError,TypeError):
                    self.db.execute("UPDATE jobs SET status='failed',reason='invalid_spec' WHERE job_id=?",(row['job_id'],));self.db.commit();completed+=1;continue
                if (spec['environment_digest'],spec['registry_digest']) != job_environment_identity():
                    self.db.execute("UPDATE jobs SET status='failed',reason='environment_changed' WHERE job_id=?",(row['job_id'],));self.db.commit();completed+=1;continue
                remaining=deadline-time.monotonic()
                if remaining < spec['budget_s']+10:self.db.commit();break
                attempt=row['attempts']+1;now=datetime.now(timezone.utc).isoformat()
                self.db.execute("UPDATE jobs SET status='running',attempts=?,owner_pid=?,owner_created=?,started_at=?,reason=NULL WHERE job_id=?",(attempt,owner.pid,owner.create_time(),now,row['job_id']))
                self.db.execute("INSERT INTO attempts(job_id,number,started_at,status) VALUES(?,?,?,'running')",(row['job_id'],attempt,now));self.db.commit()
            except BaseException:self.db.rollback();raise
            directory=self.root/'runs'/row['job_id']/('attempt-'+str(attempt));directory.mkdir(parents=True,exist_ok=False,mode=0o700)
            specfile=directory/'job.json';specfile.write_bytes(encode(spec));os.chmod(specfile,0o600)
            started=time.monotonic();status='failed';reason='worker_failed';receipt=None
            interrupted_by_user=False
            with (directory/'worker.log').open('w') as log:
                environment=os.environ.copy()
                for secret in ('CESR_CONTRIBUTOR_TOKEN','CESR_FORGE_READER_TOKEN','CESR_SIGNING_PASSPHRASE'):
                    environment.pop(secret,None)
                proc=subprocess.Popen([sys.executable,'-m','forge.worker','--job',str(specfile),'--out',str(directory),'--job-id',row['job_id']],cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    code=proc.wait(timeout=min(spec['budget_s']+30,max(.1,deadline-time.monotonic())))
                    report=directory/'receipt.json'
                    if code==0 and report.is_file():
                        try:
                            if report.stat().st_size>65536:raise ValueError('Seed receipt too large')
                            raw=report.read_bytes();parsed=json.loads(raw);validate_receipt(parsed,spec,row['job_id'])
                            if spec['dataset'].get('kind')=='openml_development':
                                frozen=directory/'ev.db'
                                if frozen.is_symlink() or frozen.stat().st_size>64*1024*1024 or hashlib.sha256(frozen.read_bytes()).hexdigest()!=parsed['experience_sha256']:
                                    raise ValueError('Frozen development experience changed')
                            status='succeeded';reason=None;receipt=hashlib.sha256(raw).hexdigest()
                        except (ValueError,TypeError,KeyError,OSError,json.JSONDecodeError):
                            reason='invalid_receipt'
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    interrupted_by_user=isinstance(exc,KeyboardInterrupt)
                    children=[]
                    try:
                        children=psutil.Process(proc.pid).children(recursive=True)
                        for child in children:child.terminate()
                        proc.terminate();proc.wait(timeout=3)
                    except (psutil.NoSuchProcess,subprocess.TimeoutExpired):proc.kill();proc.wait()
                    for child in children:
                        try:child.kill()
                        except psutil.Error:pass
                    status='interrupted';reason='cancelled' if interrupted_by_user else 'deadline'
            elapsed=time.monotonic()-started;finished=datetime.now(timezone.utc).isoformat()
            with self.db:
                self.db.execute('UPDATE jobs SET status=?,finished_at=?,elapsed_s=?,reason=?,receipt_sha256=?,owner_pid=NULL,owner_created=NULL WHERE job_id=?',(status,finished,elapsed,reason,receipt,row['job_id']))
                self.db.execute('UPDATE attempts SET status=?,finished_at=?,elapsed_s=?,reason=? WHERE job_id=? AND number=?',(status,finished,elapsed,reason,row['job_id'],attempt))
            completed+=1
            if interrupted_by_user:raise KeyboardInterrupt
        return self.status()
