"""Small local, resumable developer queue for explicitly approved synthetic jobs."""
from __future__ import annotations
import hashlib
import json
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
    if not isinstance(m,dict) or set(m)!={'format','datasets'} or type(m['format']) is not int or m['format']!=1 or not isinstance(m['datasets'],list) or not 1<=len(m['datasets'])<=20:raise ValueError('Invalid manifest')
    seen=set()
    for d in m['datasets']:
        if not isinstance(d,dict) or set(d)!={'catalogue_id','generator','generator_seed','rows','features','role'}:raise ValueError('Invalid dataset entry')
        if d['catalogue_id'] not in ('dev.synthetic.001','dev.synthetic.002','dev.synthetic.003') or d['catalogue_id'] in seen:raise ValueError('Unsupported or duplicate dataset')
        seen.add(d['catalogue_id'])
        if d['generator']!='sklearn_make_classification' or d['role'] not in ('meta_train','development'):raise ValueError('Only explicitly authorized development TRAIN jobs are allowed')
        if type(d['generator_seed']) is not int or not 0<=d['generator_seed']<=2**31-1 or type(d['rows']) is not int or not 60<=d['rows']<=10000 or type(d['features']) is not int or not 5<=d['features']<=100:raise ValueError('Invalid generator parameters')
    return m


def source_digest():
    parts = ('paretosignal/automl/engine.py','paretosignal/automl/registry.py','paretosignal/automl/worker.py','forge/worker.py',
             'paretosignal/collective/public_catalogue_v1.json')
    digest=hashlib.sha256()
    for part in parts:
        raw=(ROOT/part).read_bytes();digest.update(len(raw).to_bytes(8,'big'));digest.update(raw)
    return digest.hexdigest()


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
    def enqueue(self,manifest,*,budget,seeds=1,threads=1):
        validate_manifest(manifest)
        if type(seeds) is not int or not 1<=seeds<=10 or type(threads) is not int or not 1<=threads<=8 or type(budget) not in (int,float) or not 5<=budget<=3600:raise ValueError('Invalid job limits')
        digest=source_digest();added=0
        with self.db:
            for d in manifest['datasets']:
                for seed in range(seeds):
                    spec={'dataset':d,'budget_s':budget,'seed':42+seed,'threads':threads,'source_digest':digest,'policy':'cold'}
                    jid=hashlib.sha256(encode(spec)).hexdigest()
                    cursor=self.db.execute("INSERT OR IGNORE INTO jobs(job_id,spec_json,status) VALUES(?,?,'pending')",(jid,encode(spec).decode()))
                    added+=cursor.rowcount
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
                spec=json.loads(row['spec_json'])
                if spec['source_digest']!=source_digest():
                    self.db.execute("UPDATE jobs SET status='failed',reason='source_changed' WHERE job_id=?",(row['job_id'],));self.db.commit();completed+=1;continue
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
                proc=subprocess.Popen([sys.executable,'-m','forge.worker','--job',str(specfile),'--out',str(directory)],cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    code=proc.wait(timeout=min(spec['budget_s']+30,max(.1,deadline-time.monotonic())))
                    report=directory/'receipt.json'
                    if code==0 and report.is_file():status='succeeded';reason=None;receipt=hashlib.sha256(report.read_bytes()).hexdigest()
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
