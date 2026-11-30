"""Private consent ledger and immutable outbox; no network work occurs here."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import sqlite3
import uuid
from datetime import datetime, timezone
from .contracts import encode, strict_load, validate_batch


def utcnow(): return datetime.now(timezone.utc).isoformat()


class Outbox:
    def __init__(self, path):
        self.path = Path(path).expanduser().absolute()
        if self.path.is_symlink() or any(p.is_symlink() for p in self.path.parents if p.exists()):
            raise ValueError('Unsafe outbox path')
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600); os.close(fd)
        self.db = sqlite3.connect(self.path, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA busy_timeout=5000')
        version=self.db.execute('PRAGMA user_version').fetchone()[0]
        tables={r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        recognized={'consent','previews','withdrawal_requests','tokens','batches'}
        if version not in (0,1) or (tables and (not {'consent','tokens','batches'} <= tables or not tables <= recognized)):
            self.db.close();raise ValueError('Unrecognized outbox database; refusing to modify it')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS consent(id INTEGER PRIMARY KEY CHECK(id=1), mode TEXT NOT NULL CHECK(mode IN ('offline','receive_only','contribute')), policy INTEGER NOT NULL, granted_at TEXT, revoked INTEGER NOT NULL CHECK(revoked IN (0,1)), scope TEXT NOT NULL);
        INSERT OR IGNORE INTO consent(id,mode,policy,granted_at,revoked,scope) VALUES(1,'offline',1,NULL,1,'public_development');
        CREATE TABLE IF NOT EXISTS previews(preview_id TEXT PRIMARY KEY, payload BLOB NOT NULL, consent_at TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS withdrawal_requests(request_id TEXT PRIMARY KEY,scope TEXT NOT NULL,token TEXT NOT NULL,state TEXT NOT NULL,created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tokens(kind TEXT NOT NULL, local_id TEXT NOT NULL, token TEXT NOT NULL UNIQUE, PRIMARY KEY(kind,local_id));
        CREATE TABLE IF NOT EXISTS batches(batch_id TEXT PRIMARY KEY, payload BLOB NOT NULL, digest TEXT NOT NULL, consent_at TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, receipt TEXT, last_error TEXT, created_at TEXT NOT NULL, next_attempt_at TEXT, lease_until TEXT);
        ''')
        if 'endpoint' not in {r[1] for r in self.db.execute('PRAGMA table_info(consent)')}:
            self.db.execute('ALTER TABLE consent ADD COLUMN endpoint TEXT')
        self.db.execute('PRAGMA user_version=1')
        self.db.commit()

    def close(self): self.db.close()
    def status(self):
        c = dict(self.db.execute('SELECT * FROM consent WHERE id=1').fetchone())
        return {'mode':c['mode'], 'consent_policy':c['policy'], 'scope':c['scope'], 'revoked':bool(c['revoked']), 'granted_at':c['granted_at'], 'endpoint':c['endpoint'], 'counts':dict(self.db.execute('SELECT state,count(*) FROM batches GROUP BY state').fetchall()),
                'batches':[dict(row) for row in self.db.execute('SELECT batch_id,state,attempts,last_error,next_attempt_at FROM batches ORDER BY created_at DESC LIMIT 100')],
                'withdrawals':[dict(row) for row in self.db.execute('SELECT request_id,scope,state,created_at FROM withdrawal_requests ORDER BY created_at DESC LIMIT 100')]}

    def configure(self, mode, *, authorized=False, endpoint=None, allow_loopback_http=False, scope='public_development', private_authorized=False, unrestricted_confirmed=False):
        if mode not in ('offline','receive_only','contribute'): raise ValueError('Unknown network mode')
        if scope not in ('public_development','reviewed_private_aggregate'):raise ValueError('Unsupported contribution scope')
        if mode == 'contribute' and authorized is not True: raise ValueError('Explicit contribution authorization is required')
        if mode == 'contribute' and scope=='reviewed_private_aggregate' and (private_authorized is not True or unrestricted_confirmed is not True):
            raise ValueError('Private aggregate sharing requires project authorization and confirmation that data are not restricted or regulated')
        if mode == 'contribute':
            from .client import validate_endpoint
            endpoint=validate_endpoint(endpoint,allow_loopback_http=allow_loopback_http)
        with self.db:
            if mode == 'contribute':
                # A new grant is a new authorization boundary. Old previews and
                # unsent batches must never inherit it silently.
                self.db.execute("DELETE FROM batches WHERE state != 'acknowledged'")
                self.db.execute('DELETE FROM previews')
                self.db.execute("UPDATE consent SET mode=?,policy=?,granted_at=?,revoked=0,scope=?,endpoint=? WHERE id=1", (mode,2 if scope=='reviewed_private_aggregate' else 1,utcnow(),scope,endpoint))
            else:
                self.db.execute('UPDATE consent SET mode=?,revoked=1 WHERE id=1',(mode,))
                # Revocation must immediately discard all not-yet-acknowledged payloads.
                self.db.execute("DELETE FROM batches WHERE state != 'acknowledged'")
                self.db.execute("DELETE FROM previews")

    def require_consent(self):
        c = dict(self.db.execute('SELECT * FROM consent WHERE id=1').fetchone())
        if c['mode'] != 'contribute' or c['revoked'] or (c['scope'],c['policy']) not in {('public_development',1),('reviewed_private_aggregate',2)} or not c['granted_at'] or not c['endpoint']:
            raise ValueError('Current contribution consent is required')
        return c

    def token(self, kind, local_id):
        if kind not in ('task','run','event') or not isinstance(local_id,str) or not local_id: raise ValueError('Invalid local identity')
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO tokens VALUES(?,?,?)',(kind,local_id,str(uuid.uuid4())))
            return self.db.execute('SELECT token FROM tokens WHERE kind=? AND local_id=?',(kind,local_id)).fetchone()[0]

    def save_preview(self, batches, *, expected_consent_at=None):
        if not batches or len(batches) > 100: raise ValueError('No eligible batches to preview')
        for batch in batches: validate_batch(batch)
        payload = encode(batches)
        if len(payload) > 100 * 32768: raise ValueError('Preview too large')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            consent = self.require_consent()
            if any(b['data_scope']!=consent['scope'] or b['consent_policy']!=consent['policy'] for b in batches):raise ValueError('Contribution scope differs from current consent')
            if expected_consent_at is not None and consent['granted_at'] != expected_consent_at:
                raise ValueError('Consent changed; review again')
            preview_id = str(uuid.uuid4())
            self.db.execute('INSERT INTO previews VALUES(?,?,?,?)',(preview_id,payload,consent['granted_at'],utcnow()))
            self.db.commit()
        except BaseException:
            self.db.rollback(); raise
        return preview_id

    def approve_preview(self, preview_id):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            consent = self.require_consent()
            row = self.db.execute('SELECT * FROM previews WHERE preview_id=?',(preview_id,)).fetchone()
            if not row or row['consent_at'] != consent['granted_at']: raise ValueError('Preview is missing or consent changed; preview again')
            # Locally generated preview can exceed an individual batch cap.
            import json
            batches = json.loads(row['payload'])
            if any(b['data_scope']!=consent['scope'] or b['consent_policy']!=consent['policy'] for b in batches):raise ValueError('Contribution scope differs from current consent')
            count,size = self.db.execute("SELECT count(*),coalesce(sum(length(payload)),0) FROM batches WHERE state!='acknowledged'").fetchone()
            encoded = [encode(b) for b in batches]
            if count+len(encoded)>5000 or size+sum(map(len,encoded))>100*1024*1024: raise ValueError('Outbox capacity reached')
            for batch,raw in zip(batches,encoded):
                validate_batch(batch)
                self.db.execute('INSERT INTO batches(batch_id,payload,digest,consent_at,state,created_at) VALUES(?,?,?,?,?,?)',
                    (batch['batch_id'],raw,hashlib.sha256(raw).hexdigest(),consent['granted_at'],'pending',utcnow()))
            self.db.execute('DELETE FROM previews WHERE preview_id=?',(preview_id,))
            self.db.commit()
            return len(batches)
        except BaseException:
            self.db.rollback(); raise

    def enqueue(self, batch):
        validate_batch(batch)
        payload = encode(batch); digest = hashlib.sha256(payload).hexdigest()
        self.db.execute('BEGIN IMMEDIATE')
        try:
            consent = self.require_consent()
            if batch['data_scope']!=consent['scope'] or batch['consent_policy']!=consent['policy']:raise ValueError('Contribution scope differs from current consent')
            count, size = self.db.execute("SELECT count(*),coalesce(sum(length(payload)),0) FROM batches WHERE state!='acknowledged'").fetchone()
            if count >= 5000 or size + len(payload) > 100 * 1024 * 1024: raise ValueError('Outbox capacity reached')
            old = self.db.execute('SELECT digest FROM batches WHERE batch_id=?',(batch['batch_id'],)).fetchone()
            if old and old[0] != digest: raise ValueError('Batch id conflict')
            self.db.execute('INSERT OR IGNORE INTO batches(batch_id,payload,digest,consent_at,state,created_at) VALUES(?,?,?,?,?,?)', (batch['batch_id'],payload,digest,consent['granted_at'],'pending',utcnow()))
            self.db.commit()
        except BaseException:
            self.db.rollback(); raise
        return digest

    def pending(self):
        self.require_consent()
        return [(row['batch_id'], strict_load(row['payload'])) for row in self.db.execute("SELECT batch_id,payload FROM batches WHERE state='pending' ORDER BY created_at")]

    def retry(self, batch_id):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.require_consent()
            cursor=self.db.execute("UPDATE batches SET state='pending',attempts=0,next_attempt_at=NULL,last_error=NULL WHERE batch_id=? AND state IN ('blocked_auth','paused_retry','retry_wait')",(batch_id,))
            if cursor.rowcount!=1:raise ValueError('Retryable batch not found')
            self.db.commit()
        except BaseException:
            self.db.rollback();raise
