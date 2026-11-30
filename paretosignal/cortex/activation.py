"""Explicit offline installation of signed pilot indices and policy packages.

Trusted public keys come from local operator configuration, never the download.
The database atomically updates the active pointer and monotonic high-water marks.
"""
from __future__ import annotations
import base64
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sqlite3
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from paretosignal.collective.contracts import encode
from .packages import _parse, verify_package


def create_index(key, *, revision, sequence, package_sha256, revoked, key_id, expires_at, rollback=False):
    now=datetime.now(timezone.utc)
    index={'format':1,'revision':revision,'channel':'pilot','active_sequence':sequence,'package_sha256':package_sha256,
           'revoked_sequences':sorted(revoked),'created_at':now.isoformat(),'expires_at':expires_at,'key_id':key_id,'rollback':rollback}
    signature=base64.b64encode(key.sign(encode(index))).decode('ascii')
    return encode({'index':index,'signature':signature})


def verify_index(raw, trusted_keys, *, now=None):
    envelope=_parse(raw)
    if not isinstance(envelope,dict) or set(envelope)!={'index','signature'}:raise ValueError('Invalid signed index')
    i=envelope['index']
    if not isinstance(i,dict) or set(i)!={'format','revision','channel','active_sequence','package_sha256','revoked_sequences','created_at','expires_at','key_id','rollback'}:raise ValueError('Invalid index fields')
    if type(i['format']) is not int or i['format']!=1 or type(i['revision']) is not int or not 1<=i['revision']<=2147483647 or i['channel']!='pilot' or type(i['active_sequence']) is not int or not 0<=i['active_sequence']<=2147483647 or type(i['rollback']) is not bool:raise ValueError('Invalid index version')
    if not isinstance(i['revoked_sequences'],list) or len(i['revoked_sequences'])>10000 or any(type(x) is not int or not 1<=x<=2147483647 for x in i['revoked_sequences']) or len(set(i['revoked_sequences']))!=len(i['revoked_sequences']):raise ValueError('Invalid revocation list')
    if i['active_sequence'] in i['revoked_sequences']:raise ValueError('Active package is revoked')
    if i['active_sequence']==0:
        if i['package_sha256'] is not None or i['rollback']:raise ValueError('Invalid baseline index')
    elif not isinstance(i['package_sha256'],str) or len(i['package_sha256'])!=64 or any(c not in '0123456789abcdef' for c in i['package_sha256']):raise ValueError('Invalid package digest')
    if not isinstance(i['key_id'],str) or i['key_id'] not in trusted_keys:raise ValueError('Unknown index key')
    try:
        sig=base64.b64decode(envelope['signature'],validate=True)
        Ed25519PublicKey.from_public_bytes(trusted_keys[i['key_id']]).verify(sig,encode(i))
        created=datetime.fromisoformat(i['created_at'].replace('Z','+00:00'));expires=datetime.fromisoformat(i['expires_at'].replace('Z','+00:00'))
        if created.tzinfo is None or expires.tzinfo is None or expires<=created or expires<=(now or datetime.now(timezone.utc)):raise ValueError('Expired index')
    except Exception as exc:raise ValueError('Invalid signature or expired index') from exc
    return i


class PackageStore:
    def __init__(self, path, trusted_keys):
        self.path=Path(path).expanduser().absolute()
        if self.path.is_symlink() or any(p.is_symlink() for p in self.path.parents if p.exists()):raise ValueError('Unsafe package store path')
        if not isinstance(trusted_keys,dict) or not trusted_keys or any(not isinstance(k,str) or not isinstance(v,bytes) or len(v)!=32 for k,v in trusted_keys.items()):raise ValueError('Explicit pinned public keys required')
        self.keys=dict(trusted_keys);self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        fd=os.open(self.path,os.O_CREAT|os.O_RDWR,0o600);os.close(fd)
        self.db=sqlite3.connect(self.path,timeout=5);self.db.row_factory=sqlite3.Row
        version=self.db.execute('PRAGMA user_version').fetchone()[0]
        tables={r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        if version not in (0,1) or (tables and (not {'state','packages'} <= tables or not tables <= {'state','packages','revoked'})):
            self.db.close();raise ValueError('Unrecognized intelligence store; refusing to modify it')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS state(singleton INTEGER PRIMARY KEY CHECK(singleton=1),revision INTEGER NOT NULL,highest_seq INTEGER NOT NULL,active_seq INTEGER NOT NULL,index_hash TEXT,index_bytes BLOB);
        INSERT OR IGNORE INTO state(singleton,revision,highest_seq,active_seq) VALUES(1,0,0,0);
        CREATE TABLE IF NOT EXISTS packages(seq INTEGER PRIMARY KEY,digest TEXT NOT NULL,body BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS revoked(seq INTEGER PRIMARY KEY);''')
        self.db.execute('PRAGMA user_version=1')
        self.db.commit()

    def close(self):self.db.close()

    def activate(self,index_raw,package_raw=None):
        index=verify_index(index_raw,self.keys);idxhash=hashlib.sha256(index_raw).hexdigest()
        checked=None
        if index['active_sequence']:
            if not isinstance(package_raw,bytes):raise ValueError('Package required')
            checked=verify_package(package_raw,self.keys)
            if checked['manifest']['sequence']!=index['active_sequence'] or checked['sha256']!=index['package_sha256']:raise ValueError('Index/package mismatch')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            state=self.db.execute('SELECT * FROM state WHERE singleton=1').fetchone()
            if index['revision']<state['revision'] or (index['revision']==state['revision'] and idxhash!=state['index_hash']):raise ValueError('Signed index replay')
            seq=index['active_sequence']
            if seq and self.db.execute('SELECT 1 FROM revoked WHERE seq=?',(seq,)).fetchone():raise ValueError('Package was previously revoked')
            if seq and seq<state['highest_seq']:
                old=self.db.execute('SELECT digest FROM packages WHERE seq=?',(seq,)).fetchone()
                if not index['rollback'] or not old or old['digest']!=checked['sha256']:raise ValueError('Rollback requires signed authorization and a previously trusted package')
            elif index['rollback']:raise ValueError('Invalid rollback')
            existing=self.db.execute('SELECT digest FROM packages WHERE seq=?',(seq,)).fetchone() if seq else None
            if existing and existing['digest']!=checked['sha256']:raise ValueError('Sequence already used for different package')
            if seq:self.db.execute('INSERT OR IGNORE INTO packages VALUES(?,?,?)',(seq,checked['sha256'],package_raw))
            for revoked in index['revoked_sequences']:
                self.db.execute('INSERT OR IGNORE INTO revoked VALUES(?)',(revoked,))
                self.db.execute('DELETE FROM packages WHERE seq=?',(revoked,))
            self.db.execute('UPDATE state SET revision=?,highest_seq=?,active_seq=?,index_hash=?,index_bytes=? WHERE singleton=1',
                            (index['revision'],max(state['highest_seq'],seq),seq,idxhash,index_raw))
            # Keep at most two verified packages, preserving the active package.
            self.db.execute('DELETE FROM packages WHERE seq NOT IN (SELECT seq FROM packages ORDER BY (seq=?) DESC,seq DESC LIMIT 2)',(seq,))
            self.db.commit()
        except BaseException:self.db.rollback();raise
        return {'active_sequence':index['active_sequence'],'revision':index['revision'],'channel':'pilot'}

    def active(self):
        from .packages import VerifiedPolicy
        state=self.db.execute('SELECT * FROM state WHERE singleton=1').fetchone()
        if not state['active_seq']:return None
        try:
            index=verify_index(state['index_bytes'],self.keys)
            row=self.db.execute('SELECT * FROM packages WHERE seq=?',(state['active_seq'],)).fetchone()
            if not row or row['seq'] in index['revoked_sequences'] or row['digest']!=index['package_sha256']:return None
            return VerifiedPolicy(bytes(row['body']),self.keys)
        except ValueError:
            return None

    def frozen_snapshot(self):
        """Return exact signed bytes for a reviewed run, after full verification."""
        self.db.execute('BEGIN')
        try:
            state=self.db.execute('SELECT * FROM state WHERE singleton=1').fetchone()
            if not state['active_seq']:
                self.db.commit();return None
            index_raw=bytes(state['index_bytes'])
            row=self.db.execute('SELECT * FROM packages WHERE seq=?',(state['active_seq'],)).fetchone()
            if not row:
                self.db.commit();return None
            body=bytes(row['body']);self.db.commit()
        except BaseException:
            self.db.rollback();raise
        index=verify_index(index_raw,self.keys)
        checked=verify_package(body,self.keys)
        if (index['active_sequence']!=checked['manifest']['sequence'] or
                index['package_sha256']!=checked['sha256'] or
                checked['manifest']['sequence'] in index['revoked_sequences']):
            raise ValueError('Active index and package disagree')
        return {'index':index_raw,'package':body,'sequence':index['active_sequence'],
                'index_sha256':hashlib.sha256(index_raw).hexdigest(),'package_sha256':checked['sha256']}
