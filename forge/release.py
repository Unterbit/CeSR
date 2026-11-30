"""Operator-controlled local pilot signing; never publishes or contacts GitHub."""
from __future__ import annotations
import base64
from datetime import datetime,timedelta,timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import shutil
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from paretosignal.collective.contracts import encode
from paretosignal.cortex.empirical import fit
from paretosignal.cortex.packages import make_package
from paretosignal.cortex.activation import create_index, verify_index
from .private_files import open_private_exclusive


def create_key(key_path,public_path,key_id,passphrase):
    key_path=Path(key_path).expanduser().absolute();public_path=Path(public_path).expanduser().absolute()
    if not isinstance(passphrase,bytes) or len(passphrase)<12:raise ValueError('Use a signing key passphrase of at least 12 bytes')
    if key_path.exists() or public_path.exists() or key_path.is_symlink() or public_path.is_symlink():raise ValueError('Refusing to overwrite key files')
    if any(x.is_symlink() for x in (*key_path.parents,*public_path.parents) if x.exists()):raise ValueError('Unsafe key path')
    if not isinstance(key_id,str) or not key_id or len(key_id)>64 or not all(c.isalnum() or c in '-_' for c in key_id):raise ValueError('Invalid key ID')
    key=Ed25519PrivateKey.generate()
    private=key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.BestAvailableEncryption(passphrase))
    public=key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)
    key_path.parent.mkdir(parents=True,exist_ok=True,mode=0o700);public_path.parent.mkdir(parents=True,exist_ok=True)
    fd=open_private_exclusive(key_path)
    with os.fdopen(fd,'wb') as stream:stream.write(private)
    try:
        fd=os.open(public_path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
        with os.fdopen(fd,'wb') as stream:stream.write(encode({key_id:base64.b64encode(public).decode()}))
    except BaseException:
        key_path.unlink(missing_ok=True);raise
    return {'key_id':key_id,'private_key':str(key_path),'public_key':str(public_path)}


def build(snapshot_raw,candidate_raw,reader,key_path,passphrase,*,key_id,sequence,revision,revoked,out,approved=False,private_review_approved=False):
    if approved is not True:raise ValueError('Explicit operator approval is required')
    if len(snapshot_raw)>64*1024*1024 or len(candidate_raw)>5*1024*1024:raise ValueError('Input too large')
    snapshot=json.loads(snapshot_raw);candidate=json.loads(candidate_raw)
    if not isinstance(candidate,dict) or set(candidate) not in ({'format','snapshot_sha256','exclusions','policy'},{'format','snapshot_sha256','exclusions','include_private','policy'}) or candidate['format']!=1:raise ValueError('Invalid candidate')
    include_private=candidate.get('include_private',False)
    if type(include_private) is not bool or (include_private and private_review_approved is not True):raise ValueError('Explicit private aggregate review is required')
    if candidate['snapshot_sha256']!=hashlib.sha256(snapshot_raw).hexdigest():raise ValueError('Snapshot digest mismatch')
    # A stale or locally modified export cannot be promoted: repeat the actual
    # authenticated accepted-only export and compare the complete bytes.
    reader.assert_current(snapshot);current=reader.export()
    if hashlib.sha256(encode(current)).hexdigest()!=candidate['snapshot_sha256']:raise ValueError('Snapshot changed; retrain before release')
    policy=fit(snapshot['records'],exclusions=candidate['exclusions'],include_private=include_private)
    if encode(policy)!=encode(candidate['policy']):raise ValueError('Candidate does not reproduce from accepted evidence')
    keypath=Path(key_path).expanduser().absolute()
    if keypath.is_symlink() or any(p.is_symlink() for p in keypath.parents if p.exists()) or keypath.stat().st_size>65536:raise ValueError('Unsafe signing key')
    key=serialization.load_pem_private_key(keypath.read_bytes(),password=passphrase)
    if not isinstance(key,Ed25519PrivateKey):raise ValueError('Signing key must be Ed25519')
    expires=(datetime.now(timezone.utc)+timedelta(days=30)).isoformat()
    package=make_package(policy,key,sequence=sequence,key_id=key_id,expires_at=expires)
    index=create_index(key,revision=revision,sequence=sequence,package_sha256=hashlib.sha256(package).hexdigest(),revoked=revoked,key_id=key_id,expires_at=expires)
    public=key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)
    verify_index(index,{key_id:public})
    reader.assert_current(snapshot)
    dest=Path(out).expanduser().absolute()
    if dest.exists() or dest.is_symlink() or any(p.is_symlink() for p in dest.parents if p.exists()):raise ValueError('Choose a new safe release directory')
    dest.parent.mkdir(parents=True,exist_ok=True);temp=Path(tempfile.mkdtemp(prefix='.cesr-release-',dir=dest.parent))
    try:
        (temp/f'cesr-intelligence-pilot-{sequence}.json').write_bytes(package)
        (temp/'index.json').write_bytes(index)
        (temp/'validation.json').write_bytes(encode({'channel':'pilot','status':'experimental','published':False,'source_counts':policy['source_counts'],'literature_parity_established':False}))
        os.rename(temp,dest)
    finally:
        if temp.exists():shutil.rmtree(temp)
    return {'directory':str(dest),'package_sha256':hashlib.sha256(package).hexdigest(),'sequence':sequence,'published':False,'validation_status':'experimental'}
