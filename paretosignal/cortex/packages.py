"""Experimental Ed25519-signed declarative policy envelopes.

This is an offline verification primitive, not a complete release-channel updater:
no production key, signed index, revocation list, or automatic activation exists.
"""
from __future__ import annotations
import base64
from datetime import datetime, timezone
import hashlib
import json
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from paretosignal.collective.contracts import CATALOGUE_DIGEST, encode
from .empirical import validate_policy

MAX_PACKAGE=5*1024*1024


def read_bounded_file(path, limit=MAX_PACKAGE):
    from pathlib import Path
    path=Path(path).expanduser().absolute()
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p.exists()):raise ValueError('Unsafe input path')
    if not path.is_file():raise ValueError('Input must be a regular file')
    with path.open('rb') as stream:raw=stream.read(limit+1)
    if len(raw)>limit:raise ValueError('Input too large')
    return raw


def _parse(raw):
    if not isinstance(raw,bytes) or len(raw)>MAX_PACKAGE:raise ValueError('Invalid package size')
    def pairs(items):
        o={}
        for k,v in items:
            if k in o:raise ValueError('Duplicate key')
            o[k]=v
        return o
    def invalid(_):raise ValueError('Nonfinite number')
    try:return json.loads(raw.decode('utf-8'),object_pairs_hook=pairs,parse_constant=invalid)
    except (UnicodeDecodeError,json.JSONDecodeError,RecursionError) as exc:raise ValueError('Invalid package JSON') from exc


def make_package(policy, key, *, sequence, key_id, expires_at):
    validate_policy(policy)
    if type(sequence) is not int or not 1<=sequence<=2147483647 or not isinstance(key_id,str) or not 1<=len(key_id)<=64 or not all(c.isalnum() or c in '-_' for c in key_id):raise ValueError('Invalid release identity')
    now=datetime.now(timezone.utc)
    expires=datetime.fromisoformat(expires_at.replace('Z','+00:00'))
    if expires.tzinfo is None or expires<=now:raise ValueError('Invalid expiry')
    manifest={'format':1,'sequence':sequence,'channel':'pilot','created_at':now.isoformat(),'expires_at':expires.isoformat(),
              'key_id':key_id,'registry_digest':CATALOGUE_DIGEST,'feature_schema':1,'validation_status':'experimental',
              'min_app_version':'0.17.0','max_app_version_exclusive':'0.18.0',
              'policy_sha256':hashlib.sha256(encode(policy)).hexdigest()}
    signature=base64.b64encode(key.sign(encode(manifest))).decode('ascii')
    raw=encode({'manifest':manifest,'policy':policy,'signature':signature})
    if len(raw)>MAX_PACKAGE:raise ValueError('Package too large')
    return raw


def verify_package(raw, trusted_keys, *, minimum_sequence=0, now=None):
    envelope=_parse(raw)
    if not isinstance(envelope,dict) or set(envelope)!={'manifest','policy','signature'}:raise ValueError('Invalid envelope')
    m=envelope['manifest']
    if not isinstance(m,dict) or set(m)!={'format','sequence','channel','created_at','expires_at','key_id','registry_digest','feature_schema','validation_status','min_app_version','max_app_version_exclusive','policy_sha256'}:raise ValueError('Invalid manifest')
    if m['format']!=1 or type(m['format']) is not int or m['channel']!='pilot' or m['validation_status']!='experimental' or type(m['feature_schema']) is not int or m['feature_schema']!=1 or m['registry_digest']!=CATALOGUE_DIGEST:raise ValueError('Incompatible package')
    if type(m['sequence']) is not int or m['sequence']<minimum_sequence or not 1<=m['sequence']<=2147483647:raise ValueError('Package replay or invalid sequence')
    if not isinstance(m['key_id'],str) or m['key_id'] not in trusted_keys:raise ValueError('Unknown signing key')
    try:
        signature=base64.b64decode(envelope['signature'],validate=True)
        Ed25519PublicKey.from_public_bytes(trusted_keys[m['key_id']]).verify(signature,encode(m))
    except Exception as exc:raise ValueError('Invalid signature') from exc
    import re
    from paretosignal.studio import __version__
    def version(value):
        if not isinstance(value,str) or not re.fullmatch(r'\d{1,3}\.\d{1,3}\.\d{1,3}',value):raise ValueError('Invalid app version')
        return tuple(map(int,value.split('.')))
    if not version(m['min_app_version'])<=version(__version__)<version(m['max_app_version_exclusive']):raise ValueError('Incompatible app version')
    try:
        expiry=datetime.fromisoformat(m['expires_at'].replace('Z','+00:00'));created=datetime.fromisoformat(m['created_at'].replace('Z','+00:00'))
        if expiry.tzinfo is None or created.tzinfo is None or expiry<=created or expiry<=(now or datetime.now(timezone.utc)):raise ValueError('Expired package')
    except (AttributeError,TypeError) as exc:raise ValueError('Invalid timestamps') from exc
    policy=validate_policy(envelope['policy'])
    if hashlib.sha256(encode(policy)).hexdigest()!=m['policy_sha256']:raise ValueError('Policy digest mismatch')
    return {'manifest':m,'policy':policy,'sha256':hashlib.sha256(raw).hexdigest()}


class VerifiedPolicy:
    """An explicitly supplied, signature-checked in-memory pilot snapshot.

    The caller owns trusted key configuration and snapshot lifecycle. This is
    a developer-facing primitive, not a signed-index or auto-update mechanism.
    """
    def __init__(self, raw, trusted_keys, *, minimum_sequence=0):
        checked = verify_package(raw, trusted_keys, minimum_sequence=minimum_sequence)
        self._bytes = encode(checked['policy'])
        self.sha256 = checked['sha256']
        self.sequence = checked['manifest']['sequence']

    def recommend(self, profile, task, candidates, *, folds, excluded_lineages=()):
        from .empirical import recommend
        return recommend(json.loads(self._bytes), profile, task, candidates,
                         folds=folds, excluded_lineages=excluded_lineages)
