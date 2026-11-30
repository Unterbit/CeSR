"""Read an explicitly provisioned local keyring; downloaded keys are never trusted."""
from __future__ import annotations
import base64,json
from pathlib import Path


def load_trusted_keys(path):
    p=Path(path).expanduser().absolute()
    if p.is_symlink() or any(x.is_symlink() for x in p.parents if x.exists()) or not p.is_file() or p.stat().st_size>65536:raise ValueError('Unsafe trusted key configuration')
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('Duplicate key ID')
            d[k]=v
        return d
    raw=json.loads(p.read_text(encoding='utf-8'),object_pairs_hook=pairs)
    if not isinstance(raw,dict) or not 1<=len(raw)<=20:raise ValueError('Invalid trusted key configuration')
    result={}
    for key,value in raw.items():
        if not isinstance(key,str) or not 1<=len(key)<=64 or not all(c.isalnum() or c in '_-' for c in key) or not isinstance(value,str):raise ValueError('Invalid key ID')
        try:decoded=base64.b64decode(value,validate=True)
        except Exception as exc:raise ValueError('Invalid public key') from exc
        if len(decoded)!=32:raise ValueError('Invalid Ed25519 public key')
        result[key]=decoded
    return result
