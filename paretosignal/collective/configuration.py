"""Locally provisioned endpoints; Studio never accepts URLs from a browser."""
from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
from .client import validate_endpoint


def _path(workspace):
    root=Path(workspace).expanduser().absolute()
    if root.is_symlink() or any(p.is_symlink() for p in root.parents if p.exists()):raise ValueError('Unsafe workspace path')
    folder=root/'intelligence'
    if folder.is_symlink():raise ValueError('Unsafe configuration path')
    return folder/'network.json'


def write_config(workspace,endpoint,release_source,*,allow_loopback_http=False):
    endpoint=validate_endpoint(endpoint,allow_loopback_http=allow_loopback_http)
    if release_source is not None:
        from paretosignal.cortex.update import source_url
        release_source=source_url(release_source,allow_loopback_http=allow_loopback_http)
    path=_path(workspace);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    if path.is_symlink():raise ValueError('Unsafe configuration path')
    data={'format':1,'nexus_endpoint':endpoint,'release_source':release_source,'local_test':bool(allow_loopback_http)}
    fd,temp=tempfile.mkstemp(prefix='.network-',dir=path.parent)
    try:
        if os.name=='posix':os.fchmod(fd,0o600)
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(data,f,sort_keys=True);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return data


def read_config(workspace):
    path=_path(workspace)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>4096:raise ValueError('Connection is not configured by the operator')
    data=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data,dict) or set(data)!={'format','nexus_endpoint','release_source','local_test'} or data['format']!=1 or type(data['local_test']) is not bool:raise ValueError('Invalid connection configuration')
    # Local HTTP is honored only in an explicitly configured test environment.
    local=data['local_test'] and os.environ.get('CESR_LOCAL_NEXUS_TEST')=='1'
    data['nexus_endpoint']=validate_endpoint(data['nexus_endpoint'],allow_loopback_http=local)
    if data['release_source'] is not None:
        from paretosignal.cortex.update import source_url
        data['release_source']=source_url(data['release_source'],allow_loopback_http=local)
    return data
