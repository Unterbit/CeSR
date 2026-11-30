"""User-local credential storage. Browser clients never receive saved tokens."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import tempfile


def _credential_path(workspace):
    root=Path(os.environ.get('CESR_CREDENTIAL_DIR') or (Path(os.environ['LOCALAPPDATA'])/'CeSR'/'credentials' if os.name=='nt' and os.environ.get('LOCALAPPDATA') else Path.home()/'.config'/'cesr'/'credentials')).expanduser().absolute()
    if root.is_symlink() or any(p.is_symlink() for p in root.parents if p.exists()):raise ValueError('Unsafe credential location')
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    return root/(hashlib.sha256(str(Path(workspace).resolve()).encode()).hexdigest()+'.token')


def valid_token(token):
    return isinstance(token,str) and len(token)==43 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-' for c in token)


def save_credential(workspace,token):
    if not valid_token(token):raise ValueError('Invalid contributor credential')
    path=_credential_path(workspace)
    if path.is_symlink():raise ValueError('Unsafe credential location')
    fd,tmp=tempfile.mkstemp(prefix='.credential-',dir=path.parent)
    try:
        if os.name=='posix':os.fchmod(fd,0o600)
        with os.fdopen(fd,'w',encoding='ascii') as f:f.write(token+'\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        if os.name=='posix':os.chmod(path,0o600)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def get_credential(workspace):
    path=_credential_path(workspace)
    if path.is_symlink():raise ValueError('Unsafe credential location')
    if path.is_file():
        if os.name=='posix' and (path.stat().st_mode & 0o077):raise ValueError('Credential file permissions are too broad')
        if path.stat().st_size>128:raise ValueError('Invalid credential file')
        token=path.read_text(encoding='ascii').strip()
    else:token=os.environ.get('CESR_CONTRIBUTOR_TOKEN','')
    if not valid_token(token):raise ValueError('A contributor credential is required')
    return token
