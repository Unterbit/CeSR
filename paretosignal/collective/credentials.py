"""User-local credential storage. Browser clients never receive saved tokens."""
from __future__ import annotations
import hashlib
import os
import base64
from pathlib import Path
import tempfile


_DPAPI_PREFIX = 'cesr-dpapi-v1:'


def _windows_crypt(data, *, decrypt=False):
    """Protect a credential for the current Windows user with DPAPI."""
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]

    crypt32 = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    result = Blob()
    if decrypt:
        operation = crypt32.CryptUnprotectData
        operation.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
        args = (ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result))
    else:
        operation = crypt32.CryptProtectData
        operation.argtypes = [ctypes.POINTER(Blob), wintypes.LPCWSTR, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
        args = (ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result))
    operation.restype = wintypes.BOOL
    if not operation(*args):
        raise OSError(ctypes.get_last_error(), 'Windows credential protection failed')
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        kernel32.LocalFree(ctypes.cast(result.data, ctypes.c_void_p))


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
    stored = (_DPAPI_PREFIX + base64.b64encode(_windows_crypt(token.encode('ascii'))).decode('ascii')
              if os.name == 'nt' else token)
    fd,tmp=tempfile.mkstemp(prefix='.credential-',dir=path.parent)
    try:
        if os.name=='posix':os.fchmod(fd,0o600)
        with os.fdopen(fd,'w',encoding='ascii') as f:f.write(stored+'\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        if os.name=='posix':os.chmod(path,0o600)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def get_credential(workspace):
    path=_credential_path(workspace)
    if path.is_symlink():raise ValueError('Unsafe credential location')
    if path.is_file():
        if os.name=='posix' and (path.stat().st_mode & 0o077):raise ValueError('Credential file permissions are too broad')
        if path.stat().st_size>16384:raise ValueError('Invalid credential file')
        stored=path.read_text(encoding='ascii').strip()
        if os.name == 'nt' and stored.startswith(_DPAPI_PREFIX):
            try:
                token=_windows_crypt(base64.b64decode(stored[len(_DPAPI_PREFIX):],validate=True),decrypt=True).decode('ascii')
            except (ValueError,UnicodeError,OSError) as exc:
                raise ValueError('Cannot decrypt contributor credential for this Windows user') from exc
        else:
            token=stored
            if os.name == 'nt' and valid_token(token):
                # Migrate a legacy plaintext file only after its contents validate.
                save_credential(workspace,token)
    else:token=os.environ.get('CESR_CONTRIBUTOR_TOKEN','')
    if not valid_token(token):raise ValueError('A contributor credential is required')
    return token
