"""Windows current-user-protected passphrase for a local encrypted signing key."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

from .private_files import open_private_exclusive
from .release import create_key


def _directory(path):
    directory = Path(path).expanduser().absolute()
    if directory.is_symlink() or any(p.is_symlink() for p in directory.parents if p.exists()):
        raise ValueError('Unsafe signing vault path')
    return directory


def create_vault(directory, key_id):
    if os.name != 'nt':
        raise ValueError('The current-user signing vault requires Windows DPAPI')
    from paretosignal.collective.credentials import _windows_crypt
    root = _directory(directory)
    if root.exists():
        raise ValueError('Signing vault already exists; refusing to overwrite it')
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    passphrase = secrets.token_urlsafe(48).encode('ascii')
    protected = _windows_crypt(passphrase)
    fd = open_private_exclusive(root/'passphrase.dpapi')
    with os.fdopen(fd, 'wb') as stream:
        stream.write(protected)
        stream.flush()
        os.fsync(stream.fileno())
    # Preserve the passphrase file on failure so interrupted setup is visible.
    return create_key(root/'private.pem', root/'public_keys.json', key_id, passphrase)


def load_passphrase(directory):
    if os.name != 'nt':
        raise ValueError('The current-user signing vault requires Windows DPAPI')
    from paretosignal.collective.credentials import _windows_crypt
    root = _directory(directory)
    path = root/'passphrase.dpapi'
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
        raise ValueError('Invalid signing vault')
    try:
        secret = _windows_crypt(path.read_bytes(), decrypt=True)
    except OSError as exc:
        raise ValueError('Cannot unlock signing vault for this Windows user') from exc
    if len(secret) < 12 or len(secret) > 256:
        raise ValueError('Invalid signing vault passphrase')
    return secret


def create_recovery_copy(directory, destination):
    """Create an encrypted portable key and separately protected recovery password."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from paretosignal.cortex.trust import load_trusted_keys

    vault = _directory(directory)
    target = _directory(destination)
    if target.exists():
        raise ValueError('Recovery directory already exists; refusing to overwrite it')
    private = vault/'private.pem'
    if private.is_symlink() or not private.is_file() or private.stat().st_size > 65536:
        raise ValueError('Invalid signing key')
    key = serialization.load_pem_private_key(private.read_bytes(), password=load_passphrase(vault))
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError('Signing key must be Ed25519')
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    if public not in load_trusted_keys(vault/'public_keys.json').values():
        raise ValueError('Public key does not match the signing key')
    recovery_password = secrets.token_urlsafe(48).encode('ascii')
    encrypted = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.BestAvailableEncryption(recovery_password))
    # Verify the portable copy before writing either protected file.
    check = serialization.load_pem_private_key(encrypted, password=recovery_password)
    if check.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw) != public:
        raise ValueError('Recovery copy verification failed')
    target.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, raw in (('private-recovery.pem', encrypted), ('recovery-password.txt', recovery_password+b'\n')):
        fd = open_private_exclusive(target/name)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    (target/'public_keys.json').write_bytes((vault/'public_keys.json').read_bytes())
    return {'directory': str(target), 'verified': True,
            'warning': 'Store the encrypted key and recovery password securely on separate offline media.'}
