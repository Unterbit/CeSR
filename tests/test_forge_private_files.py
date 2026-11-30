import csv
import os
import re
import subprocess

import pytest

from forge.operator import _private_new


@pytest.mark.skipif(os.name != 'nt', reason='Windows DACL behavior')
def test_operator_credential_has_no_inherited_access(tmp_path):
    import ctypes
    from ctypes import wintypes

    path = tmp_path / 'test.token'
    _private_new(path, 'A' * 43)
    advapi = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    advapi.GetNamedSecurityInfoW.argtypes = [wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD,
                                             ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                             ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    advapi.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(wintypes.LPWSTR), ctypes.c_void_p]
    advapi.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL
    descriptor, text = ctypes.c_void_p(), wintypes.LPWSTR()
    error = advapi.GetNamedSecurityInfoW(str(path), 1, 4, None, None, None, None, ctypes.byref(descriptor))
    assert error == 0
    try:
        assert advapi.ConvertSecurityDescriptorToStringSecurityDescriptorW(descriptor, 1, 4, ctypes.byref(text), None)
        try:
            acl = text.value
        finally:
            kernel.LocalFree(ctypes.cast(text, ctypes.c_void_p))
    finally:
        kernel.LocalFree(descriptor)
    identity = subprocess.run(['whoami.exe', '/user', '/fo', 'csv', '/nh'],
                              capture_output=True, text=True, check=True).stdout
    user_sid = next(csv.reader(identity.splitlines()))[1]
    assert 'D:P' in acl  # Protected: no ACEs inherited from the output folder.
    dacl = acl.split('D:P', 1)[1].split('S:', 1)[0]
    assert set(re.findall(r'\(A;;FA;;;([^)]*)\)', dacl)) == {user_sid, 'SY', 'BA'}
    assert dacl.count('(') == 3
    with pytest.raises(FileExistsError):
        _private_new(path, 'B' * 43)
    assert path.read_text(encoding='ascii').strip() == 'A' * 43


@pytest.mark.skipif(os.name != 'nt', reason='Windows DPAPI signing vault')
def test_signing_vault_unlocks_encrypted_key_and_rejects_corruption(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from forge.signing_vault import create_vault, load_passphrase, create_recovery_copy

    root = tmp_path / 'vault'
    create_vault(root, 'test-key')
    passphrase = load_passphrase(root)
    key = serialization.load_pem_private_key((root/'private.pem').read_bytes(), password=passphrase)
    assert isinstance(key, Ed25519PrivateKey)
    assert passphrase not in (root/'passphrase.dpapi').read_bytes()
    recovery = tmp_path/'recovery'
    assert create_recovery_copy(root, recovery)['verified']
    recovered = serialization.load_pem_private_key((recovery/'private-recovery.pem').read_bytes(),
                                                    password=(recovery/'recovery-password.txt').read_bytes().strip())
    assert recovered.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw) == key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    with pytest.raises(ValueError, match='already exists'):
        create_vault(root, 'test-key')
    (root/'passphrase.dpapi').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='Cannot unlock'):
        load_passphrase(root)
