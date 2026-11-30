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
