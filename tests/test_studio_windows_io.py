import json
import os
from pathlib import Path

import pytest

from paretosignal.studio.intake import atomic_json


@pytest.mark.skipif(os.name != 'nt', reason='Windows sharing errors')
def test_atomic_json_retries_transient_windows_sharing_error(tmp_path, monkeypatch):
    path = tmp_path / 'state.json'
    path.write_text('{"old": true}', encoding='utf-8')
    replace = Path.replace
    calls = []

    def temporarily_blocked(source, destination):
        calls.append(1)
        if len(calls) == 1:
            error = PermissionError('sharing violation')
            error.winerror = 32
            raise error
        return replace(source, destination)

    monkeypatch.setattr(Path, 'replace', temporarily_blocked)
    atomic_json(path, {'new': True})
    assert json.loads(path.read_text(encoding='utf-8')) == {'new': True}
    assert len(calls) == 2
    assert list(tmp_path.glob('*.tmp')) == []


@pytest.mark.skipif(os.name != 'nt', reason='Windows sharing errors')
def test_studio_json_read_retries_only_transient_sharing_error(tmp_path,monkeypatch):
    from paretosignal.studio.server import read_json
    path=tmp_path/'state.json';path.write_text('{"status":"running"}',encoding='utf-8')
    original=Path.read_text;calls=[]
    def temporarily_blocked(self,*args,**kwargs):
        calls.append(1)
        if len(calls)<3:
            error=PermissionError('sharing violation');error.winerror=32
            raise error
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',temporarily_blocked)
    assert read_json(path)=={'status':'running'} and len(calls)==3
    calls.clear()
    def errno_only(self,*args,**kwargs):
        calls.append(1)
        if len(calls)==1:raise PermissionError(13,'transient Windows access error')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',errno_only)
    assert read_json(path)=={'status':'running'} and len(calls)==2
    calls.clear()
    def denied(self,*args,**kwargs):
        calls.append(1)
        error=PermissionError('non-sharing failure');error.winerror=123
        raise error
    monkeypatch.setattr(Path,'read_text',denied)
    with pytest.raises(PermissionError):read_json(path)
    assert len(calls)==1


@pytest.mark.skipif(os.name != 'nt', reason='Windows path length limit')
def test_experience_review_in_nested_workspace(tmp_path):
    from fastapi.testclient import TestClient
    from paretosignal.studio.server import create_app

    # The old 64-character digest filename exceeded MAX_PATH here even though
    # the temporary backup and workspace directories themselves were valid.
    workspace = tmp_path / ('w' * max(1, 140 - len(str(tmp_path)) - 1))
    with TestClient(create_app(workspace)) as client:
        data = client.get('/api/samples/homes').content
        response = client.post('/api/inspect', files={'dataset': ('homes.csv', data)},
                               data={'goal': 'Predict sale_price',
                                     'options': json.dumps({'experience_mode': 'read_write'})})
        assert response.status_code == 200, response.text
        assert response.json()['ready']


@pytest.mark.skipif(os.name != 'nt', reason='Windows DPAPI')
def test_windows_credential_encryption_and_legacy_migration(tmp_path, monkeypatch):
    from paretosignal.collective.credentials import _credential_path, get_credential, save_credential

    monkeypatch.setenv('CESR_CREDENTIAL_DIR', str(tmp_path / 'credentials'))
    workspace = tmp_path / 'workspace'
    token = 'A' * 43
    save_credential(workspace, token)
    path = _credential_path(workspace)
    assert token not in path.read_text(encoding='ascii')
    assert get_credential(workspace) == token

    path.write_text(token + '\n', encoding='ascii')
    assert get_credential(workspace) == token
    assert token not in path.read_text(encoding='ascii')

    path.write_text('cesr-dpapi-v1:invalid', encoding='ascii')
    with pytest.raises(ValueError, match='Cannot decrypt'):
        get_credential(workspace)
