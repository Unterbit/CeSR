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
