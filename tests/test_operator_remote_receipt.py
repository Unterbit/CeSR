import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from forge import operator


def test_remote_file_import_checks_written_row_without_exposing_hash(tmp_path, monkeypatch):
    nexus = tmp_path / 'nexus'
    executable = nexus / 'node_modules' / '.bin' / ('wrangler.cmd' if os.name == 'nt' else 'wrangler')
    executable.parent.mkdir(parents=True)
    executable.write_text('fixture', encoding='utf-8')
    monkeypatch.setattr(operator, 'ROOT', tmp_path)
    ident = 'c28b64d6-a2a7-407e-9101-c6ae6b3d41e5'
    token_hash = 'a' * 64
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if '--file' in command:
            result = [{'success': True, 'results': [{'Total queries executed': 1, 'Rows written': 1}]}]
            return SimpleNamespace(returncode=0, stdout='progress\n' + json.dumps(result))
        result = [{'success': True, 'results': [{'installation_id': ident, 'token_hash': token_hash, 'active': 1}]}]
        return SimpleNamespace(returncode=0, stdout=json.dumps(result))

    monkeypatch.setattr(operator.subprocess, 'run', run)
    operator._run('pilot', 'INSERT fixture;', expected_id=ident, expected_hash=token_hash,
                  remote=True, confirm_remote=True)
    assert len(calls) == 2
    assert all(token_hash not in ' '.join(command) for command in calls)

    def no_write(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=json.dumps(
            [{'success': True, 'results': [{'Total queries executed': 1, 'Rows written': 0}]}]))

    monkeypatch.setattr(operator.subprocess, 'run', no_write)
    with pytest.raises(ValueError, match='did not change'):
        operator._run('pilot', 'UPDATE fixture;', expected_id=ident, expected_active=0,
                      remote=True, confirm_remote=True)
