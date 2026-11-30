import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('collective_packager_test', ROOT / 'scripts/package_collective_pilot.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_release_collection_excludes_credentials_and_rejects_live_nexus_config(tmp_path):
    source = tmp_path / 'source'
    for name in ('app.py', 'pyproject.toml', 'scripts/apply_update.py', 'scripts/check_runtime.py', 'static/index.html'):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture', encoding='utf-8')
    for name in ('forge/credentials/secret.txt', 'forge/secrets/key.txt', 'forge/loose.token',
                 'forge/credentials.json', 'forge/live.sqlite3', 'forge/data/research.csv',
                 'nexus/wrangler.production.jsonc', 'nexus/private.pem'):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('private-fixture', encoding='utf-8')
    config = source / 'nexus/wrangler.jsonc'
    config.write_text((ROOT / 'nexus/wrangler.jsonc').read_text(encoding='utf-8'), encoding='utf-8')
    module._v16.PRODUCT_DIRS.update({'forge', 'nexus', 'schemas'})
    collected = module._v16.collect_source(source)
    assert 'nexus/wrangler.jsonc' in collected
    assert not any('private-fixture' in content.decode('utf-8') for content, _ in collected.values())
    modified = json.loads(config.read_text(encoding='utf-8'))
    modified['d1_databases'][0]['database_id'] = 'real-database-id'
    config.write_text(json.dumps(modified), encoding='utf-8')
    with pytest.raises(ValueError, match='modified Nexus configuration'):
        module._v16.collect_source(source)
