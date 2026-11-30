"""Source-update packaging must keep history, checkpoints and models intact."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location('test_v17_'+name,ROOT/'scripts'/f'{name}.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
update=load('apply_update');packager=load('package_v17_release')

@pytest.mark.parametrize('path',['experience/db.sqlite3','docs/private.sqlite3','paretosignal/private.checkpoints/model.py','workspace/experience/db.py'])
def test_update_paths_cannot_touch_experience(path):
    with pytest.raises(update.UpdateError):update.safe_relative(path)


def test_running_check_does_not_match_its_own_inspection(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    update._assert_stopped(Path(sys.executable), tmp_path)


def test_v17_packaging_update_and_rollback_keep_user_files(tmp_path,monkeypatch):
    baseline=tmp_path/'old';baseline.mkdir();(baseline/'paretosignal').mkdir();(baseline/'paretosignal/__init__.py').write_text('# old\n')
    (baseline/'app.py').write_text('# old app\n');(baseline/'pyproject.toml').write_text('[project]\nname="cesr-workbench"\nversion="0.16.0"\ndependencies=["pip>=20"]\n')
    private={'workspace/experience/experience.sqlite3':b'private db','workspace/experience/experience.sqlite3.checkpoints/key':b'private checkpoint','workspace/runs/model.joblib':b'old model'}
    for name,data in private.items():p=baseline/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    source=tmp_path/'source';shutil.copytree(baseline,source)
    (source/'pyproject.toml').write_text('[project]\nname="cesr-workbench"\nversion="0.17.0"\ndependencies=["pip>=20"]\n')
    (source/'app.py').write_text('# new app\n');(source/'static').mkdir();(source/'static/index.html').write_text('studio')
    for name in ['apply_update.py','check_runtime.py','update_assets/APPLY_CESR_UPDATE.bat','update_assets/APPLY_CESR_UPDATE.sh']:
        p=source/'scripts'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'scripts'/name,p)
    receipt=packager.package_release(source,baseline,tmp_path/'artifacts')
    assert receipt['dependencies_unchanged'] and receipt['quick_update']['every_member_sha256_verified']
    import zipfile
    with zipfile.ZipFile(receipt['quick_update']['path']) as z:
        assert not any('/workspace/' in n or n.endswith('.sqlite3') or '.checkpoints/' in n for n in z.namelist())
        z.extractall(tmp_path/'extracted')
    monkeypatch.setattr(update,'_runtime_check',lambda *a,**k:{'ok':True})
    monkeypatch.setattr(update,'_assert_stopped',lambda *a,**k:None)
    result=update.apply_update(tmp_path/'extracted/CeSR_v0_17_Update',baseline)
    assert result['status']=='complete' and update.project_version(baseline)=='0.17.0'
    for name,data in private.items():assert (baseline/name).read_bytes()==data
    update.rollback(Path(result['backup']))
    assert update.project_version(baseline)=='0.16.0'
    for name,data in private.items():assert (baseline/name).read_bytes()==data


def test_collective_update_protects_runtime_and_operator_configuration():
    from scripts.apply_update import safe_relative, UpdateError
    import pytest
    for path in ['nexus/wrangler.jsonc','nexus/.wrangler/state/db.sqlite','nexus/.dev.vars','intelligence/trusted_keys.json','forge/credentials/token.txt','nexus/private.key','nexus/data.db']:
        with pytest.raises(UpdateError):safe_relative(path)
    assert safe_relative('nexus/src/index.ts')=='nexus/src/index.ts'
    assert safe_relative('forge/cli.py')=='forge/cli.py'
    assert safe_relative('schemas/fixtures/contribution_v1.json')=='schemas/fixtures/contribution_v1.json'
