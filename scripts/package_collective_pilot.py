#!/usr/bin/env python3
"""Package the experimental CeSR collective pilot and a protected v0.17 source update."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
import tomllib

ROOT=Path(__file__).resolve().parents[1]
_spec=importlib.util.spec_from_file_location('cesr_packager_v16',ROOT/'scripts/package_v16_release.py')
_v16=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_v16)


def package_release(root,baseline,output):
    root,baseline,output=Path(root).resolve(),Path(baseline).resolve(),Path(output).resolve()
    if output.is_relative_to(root) or output.is_relative_to(baseline):raise ValueError('Output must be outside the source trees')
    old=tomllib.loads((baseline/'pyproject.toml').read_text())['project']
    new=tomllib.loads((root/'pyproject.toml').read_text())['project']
    if old.get('name')!='cesr-workbench' or new.get('name')!='cesr-workbench' or old.get('version')!='0.17.0' or new.get('version')!='0.17.1':
        raise ValueError('Expected original CeSR v0.17 and experimental v0.17.1 sources')
    if old['dependencies']!=new['dependencies']:raise ValueError('Dependencies changed; a source-only update is not safe')
    output.mkdir(parents=True,exist_ok=True)
    receipt_path=output/'CeSR_Collective_Pilot_Receipt.json'
    if receipt_path.exists():raise ValueError('Refusing to overwrite an existing receipt')
    updater=_v16.load_updater(root)
    _v16.PRODUCT_DIRS.update({'forge','nexus','schemas'})
    source=_v16.collect_source(root)
    # No runtime state, private checkpoint, model, or SQLite file belongs in either package.
    for name in source:
        if any(part.casefold().endswith(('.checkpoints','.sqlite','.sqlite3','.sqlite3-wal','.sqlite3-shm','.db','.pem','.key','.pkl','.pickle','.joblib')) for part in Path(name).parts):
            raise ValueError('Private experience data cannot enter a release archive')
    manifest={'format':'cesr-product-1','version':new['version'],'scope':'Application source and validation; historical results keep their original version.',
              'files':[{'path':name,'bytes':len(raw),'sha256':_v16.sha(raw)} for name,(raw,mode) in source.items()]}
    product=dict(source);product['PRODUCT_MANIFEST_V17.json']=(_v16.encoded(manifest),0o644)
    product['START_HERE_V17.txt']=((
        'Experimental CeSR Collective pilot v0.17.1\n\nExisting v0.17 users: use the separate Quick Update ZIP after closing CeSR.\n'
        'New installation: use install_windows.bat core, then START_CESR_WINDOWS.bat.\n'
        'Linux/macOS: bash setup_unix.sh core, then bash launch_unix.sh.\n\n'
        'Read README_COLLECTIVE_DEVELOPMENT.md and docs/IMPLEMENTATION_STATUS.md before use.\n'
        'This release does not establish the long-term published-performance target.\n').encode(),0o644)
    rows=[];patch={}
    for name,(raw,mode) in source.items():
        try:updater.safe_relative(name)
        except updater.UpdateError:continue
        previous=baseline/name
        before=previous.read_bytes() if previous.is_file() else None
        if raw==before and name not in {'pyproject.toml','scripts/check_runtime.py'}:continue
        rows.append({'path':name,'bytes':len(raw),'sha256':_v16.sha(raw),'previous_sha256':_v16.sha(before) if before is not None else None,'mode':mode})
        patch['payload/'+name]=(raw,mode)
    patch_manifest={'format':updater.FORMAT,'from_versions':['0.17.0'],'to_version':'0.17.1','packages_changed':False,
                    'dependencies_unchanged':True,'files':rows,'created_at':datetime.now(timezone.utc).isoformat()}
    patch['update_manifest.json']=(_v16.encoded(patch_manifest),0o644)
    patch['apply_update.py']=source['scripts/apply_update.py']
    for name in ('APPLY_CESR_UPDATE.bat','APPLY_CESR_UPDATE.sh'):patch[name]=source['scripts/update_assets/'+name]
    patch['READ_ME_FIRST.txt']=(('Experimental CeSR Collective pilot update for an existing v0.17 installation\n\n'
        '1. Close CeSR and extract this ZIP completely.\n'
        '2. Windows: double-click APPLY_CESR_UPDATE.bat and select your existing CeSR folder.\n'
        '   Linux/macOS: bash APPLY_CESR_UPDATE.sh /path/to/existing/CeSR\n\n'
        'The updater checks file hashes and your existing environment, preserves workspace, models, experience and checkpoints, and backs up changed source. It does not run pip.\n'
        'The application may migrate an older experience database on writable use; it makes a backup first. Exact resume is not supported.\n'
        'Read README_COLLECTIVE_DEVELOPMENT.md and docs/IMPLEMENTATION_STATUS.md in the application.\n').encode(),0o644)
    with tempfile.TemporaryDirectory(prefix='cesr-v17-patch-') as tmp:
        path=Path(tmp)
        for name,(raw,mode) in patch.items():
            p=path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
        if updater.load_package(path)!=patch_manifest:raise ValueError('Update manifest validation failed')
    full=_v16.archive(output/'CeSR_Collective_Pilot_Studio.zip','CeSR_Collective_Pilot/',product)
    quick=_v16.archive(output/'CeSR_Collective_Pilot_Quick_Update.zip','CeSR_Collective_Pilot_Update/',patch)
    receipt={'format':'cesr-v17-release-receipt-1','version':'0.17.1','created_at':datetime.now(timezone.utc).isoformat(),
             'product':full,'quick_update':quick,'changed_or_new_source_files':len(rows),'dependencies_unchanged':True,
             'user_data_in_update':False,'source_update_manifest_validated':True,'literature_parity_established':False}
    receipt_path.write_bytes(_v16.encoded(receipt));return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(argv);print(json.dumps(package_release(args.source,args.baseline,args.output_dir),indent=2))
if __name__=='__main__':main()
