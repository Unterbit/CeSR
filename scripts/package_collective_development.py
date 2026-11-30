#!/usr/bin/env python3
"""Build a source-only collective development checkpoint; never a production updater."""
from __future__ import annotations
import argparse,importlib.util,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('cesr_existing_packager',ROOT/'scripts/package_v16_release.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)


def package(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    if output.is_relative_to(root):raise ValueError('Choose an output directory outside the source tree')
    output.mkdir(parents=True,exist_ok=True)
    base.PRODUCT_DIRS.update({'forge','nexus','schemas'})
    source=base.collect_source(root)
    source['.gitignore']=((root/'.gitignore').read_bytes(),0o644)
    forbidden=('.sqlite','.sqlite3','.sqlite-wal','.sqlite-shm','.sqlite3-wal','.sqlite3-shm','.db','.pem','.key','.joblib','.pickle','.pkl')
    for name in source:
        if any(p.casefold().endswith(forbidden) or p.casefold() in {'credentials','workspace','forge-work','node_modules'} for p in Path(name).parts):
            raise ValueError('Runtime state or private data in source: '+name)
    manifest={'format':'cesr-collective-development-1','app_version':'0.17.0','production_ready':False,
              'files':[{'path':name,'bytes':len(raw),'sha256':base.sha(raw)} for name,(raw,_) in source.items()]}
    source['COLLECTIVE_DEVELOPMENT_MANIFEST.json']=(base.encoded(manifest),0o644)
    source['START_HERE_COLLECTIVE.txt']=(('DEVELOPMENT CHECKPOINT — NOT A PRODUCTION UPDATE\n\n'
        'Read README_COLLECTIVE_DEVELOPMENT.md and docs/IMPLEMENTATION_STATUS.md.\n'
        'This is the full CeSR source with local experimental collective components.\n'
        'No production endpoint, account credentials, signing key or private dataset is included.\n'
        'The existing CeSR v0.17 offline launchers remain present.\n').encode(),0o644)
    receipt=base.archive(output/'CeSR_Collective_Development_Checkpoint.zip','CeSR_Collective_Development/',source)
    (output/'CeSR_Collective_Development_Receipt.json').write_bytes(base.encoded({'format':'cesr-collective-development-receipt-1','production_ready':False,'archive':receipt}))
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();print(json.dumps(package(ROOT,args.output_dir),indent=2))
if __name__=='__main__':main()
