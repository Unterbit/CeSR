"""Download the predeclared UCR official partitions, without loading test labels.

Usage: python scripts/fetch_benchmark_v12.py [--out benchmark_data/v12]
Requires requests. Existing matching files are reused; conflicting bytes fail.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile
import requests

DATASETS = ['ItalyPowerDemand','Earthquakes','Coffee','Trace','Ham','Herring','Beef','Wine']


def fetch(name, base):
    url=f'https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip'
    p=base/name;p.mkdir(parents=True,exist_ok=True)
    if (p/'source.json').exists():
        meta=json.loads((p/'source.json').read_text())
        if all((p/m['filename']).exists() and hashlib.sha256((p/m['filename']).read_bytes()).hexdigest()==m['sha256'] for m in meta['files'].values()):
            return {'dataset':name,'status':'verified_existing'}
        raise ValueError(f'Existing data for {name} differ from recorded hashes')
    r=requests.get(url,timeout=90);r.raise_for_status()
    z=zipfile.ZipFile(io.BytesIO(r.content));files={}
    for split in ['TRAIN','TEST']:
        target=f'{name}_{split}.ts';entry=[n for n in z.namelist() if n.endswith(target)]
        if len(entry)!=1:raise ValueError(f'Cannot resolve {target} uniquely in archive')
        data=z.read(entry[0]);destination=p/target
        if destination.exists() and destination.read_bytes()!=data:raise ValueError(f'Existing file differs: {destination}')
        destination.write_bytes(data)
        files[split]={'filename':target,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
    meta={'dataset':name,'source_url':url,'archive_sha256':hashlib.sha256(r.content).hexdigest(),'downloaded_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'files':files,'role':'development' if name in ['ItalyPowerDemand','Earthquakes'] else 'fresh_public_benchmark'}
    (p/'source.json').write_text(json.dumps(meta,indent=2)+'\n')
    return {'dataset':name,'status':'downloaded','files':files}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',default=str(Path(__file__).resolve().parents[1]/'benchmark_data'/'v12'));a=ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fetch,n,Path(a.out)) for n in DATASETS]
        for f in concurrent.futures.as_completed(futures):print(json.dumps(f.result()),flush=True)

if __name__=='__main__':main()
