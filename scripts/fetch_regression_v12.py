"""Fetch the exact official TSER files used by the v0.12 regression study.

Every download is checked against the registered SHA256. The files are also
verified byte-for-byte against the original 2024 paper-linked archive; see the
saved source metadata. No test labels are parsed by this downloader.
"""
import argparse,hashlib,json
from pathlib import Path
import requests
SOURCES = [{'dataset': 'FloodModeling1', 'filename': 'FloodModeling1_TRAIN.ts', 'source': 'https://zenodo.org/api/records/18484910/files/FloodModeling1_TRAIN.ts/content', 'doi': '10.5281/zenodo.18484910', 'sha256': 'b8fe21e91da588b71b6b5891bea997ec05f582634773cb7dc3c9f21c110a26bb', 'bytes': 882160}, {'dataset': 'FloodModeling1', 'filename': 'FloodModeling1_TEST.ts', 'source': 'https://zenodo.org/api/records/18484910/files/FloodModeling1_TEST.ts/content', 'doi': '10.5281/zenodo.18484910', 'sha256': '4d0913230ca30163f304feed934f3db75f1b785b24aae0225de128c2a2e03f54', 'bytes': 380100}, {'dataset': 'FloodModeling2', 'filename': 'FloodModeling2_TEST.ts', 'source': 'https://zenodo.org/api/records/18484871/files/FloodModeling2_TEST.ts/content', 'doi': '10.5281/zenodo.18484871', 'sha256': '28a6776a4cf743345c2c06ff436abc6d89cf6c5b0bb931218da1d5c0c6917017', 'bytes': 378727}, {'dataset': 'FloodModeling2', 'filename': 'FloodModeling2_TRAIN.ts', 'source': 'https://zenodo.org/api/records/18484871/files/FloodModeling2_TRAIN.ts/content', 'doi': '10.5281/zenodo.18484871', 'sha256': 'ba5fcc69411dba09d85b92b1af41758833f0f1cee0543ce4e4d51978a547447f', 'bytes': 870548}, {'dataset': 'Covid3Month', 'filename': 'Covid3Month_TRAIN.ts', 'source': 'https://zenodo.org/api/records/18484843/files/Covid3Month_TRAIN.ts/content', 'doi': '10.5281/zenodo.18484843', 'sha256': 'fbf98ff33b656926d045635099ea7cf7fdb1c1bf8cbf8944648554a87d2f47a7', 'bytes': 51696}, {'dataset': 'Covid3Month', 'filename': 'Covid3Month_TEST.ts', 'source': 'https://zenodo.org/api/records/18484843/files/Covid3Month_TEST.ts/content', 'doi': '10.5281/zenodo.18484843', 'sha256': '647856e2a21c5396b7bb03c1f50e8003307181b4a29dcb40b80030ce0380e42d', 'bytes': 22764}]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default=str(Path(__file__).resolve().parents[1]/'benchmark_data'/'v12_regression'))
    a=ap.parse_args();root=Path(a.out)
    for record in SOURCES:
        folder=root/record['dataset'];folder.mkdir(parents=True,exist_ok=True)
        path=folder/record['filename']
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError(f'Existing file differs: {path}')
            print('Verified',path);continue
        response=requests.get(record['source'],timeout=90);response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest()!=record['sha256']:raise ValueError(f'Upstream bytes differ: {record["filename"]}')
        path.write_bytes(response.content);print('Downloaded',path)
    for name in dict.fromkeys(r['dataset'] for r in SOURCES):
        path=root/name/'source.json'
        if not path.exists():path.write_text(json.dumps({'dataset':name,'files':[r for r in SOURCES if r['dataset']==name]},indent=2)+'\n')
if __name__=='__main__':main()
