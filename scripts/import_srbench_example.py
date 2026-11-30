"""Retrieve a known-equation SRBench/PMLB example even with an older PMLB wheel.
The published formula is checked explicitly, not executed from remote metadata.
"""
from pathlib import Path
import argparse,hashlib,io,json
import numpy as np
import pandas as pd
import requests

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='published_benchmarks');p.add_argument('--n',type=int,default=300);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    name='feynman_II_3_24';base='https://raw.githubusercontent.com/EpistasisLab/pmlb/master/datasets/'+name+'/'
    metadata=requests.get(base+'metadata.yaml',timeout=30);metadata.raise_for_status()
    raw=requests.get(base+name+'.tsv.gz',timeout=30);raw.raise_for_status()
    if raw.content.startswith(b'version https://git-lfs.github.com/spec/v1'):
        pointer=raw.text
        media='https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/'+name+'/'+name+'.tsv.gz'
        raw=requests.get(media,timeout=60);raw.raise_for_status()
        expected=next(line.split('sha256:')[1] for line in pointer.splitlines() if line.startswith('oid sha256:'))
        if hashlib.sha256(raw.content).hexdigest()!=expected:raise ValueError('Git LFS checksum mismatch')
    frame=pd.read_csv(io.BytesIO(raw.content),sep='\t',compression='gzip')
    frame=frame.sample(min(a.n,len(frame)),random_state=a.seed).reset_index(drop=True)
    exact=frame.Pwr.to_numpy()/(4*np.pi*frame.r.to_numpy()**2)
    np.testing.assert_allclose(frame.target,exact,rtol=1e-5,atol=1e-8)
    discrepancy=float(np.max(np.abs(frame.target-exact)))
    frame['ground_truth_target']=exact
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);outname='srbench_'+name
    frame.to_csv(out/(outname+'.csv'),index=False)
    (out/(outname+'_metadata.yaml')).write_text(metadata.text)
    entry=dict(name=outname,file=outname+'.csv',task='regression',features=['Pwr','r'],target='target',truth='ground_truth_target',groups=None,
        views=['raw'],recommended_split='random',equation='Pwr/(4*pi*r**2)',kind='published SRBench/PMLB known-equation data',
        source=base+name+'.tsv.gz',metadata_source=base+'metadata.yaml',source_sha256=hashlib.sha256(raw.content).hexdigest(),
        metadata_sha256=hashlib.sha256(metadata.content).hexdigest(),analytic_target_max_abs_difference=discrepancy,n_rows=len(frame),seed=a.seed,
        notes='Sampled from official PMLB rows; metadata equation independently checked. No injected noise.')
    path=out/'advanced_manifest.json';entries=json.loads(path.read_text()) if path.exists() else []
    entries=[e for e in entries if e['name']!=outname]+[entry];path.write_text(json.dumps(entries,indent=2))
    print(outname,len(frame),'rows; equation max discrepancy',discrepancy)
if __name__=='__main__':main()
