"""Small, attributed real ECG N-versus-V morphology benchmark.
Uses annotated centers (not an end-to-end beat detector). Downloads public records.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
import requests
import wfdb
from scipy.signal import resample_poly

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='published_benchmarks');p.add_argument('--cache',default='.data_cache/mitdb');args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);cache=Path(args.cache);cache.mkdir(parents=True,exist_ok=True)
    records=['100','105','106','119','200','203','208','210'];rows=[];sources=[]
    for record in records:
        for extension in ['hea','dat','atr']:
            dest=cache/f'{record}.{extension}';url=f'https://physionet.org/files/mitdb/1.0.0/{dest.name}'
            if not dest.exists():
                r=requests.get(url,timeout=30);r.raise_for_status();dest.write_bytes(r.content)
            sources.append(dict(url=url,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
        signal=wfdb.rdrecord(str(cache/record),sampto=108000,channels=[0]).p_signal[:,0]
        annotations=wfdb.rdann(str(cache/record),'atr',sampto=108000)
        counts={'N':0,'V':0}
        for center,label in zip(annotations.sample,annotations.symbol):
            if label not in counts or counts[label]>=60 or center<72 or center+144>len(signal):continue
            # 600 ms at 360 Hz, resampled to 96 samples, with no corpus-fitted scaler.
            segment=resample_poly(signal[center-72:center+144],4,9)
            if len(segment)!=96 or not np.isfinite(segment).all():continue
            row={f's_{i:03d}':float(v) for i,v in enumerate(segment)}
            row.update(target=label,subject_id=record,annotation_sample=int(center));rows.append(row);counts[label]+=1
        print(record,counts,flush=True)
    data=pd.DataFrame(rows);name='mitdb_nv_small';data.to_csv(out/(name+'.csv'),index=False)
    entry=dict(name=name,file=name+'.csv',task='classification',features=[f's_{i:03d}' for i in range(96)],target='target',truth=None,
        groups='subject_id',views=['raw','stats','fft','wavelet'],recommended_split='group',kind='real ECG annotated-beat subset',
        n_rows=len(data),source='https://physionet.org/content/mitdb/1.0.0/',license='https://physionet.org/content/mitdb/view-license/1.0.0/',
        notes='First 5 minutes of 8 distinct-subject records; first at most 60 N and 60 V beats per record. Annotated centers. Not prevalence-representative or a beat detector. 201/202 excluded. 160 Hz resampled waveform.',records=records)
    path=out/'advanced_manifest.json';manifest=json.loads(path.read_text()) if path.exists() else []
    manifest=[i for i in manifest if i['name']!=name]+[entry];path.write_text(json.dumps(manifest,indent=2))
    (out/'MITDB_PROVENANCE.json').write_text(json.dumps(sources,indent=2))
    (out/'MITDB_ATTRIBUTION.md').write_text('''# MIT-BIH derived ECG subset
Contains information from the MIT-BIH Arrhythmia Database (Moody and Mark), made available under the Open Data Commons Attribution License v1.0.
Source: https://physionet.org/content/mitdb/1.0.0/
License and notices: https://physionet.org/content/mitdb/view-license/1.0.0/
Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology 20(3):45–50, 2001.
Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215–e220, 2000.
Modifications: channel 0; first five minutes; annotated N/V-centered 216-sample windows; polyphase resampling to 96 values; first 60 examples per class per recording, where available. Group identity is recording identity for these eight distinct-subject records. Reference annotation labels are observed clinical labels, not noiseless governing equations.
This derived database remains under ODC-By v1.0. No additional restrictions are imposed on the source database.
''')
if __name__=='__main__':main()
