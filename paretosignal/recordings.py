"""Convert explicitly labelled, independently grouped recordings to windows.

Each input is one channel; groups are required and preserved for all windows.
Do not use a recording ID as a group if several recordings belong to a patient.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal


def load_recording(path, *, channel, fs=None, time_column=None):
    path=Path(path)
    if path.suffix.lower()=='.csv':
        if fs is None or not np.isfinite(fs) or fs<=0: raise ValueError('CSV recording requires a positive sampling rate')
        df=pd.read_csv(path)
        if channel not in df: raise ValueError(f'Channel {channel!r} not found in {path.name}')
        x=pd.to_numeric(df[channel],errors='raise').to_numpy(dtype=float)
        if time_column:
            times=pd.to_numeric(df[time_column],errors='raise').to_numpy(dtype=float)
            if len(times)<2 or not np.isfinite(times).all() or not np.allclose(np.diff(times),1/fs,rtol=.01,atol=1e-8):
                raise ValueError(f'{path.name}: time column must be uniformly spaced at the given sampling rate')
        return x,float(fs),'unknown'
    try: import wfdb
    except ImportError as exc: raise ImportError('WFDB recordings require pip install wfdb') from exc
    base=path.with_suffix('') if path.suffix.lower() in ('.hea','.dat') else path
    rec=wfdb.rdrecord(str(base),physical=True,channel_names=[channel])
    if fs is not None and not np.isclose(fs,rec.fs): raise ValueError('Specified sampling rate disagrees with WFDB header')
    return np.asarray(rec.p_signal[:,0],dtype=float),float(rec.fs),str(rec.units[0])


def causal_filter_runs(x, fs, *, highpass=None, lowpass=None, notch=None):
    nyq=fs/2;sections=[]
    for name,value in (('highpass',highpass),('lowpass',lowpass),('notch',notch)):
        if value is not None and not 0<value<nyq: raise ValueError(f'{name} must be strictly between zero and Nyquist')
    if highpass is not None and lowpass is not None and highpass>=lowpass: raise ValueError('Highpass must be below lowpass')
    if highpass is not None: sections.append(signal.butter(4,highpass,btype='highpass',fs=fs,output='sos'))
    if lowpass is not None: sections.append(signal.butter(4,lowpass,btype='lowpass',fs=fs,output='sos'))
    if notch is not None:
        b,a=signal.iirnotch(notch,30,fs=fs);sections.append(signal.tf2sos(b,a))
    if not sections:return np.asarray(x,dtype=float).copy()
    sos=np.vstack(sections); y=np.full(len(x),np.nan); finite=np.isfinite(x)
    edges=np.diff(np.r_[False,finite,False].astype(int))
    for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        segment=x[start:end];zi=signal.sosfilt_zi(sos)*segment[0]
        y[start:end],_=signal.sosfilt(sos,segment,zi=zi)
    return y


def prepare_manifest(manifest, out, *, channel, fs=None, window_seconds=2., overlap=0.,
                     time_column=None, highpass=None,lowpass=None,notch=None,max_windows=50000):
    path=Path(manifest);table=pd.read_csv(path)
    required={'file','group','target'}
    if not required.issubset(table.columns): raise ValueError('Manifest requires file, group, target columns')
    if table.empty or table[list(required)].isna().any().any():raise ValueError('Manifest cannot have missing file, group or target')
    if not np.isfinite(window_seconds) or window_seconds<=0 or not 0<=overlap<1:raise ValueError('window must be positive, overlap in [0,1)')
    rows=[]; info=[]; common_length=None;common_fs=None
    for _,rec in table.iterrows():
        source=Path(str(rec['file']));source=source if source.is_absolute() else path.parent/source
        x,rate,units=load_recording(source,channel=channel,fs=fs,time_column=time_column)
        if common_fs is not None and not np.isclose(common_fs,rate): raise ValueError('All recordings must have the same sampling rate; resampling is not yet implemented')
        common_fs=rate;length=int(round(window_seconds*rate));step=max(1,int(round(length*(1-overlap))))
        if length<8 or len(x)<length:raise ValueError(f'{source.name}: recording is too short for requested window')
        if common_length is not None and common_length!=length:raise ValueError('Window lengths differ across recordings')
        common_length=length
        processed=causal_filter_runs(x,rate,highpass=highpass,lowpass=lowpass,notch=notch)
        used=0;skipped=0
        for start in range(0,len(x)-length+1,step):
            window=processed[start:start+length]
            if not np.isfinite(window).all():skipped+=1;continue
            row={'group':rec['group'],'target':rec['target']}
            row.update({f's_{i:04d}':v for i,v in enumerate(window)})
            rows.append(row);used+=1
            if len(rows)>max_windows:raise ValueError(f'Window limit {max_windows} exceeded')
        info.append({'file':str(source),'group':str(rec['group']),'channel':channel,'sampling_rate_hz':rate,'units':units,
                     'sample_count':len(x),'windows_written':used,'windows_skipped_gaps':skipped})
    if not rows:raise ValueError('No complete finite windows found')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'windows.csv',index=False)
    meta={'channel':channel,'window_seconds':window_seconds,'overlap_fraction':overlap,
          'n_windows':len(rows),'n_groups':int(table.group.nunique()),'n_samples_per_window':common_length,
          'sampling_rate_hz':common_fs,'filters':{'highpass_hz':highpass,'lowpass_hz':lowpass,'notch_hz':notch,'causal':True},
          'records':info,'warning':'Group must identify independent patients/subjects; filters can alter morphology and have transients; no clinical validation.'}
    (out/'recording_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return out/'windows.csv',meta
