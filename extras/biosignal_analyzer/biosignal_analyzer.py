#!/usr/bin/env python3
"""Explore multichannel biosignals and compare simple one-step forecasts."""
import argparse
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import signal, stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wfdb


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', help='CSV file, or WFDB record basename / .hea / .dat path')
    p.add_argument('--type', choices=['ecg', 'eeg', 'emg', 'other'], required=True)
    p.add_argument('--fs', type=float, help='Sampling rate in Hz; required for CSV')
    p.add_argument('--units', help='Units for CSV, e.g. mV or uV; WFDB units are read from header')
    p.add_argument('--channels', help='Comma-separated CSV channel names or WFDB lead names; default all')
    p.add_argument('--time-column', help='CSV time column in seconds; checked for regular spacing')
    p.add_argument('--context', default='', help='Acquisition context, montage, device, activity, etc.')
    p.add_argument('--line-frequency', type=float, choices=[50,60], help='Check power near this frequency')
    p.add_argument('--highpass', type=float, help='Optional causal high-pass cutoff in Hz')
    p.add_argument('--lowpass', type=float, help='Optional causal low-pass cutoff in Hz')
    p.add_argument('--notch', type=float, help='Optional causal notch frequency in Hz')
    p.add_argument('--window', type=float, default=2.0, help='Feature window length in seconds (default 2)')
    p.add_argument('--output', default='signal_report', help='Output directory')
    return p.parse_args()


def load(a):
    path = Path(a.file)
    names = a.channels.split(',') if a.channels else None
    if path.suffix.lower() == '.csv':
        if not a.fs or a.fs <= 0: raise ValueError('CSV requires a positive --fs.')
        df = pd.read_csv(path)
        if a.time_column:
            t = pd.to_numeric(df[a.time_column], errors='raise').to_numpy(float)
            if not np.isfinite(t).all() or len(t) < 2 or not np.allclose(np.diff(t), 1/a.fs, rtol=.01, atol=1e-8):
                raise ValueError('Time column must be finite, increasing and evenly spaced at --fs.')
        cols = names or [c for c in df.columns if c != a.time_column]
        if not cols: raise ValueError('No signal columns selected.')
        x = df[cols].apply(pd.to_numeric, errors='raise').to_numpy(float)
        return x, float(a.fs), cols, [a.units or 'unknown'] * len(cols)
    base = path.with_suffix('') if path.suffix.lower() in ('.hea', '.dat') else path
    rec = wfdb.rdrecord(str(base), physical=True, channel_names=names)
    if a.fs is not None and not np.isclose(a.fs, rec.fs): raise ValueError('--fs conflicts with WFDB header.')
    return rec.p_signal, float(rec.fs), rec.sig_name, rec.units


def make_sos(a, fs):
    nyq = fs / 2
    for name in ('highpass', 'lowpass', 'notch'):
        v = getattr(a, name)
        if v is not None and not 0 < v < nyq: raise ValueError(f'{name} must be between 0 and Nyquist ({nyq:g} Hz).')
    if a.highpass and a.lowpass and a.highpass >= a.lowpass: raise ValueError('highpass must be less than lowpass')
    sections = []
    if a.highpass: sections.append(signal.butter(4, a.highpass, btype='highpass', fs=fs, output='sos'))
    if a.lowpass: sections.append(signal.butter(4, a.lowpass, btype='lowpass', fs=fs, output='sos'))
    if a.notch:
        b, c = signal.iirnotch(a.notch, 30, fs=fs)
        sections.append(signal.tf2sos(b, c))
    return np.vstack(sections) if sections else None


def process(x, sos):
    # No interpolation across gaps. Filter each finite run independently.
    y = np.full(len(x), np.nan)
    mask = np.isfinite(x)
    edges = np.diff(np.r_[False, mask, False].astype(int))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        part = x[start:end]
        if sos is None: y[start:end] = part
        else:
            zi = signal.sosfilt_zi(sos) * part[0]
            y[start:end], _ = signal.sosfilt(sos, part, zi=zi)
    return y


def features(x, fs, kind, line):
    n = len(x); valid = np.isfinite(x); z = x[valid]
    result = {'samples': n, 'missing_fraction': float(1-valid.mean())}
    if not len(z): return result
    result.update(mean=float(np.mean(z)), median=float(np.median(z)), std=float(np.std(z)),
                  rms=float(np.sqrt(np.mean(z*z))), minimum=float(np.min(z)), maximum=float(np.max(z)),
                  flat_adjacent_fraction=float(np.mean(np.diff(z)==0)) if len(z)>1 else None)
    # PSD uses contiguous full windows only; do not join separated segments.
    if valid.all() and len(z) >= 8:
        f, ps = signal.welch(z, fs=fs, nperseg=min(len(z), max(8, int(fs*2))))
        if np.max(ps)>0:
            result['dominant_frequency_hz'] = float(f[np.argmax(ps[1:])+1])
            q = ps / ps.sum(); q = q[q>0]
            result['spectral_entropy_normalized'] = float(-np.sum(q*np.log(q))/np.log(len(ps)))
        bands = {'delta':(.5,4),'theta':(4,8),'alpha':(8,13),'beta':(13,30),'gamma':(30,45)} if kind=='eeg' else {}
        if kind=='emg': bands = {'emg_20_45_hz':(20,45)}
        if line and line < fs/2: bands['line_noise'] = (line-1, min(line+1, fs/2))
        for name,(lo,hi) in bands.items():
            m=(f>=lo)&(f<hi)
            if m.sum()>1: result[name+'_power'] = float(np.trapezoid(ps[m], f[m]))
        if kind=='emg' and ps.sum()>0: result['median_frequency_hz'] = float(f[np.searchsorted(np.cumsum(ps), ps.sum()/2)])
    return result


def ecg_features(x, fs):
    if not np.isfinite(x).all() or len(x) < fs*3: return {'note':'ECG detection skipped: gaps or fewer than 3 seconds.'}
    try:
        from wfdb.processing import xqrs_detect
        peaks = xqrs_detect(sig=x, fs=fs, verbose=False)
        rr = np.diff(peaks)/fs
        out = {'detected_qrs_count': int(len(peaks)), 'method':'WFDB XQRS; detections not clinically validated'}
        if len(rr):
            out['median_rr_seconds'] = float(np.median(rr)); out['heart_rate_bpm_from_median_rr'] = float(60/np.median(rr))
        if len(rr)>=2:
            out['sdnn_ms'] = float(np.std(rr, ddof=1)*1000)
            out['rmssd_ms'] = float(np.sqrt(np.mean(np.diff(rr)**2))*1000)
            out['note'] = 'Short-record HRV is exploratory; missed/abnormal beats are not corrected.'
        return out
    except Exception as exc: return {'note':f'ECG detection failed: {exc}'}


def model_comparison(x, fs):
    # One-step predictions based only on previous samples; training and testing are chronological.
    n=len(x); lag=max(1, min(20, int(fs*.1))); split=int(n*.7)
    result={'task':'one-sample-ahead prediction of processed signal', 'horizon_seconds':1/fs,
            'train_fraction':0.7, 'split_sample':split, 'lag_samples':lag,
            'note':'AR coefficients fit on earlier samples only; test predictions use observed prior samples, including earlier test samples. No multi-step forecast or clinical validation.'}
    if n < max(100, lag*8): return dict(result, status='insufficient data')
    if not np.isfinite(x).all(): return dict(result, status='skipped: gaps present; segment first')
    if np.std(x)<1e-12: return dict(result, status='skipped: near-constant signal')
    def design(start,end):
        indices=np.arange(start,end)
        return np.column_stack([np.ones(len(indices))]+[x[indices-i] for i in range(1,lag+1)])
    tr=design(lag, split); te=design(split,n)
    target_train=x[lag:split]; target=x[split:]
    coef=np.linalg.lstsq(tr,target_train,rcond=None)[0]
    predictions={'persistence':x[split-1:n-1], 'training_mean':np.full(len(target), np.mean(target_train)), 'autoregression':te@coef}
    result['models']={k:{'rmse':float(np.sqrt(np.mean((v-target)**2))), 'mae':float(np.mean(np.abs(v-target)))} for k,v in predictions.items()}
    result['winner_by_test_rmse']=min(result['models'],key=lambda k:result['models'][k]['rmse'])
    result['status']='ok'
    return result


def main():
    a=get_args()
    if a.window <= 0: raise ValueError('--window must be positive')
    x,fs,names,units=load(a)
    if x.ndim != 2 or len(x)<2: raise ValueError('Recording must contain at least two samples.')
    sos=make_sos(a,fs); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    y=np.column_stack([process(x[:,j],sos) for j in range(x.shape[1])])
    report={'input':str(a.file), 'signal_type':a.type, 'sampling_rate_hz':fs, 'duration_seconds':len(x)/fs,
            'context':a.context, 'processing':{'causal_filter':True,'highpass_hz':a.highpass,'lowpass_hz':a.lowpass,'notch_hz':a.notch,
            'missing_values':'retained; finite runs filtered separately', 'filter_note':'4th-order Butterworth per high/low pass; notch Q=30; causal filters can introduce phase delay and start transients'},
            'channels':{}, 'limitations':['Exploratory research tool, not for diagnosis.', 'Quality checks are descriptive and do not reliably distinguish artifacts from physiology.', 'Model ranking applies only to this recording, one-step prediction, and this chronological split.']}
    rows=[]; window=max(2,round(a.window*fs))
    for j,name in enumerate(names):
        raw=x[:,j]; clean=y[:,j]
        entry={'units':units[j], 'raw_quality_and_features':features(raw,fs,a.type,a.line_frequency),
               'processed_features':features(clean,fs,a.type,a.line_frequency), 'model_comparison':model_comparison(clean,fs)}
        if a.type=='ecg': entry['ecg_features']=ecg_features(clean,fs)
        report['channels'][name]=entry
        for start in range(0,len(raw),window):
            end=min(start+window,len(raw))
            row={'channel':name,'start_seconds':start/fs,'end_seconds':end/fs}
            row.update(features(clean[start:end],fs,a.type,a.line_frequency)); rows.append(row)
    with (out/'report.json').open('w',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    pd.DataFrame(rows).to_csv(out/'window_features.csv',index=False)
    pd.DataFrame(y,columns=names).to_csv(out/'processed_signal.csv',index=False)
    fig, axes=plt.subplots(len(names),1,figsize=(12,max(3,2*len(names))),squeeze=False)
    t=np.arange(len(x))/fs
    for j,name in enumerate(names):
        ax=axes[j,0]; ax.plot(t,x[:,j],lw=.6,alpha=.55,label='raw'); ax.plot(t,y[:,j],lw=.6,label='processed')
        ax.set_ylabel(f'{name} ({units[j]})'); ax.legend(loc='upper right')
    axes[-1,0].set_xlabel('Time (seconds)'); fig.tight_layout(); fig.savefig(out/'signals.png',dpi=130); plt.close(fig)
    print(f'Report written to {out.resolve()}')
    for name,entry in report['channels'].items(): print(name, entry['model_comparison'].get('winner_by_test_rmse',entry['model_comparison']['status']))

if __name__=='__main__':
    try: main()
    except (ValueError, OSError, KeyError) as e: raise SystemExit(f'Error: {e}')
