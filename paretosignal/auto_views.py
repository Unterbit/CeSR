"""Conservative automatic representation recommendations.

Never infer time-series semantics from an arbitrary 2-column tabular dataset.
For >=16 columns we can *propose* windowed features based on rowwise signal
characteristics, but the caller can specify input_kind='tabular' to forbid
signal transforms (or 'signal_window' to allow them explicitly).
"""
from __future__ import annotations
import importlib.util
import numpy as np


def recommend_views(X, *, input_kind='auto', max_views=3):
    X=np.asarray(X,dtype=float)
    if input_kind not in ('auto','tabular','signal_window'):
        raise ValueError('input_kind must be auto, tabular, or signal_window')
    d=X.shape[1]
    details={'input_kind':input_kind,'n_features':d,'reason':'','spectral_peak_ratio':None,'mean_lag1_correlation':None}
    if input_kind=='tabular' or d<2 or (input_kind=='auto' and d<16):
        details['reason']='Tabular or narrow feature matrix; FFT/wavelets need ordered time samples.'
        return ('raw',),details
    # Never automatically create spectral features unless there is some evidence
    # of sequential continuity/periodicity across feature columns, OR the user
    # has explicitly provided windowed signal data.
    Z=X[:min(len(X),200)]
    centered=Z-Z.mean(axis=1,keepdims=True)
    scale=np.maximum(np.mean(centered**2,axis=1),1e-9)
    lag1=float(np.median(np.mean(centered[:,:-1]*centered[:,1:],axis=1)/scale))
    spectrum=np.abs(np.fft.rfft(centered,axis=1))**2
    energy=np.sum(spectrum[:,1:],axis=1)+1e-12
    concentration=float(np.median(np.max(spectrum[:,1:],axis=1)/energy))
    details.update(spectral_peak_ratio=concentration,mean_lag1_correlation=lag1)
    if input_kind=='auto' and abs(lag1)<.35 and concentration<.18:
        details['reason']='No convincing ordered-signal signature; retaining raw tabular representation.'
        return ('raw',),details
    views=['raw','stats','fft','welch','autocorr','timefreq']
    if importlib.util.find_spec('pywt') is not None: views.append('wavelet')
    elif max_views>=7: views.append('raw_fft')
    details['reason']='Treating columns as ordered signal samples; testing signal representations against internal validation.'
    return tuple(views[:max(1,int(max_views))]),details
