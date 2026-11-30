"""POST-SELECTION signal stress tests (not training or model selection inputs).

Assumes a supervised label remains meaningful after moderate input noise/filtering.
These tests support statements about operating ranges, NOT clinical reliability.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .workbench import metrics_for


def add_noise(X, noise_fraction, rng):
    """Per-window Gaussian noise as a fraction of each window RMS."""
    sigma=np.maximum(np.sqrt(np.mean(np.square(X),axis=1,keepdims=True)),1e-9)
    return X+rng.normal(size=X.shape)*sigma*float(noise_fraction)


def fft_lowpass(X,cutoff_fraction):
    """FFT ideal low-pass relative to Nyquist, for equal-spaced window samples."""
    X=np.asarray(X,dtype=float)
    if not 0<cutoff_fraction<=1:raise ValueError('cutoff_fraction must be in (0,1]')
    spectral=np.fft.rfft(X,axis=1)
    bins=spectral.shape[1]
    cutoff=int(np.ceil((bins-1)*cutoff_fraction))
    spectral[:,cutoff+1:]=0
    return np.fft.irfft(spectral,n=X.shape[1],axis=1)


def dominant_frequency_band(X,sampling_hz):
    """Energy quantiles of aggregate rFFT across input windows (excludes DC)."""
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or X.shape[1]<16:raise ValueError('Need at least 16 equally-spaced samples per window')
    centered=X-X.mean(axis=1,keepdims=True)
    pow=np.abs(np.fft.rfft(centered,axis=1))**2
    pow[:,0]=0
    spectrum=np.mean(pow,axis=0)
    f=np.fft.rfftfreq(X.shape[1],1/float(sampling_hz))
    if spectrum.sum()<=0:
        return {'nyquist_hz':sampling_hz/2,'p05_hz':None,'p95_hz':None,'dominant_hz':None}
    cum=np.cumsum(spectrum)/np.sum(spectrum)
    return {'nyquist_hz':sampling_hz/2,
            'p05_hz':float(f[np.searchsorted(cum,.05)]),
            'p95_hz':float(f[np.searchsorted(cum,.95)]),
            'dominant_hz':float(f[np.argmax(spectrum)]),
            'warning':'Descriptive spectral power distribution, NOT a clinical or performance bandwidth.'}


def stress_selected(engine,sampling_hz=128.0,noise_levels=(0,.02,.05,.10,.20),
                    cutoffs=(.125,.25,.50,.75,1.0),seed=123):
    X=np.asarray(engine.X_test_,dtype=float)
    y=engine.y_test_
    if X.shape[1]<16:raise ValueError('Signal stress evaluation needs >=16 ordered time samples per row')
    rng=np.random.default_rng(seed)
    results=[]
    for pct in noise_levels:
        try:
            p=engine.selected_.estimator.predict(add_noise(X,pct,rng))
            score=metrics_for(engine.s.task,y,p)
            results.append({'test':'noise','input_noise_fraction':pct,'lowpass_fraction_nyquist':None,
                    'error':float(engine._scores(y,p)[0]),'metrics':str(score)})
        except Exception as exc:
            results.append({'test':'noise','input_noise_fraction':pct,'problem':str(exc),'error':np.nan})
    for ratio in cutoffs:
        try:
            p=engine.selected_.estimator.predict(fft_lowpass(X,ratio))
            score=metrics_for(engine.s.task,y,p)
            results.append({'test':'lowpass','input_noise_fraction':None,'lowpass_fraction_nyquist':ratio,
                'cutoff_hz':sampling_hz*.5*ratio,
                'error':float(engine._scores(y,p)[0]),'metrics':str(score)})
        except Exception as exc:
            results.append({'test':'lowpass','lowpass_fraction_nyquist':ratio,'problem':str(exc),'error':np.nan})
    return pd.DataFrame(results),dominant_frequency_band(X,sampling_hz)
