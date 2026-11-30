"""Deterministic feature extraction; transforms applied separately to each split."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureView(BaseEstimator, TransformerMixin):
    def __init__(self, view='raw', max_fft_bins=32, impute_missing=False):
        self.view=view
        self.max_fft_bins=max_fft_bins
        self.impute_missing=impute_missing

    def fit(self,X,y=None):
        X=self._as_matrix(X,allow_missing=self.impute_missing)
        if self.impute_missing and self.view!='raw':raise ValueError('Median imputation is available only for tabular raw features')
        if self.impute_missing:
            if np.isnan(X).all(axis=0).any():raise ValueError('A training feature column is entirely missing')
            self.medians_=np.nanmedian(X,axis=0)
        if self.view not in ('raw','stats','fft','raw_fft','wavelet','welch','autocorr','timefreq','catch22'):
            raise ValueError(f'Unknown view: {self.view}')
        self.input_dim_=X.shape[1]
        return self

    @staticmethod
    def _as_matrix(X,allow_missing=False):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or np.isinf(X).any() or (not allow_missing and np.isnan(X).any()):
            raise ValueError('Expected 2D numeric features without infinities; missing values require explicit median imputation')
        return X

    def transform(self,X):
        X=self._as_matrix(X,allow_missing=self.impute_missing)
        if X.shape[1]!=self.input_dim_:
            raise ValueError('Input feature count differs from fit')
        if self.impute_missing:
            X=np.where(np.isnan(X),self.medians_[None,:],X)
        if self.view=='raw': return X
        if X.shape[1]<2: raise ValueError('Signal views require at least two ordered samples')
        fft=np.abs(np.fft.rfft(X,axis=1))
        if self.view=='fft':
            return np.log1p(fft[:,1:1+self.max_fft_bins])
        if self.view=='raw_fft':
            return np.hstack((X,np.log1p(fft[:,1:1+self.max_fft_bins])))
        if self.view=='catch22':
            try: import pycatch22
            except ImportError as exc: raise ImportError('catch22 requires pip install pycatch22') from exc
            if X.shape[1]<32: raise ValueError('catch22 requires at least 32 ordered samples per window')
            output=np.asarray([pycatch22.catch22_all(row.tolist())['values'] for row in X],dtype=float)
            if not np.isfinite(output).all():raise ValueError('catch22 produced nonfinite features; check constant/short windows')
            return output
        if self.view=='autocorr':
            # Per-window normalized autocorrelation; each lag is a fixed sample
            # distance, not a claimed physiological timescale without fs.
            z=X-X.mean(axis=1,keepdims=True)
            energy=np.sum(z*z,axis=1)
            lags=min(12,X.shape[1]-1)
            return np.column_stack([np.sum(z[:,:-lag]*z[:,lag:],axis=1)/np.maximum(energy,1e-30) for lag in range(1,lags+1)])
        if self.view=='timefreq':
            from scipy.signal import stft
            nperseg=min(64,X.shape[1]); noverlap=nperseg//2
            f,t,z=stft(X,fs=1.,nperseg=nperseg,noverlap=noverlap,boundary=None,padded=False,axis=-1)
            power=np.abs(z)**2
            total=power.sum(axis=1); safe=np.maximum(total,1e-30)
            centroids=(power*f[None,:,None]).sum(axis=1)/safe
            distributions=power/safe[:,None,:]
            entropy=-(distributions*np.log(np.maximum(distributions,1e-30))).sum(axis=1)/np.log(len(f))
            return np.column_stack((np.mean(total,axis=1),np.std(total,axis=1),np.max(total,axis=1),
                np.mean(centroids,axis=1),np.std(centroids,axis=1),np.mean(entropy,axis=1),np.std(entropy,axis=1)))
        if self.view=='welch':
            from scipy.signal import welch
            f,power=welch(X,fs=1.0,axis=1,nperseg=min(X.shape[1],128))
            total=power.sum(axis=1);safe=np.maximum(total,1e-30)
            q=power/safe[:,None]
            entropy=-np.sum(np.where(q>0,q*np.log(np.maximum(q,1e-30)),0),axis=1)/np.log(len(f))
            centroid=np.sum(q*f[None,:],axis=1)
            spread=np.sqrt(np.sum(q*(f[None,:]-centroid[:,None])**2,axis=1))
            cdf=np.cumsum(q,axis=1)
            q50=f[np.argmax(cdf>=.5,axis=1)]
            q90=f[np.argmax(cdf>=.9,axis=1)]
            peak=f[np.argmax(power,axis=1)]
            return np.column_stack((total,peak,centroid,spread,q50,q90,entropy))
        if self.view=='wavelet':
            try: import pywt
            except ImportError as exc:
                raise ImportError('Wavelet views require pip install PyWavelets') from exc
            coeffs=pywt.wavedec(X,'db4',axis=1,level=min(3,pywt.dwt_max_level(X.shape[1],8)))
            return np.hstack([np.mean(np.abs(c),axis=1)[:,None] for c in coeffs] +
                [np.sqrt(np.mean(c**2,axis=1))[:,None] for c in coeffs])
        if self.view=='stats':
            diff=np.diff(X,axis=1)
            mean=X.mean(axis=1)
            return np.column_stack([
                mean, X.std(axis=1), np.sqrt(np.mean(X**2,axis=1)),
                X.max(axis=1)-X.min(axis=1),np.mean(np.abs(X),axis=1),
                np.mean(diff**2,axis=1), np.mean(np.abs(diff),axis=1),
                np.mean((X[:,:-1]*X[:,1:])<0,axis=1),
                fft[:,1:].argmax(axis=1),
                np.max(fft[:,1:]**2,axis=1)/(np.sum(fft[:,1:]**2,axis=1)+1e-9)
            ])
        raise AssertionError('Unreachable')
