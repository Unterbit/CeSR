"""A fitted damped-oscillator *template*, distinct from open-ended PySR search.

Only uses the candidate's training rows. Frequency starts are estimated from
training samples; no reference equation, validation values, or test values are
read here. x is a single independent coordinate (often time).
"""
from __future__ import annotations
import numpy as np
import sympy as sp
from scipy.optimize import least_squares
from scipy.signal import lombscargle, find_peaks


def fit_damped_oscillator(X, y, max_starts=8):
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float).reshape(-1)
    if X.ndim!=2 or X.shape[1]!=1 or len(X)!=len(y):
        raise ValueError('Oscillator template requires one numeric independent variable')
    x=X[:,0]; origin=float(np.min(x)); z=x-origin; span=float(np.ptp(x))
    if len(x)<20 or span<=1e-12: raise ValueError('Oscillator template needs at least 20 rows and a nonconstant input')
    yrange=float(np.ptp(y)); scale=max(float(np.std(y)),yrange/4,1e-8)
    # 0.02 to 10 cycles across the training range. This is an explicit prior,
    # not automatic estimation of the Nyquist frequency or signal semantics.
    grid=np.linspace(.04*np.pi/span,20*np.pi/span,600)
    centered=y-y.mean()
    power=lombscargle(z,centered,grid,normalize=True) if np.linalg.norm(centered)>1e-12 else np.zeros(len(grid))
    peaks,_=find_peaks(power)
    ranked=sorted(peaks,key=lambda i:power[i],reverse=True)[:max_starts]
    frequencies=[float(grid[i]) for i in ranked] or [float(2*np.pi/span)]
    bound_amplitude=max(scale*20,1e-6); bound_offset=max(float(np.max(np.abs(y)))+scale*20,1e-6)
    lower=[-bound_amplitude,-8/span,grid[0],-4*np.pi,-bound_offset]
    upper=[bound_amplitude,8/span,grid[-1],4*np.pi,bound_offset]
    def predict(params):
        a,decay,omega,phase,offset=params
        return a*np.exp(np.clip(-decay*z,-40,40))*np.sin(omega*z+phase)+offset
    fits=[]
    for omega in frequencies:
        for phase in (0.,np.pi/2):
            start=[min(scale,bound_amplitude*.9),0.,omega,phase,float(np.mean(y))]
            try:
                result=least_squares(lambda p:predict(p)-y,start,bounds=(lower,upper),max_nfev=1000)
                if result.success and np.isfinite(result.cost):fits.append(result)
            except (ValueError,FloatingPointError):pass
    if not fits:raise RuntimeError('All oscillator fits failed')
    best=min(fits,key=lambda r:r.cost)
    a,decay,omega,phase,offset=map(float,best.x)
    x0=sp.Symbol('x0'); zsym=x0-sp.Float(origin,17)
    expression=sp.Float(a,17)*sp.exp(-sp.Float(decay,17)*zsym)*sp.sin(sp.Float(omega,17)*zsym+sp.Float(phase,17))+sp.Float(offset,17)
    return expression,{'amplitude':a,'decay_rate':decay,'angular_frequency':omega,'phase':phase,'offset':offset,
                       'origin':origin,'training_span':span,'starts_attempted':2*len(frequencies),
                       'initial_frequency_range': [float(grid[0]),float(grid[-1])],
                       'template':'A*exp(-decay*(x-origin))*sin(omega*(x-origin)+phase)+offset'}
