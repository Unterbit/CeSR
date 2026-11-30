"""Ground-truth generators. `ground_truth_target` is never a model feature."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd


def generate_reference(out: str|Path, n=500,seed=42,noise=0.025):
    p=Path(out);p.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed);meta={}
    def write(name,frame,task,features,formula,notes,truth_col='ground_truth_target',group_col=None):
        frame.to_csv(p/f'{name}.csv',index=False)
        meta[name]={'path':f'{name}.csv','task':task,'target':'target',
            'features':features,'ground_truth_column':truth_col,
            'group_column':group_col,'formula':formula,'notes':notes,'n_rows':len(frame)}
    t=rng.uniform(-np.pi,np.pi,n)
    truth=np.sin(t)
    write('sine',pd.DataFrame({'t':t,'target':truth+rng.normal(0,noise,n),'ground_truth_target':truth}),
          'regression',['t'],'sin(t)','Noisy sine data; feature t only.')
    x=rng.uniform(-2,2,n);truth=.5*x*x-1.2*x+2
    write('quadratic',pd.DataFrame({'x':x,'target':truth+rng.normal(0,noise,n),'ground_truth_target':truth}),
          'regression',['x'],'0.5*x**2-1.2*x+2','Exact polynomial recovery test.')
    x=rng.uniform(-1,1,n);truth=0.8*x**3 -0.35*x+0.2
    write('cubic',pd.DataFrame({'x':x,'target':truth+rng.normal(0,noise,n),'ground_truth_target':truth}),
          'regression',['x'],'0.8*x**3-0.35*x+0.2','Nonlinear polynomial test.')
    t=rng.uniform(0,7,n);truth=np.exp(-.3*t)*np.sin(2*t)
    write('damped_oscillator',pd.DataFrame({'t':t,'target':truth+rng.normal(0,noise,n),'ground_truth_target':truth}),
          'regression',['t'],'exp(-0.3*t)*sin(2*t)','Damped waveform; symbolic expression discovery.')
    theta=rng.uniform(0,2*np.pi,n);r=rng.uniform(.55,2.5,n)
    x=r*np.cos(theta);y=r*np.sin(theta);truth=r*r
    write('circle_radius',pd.DataFrame({'x':x,'y':y,'target':truth+rng.normal(0,noise,n),'ground_truth_target':truth}),
          'regression',['x','y'],'x**2+y**2','Supervised target is *variable squared radius*, not y as a function of x.')
    t=rng.uniform(-3,3,n);truth=np.where(t<0,t*t,t)
    write('piecewise',pd.DataFrame({'t':t,'target':truth+rng.normal(0,noise,n),'ground_truth_target':truth}),
          'regression',['t'],'t*t if t<0 else t','Piecewise expression; PySR needs conditional operators to recover exactly.')
    # Fixed circle geometry is deliberately supplied as UNSUPERVISED geometry: one y for each x is impossible.
    theta=rng.uniform(0,2*np.pi,n)
    fixed=pd.DataFrame({'x':1.5*np.cos(theta)+rng.normal(0,noise,n),
                        'y':1.5*np.sin(theta)+rng.normal(0,noise,n)})
    fixed.to_csv(p/'implicit_fixed_circle.csv',index=False)
    meta['implicit_fixed_circle']={'path':'implicit_fixed_circle.csv','task':'implicit_geometry',
        'target':None,'features':['x','y'],'ground_truth_column':None,
        'formula':'x**2 + y**2 = 2.25',
        'notes':'Needs implicit geometric fitting, separate from supervised AutoML.', 'n_rows':n}
    # Time-series windows: per-row one signal, label synthetic periodic source.
    L=128;t=np.arange(L)/128.0
    signals=[];labels=[];group=[]
    for i in range(n):
        cls=i%3; frequency=[9,19,35][cls] + rng.normal(0,.7)
        envelope=.25+np.exp(-.5*((t-[.3,.5,.7][cls])/.15)**2)
        values=envelope*np.sin(2*np.pi*frequency*t+rng.uniform(0,2*np.pi)) + rng.normal(0,.15,L)
        signals.append(values);labels.append(cls);group.append(i//10)
    cols=[f's_{j:03d}' for j in range(L)]
    emg=pd.DataFrame(np.array(signals),columns=cols)
    emg['target']=labels
    # group ids could accidentally be class-skewed if i%3; each group has ~all classes.
    emg['subject_id']=group
    write('synthetic_emg',emg,'classification',cols,
          '3 synthetic waveform classes (~9 / 19 / 35 Hz)',
          'Synthetic only; NOT measurements from humans. Try FFT, stats, wavelets, DTW.',
          truth_col=None,group_col='subject_id')
    (p/'manifest.json').write_text(json.dumps({'seed':seed,'noise_sd':noise,'datasets':meta},indent=2),encoding='utf-8')
    return meta
