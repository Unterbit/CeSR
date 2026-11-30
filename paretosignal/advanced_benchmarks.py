"""Paper-grounded synthetic scientific datasets with exact analytic targets.

All datasets are newly simulated. They are NOT downloads or exact reproductions
of any original paper's experimental observations. Formulae are documented in
advanced_manifest.json. Inference uses only the declared feature columns;
noiseless targets are diagnostic only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# Reference RHS definitions from the cited dynamical systems, with explicitly
# stated choices of parameters. See source links in SOURCES.
SOURCES = {
    'lorenz': 'https://pysindy.readthedocs.io/en/stable/examples/sindy-original-example/30f4dcd/original_paper.html',
    'fitzhugh_nagumo': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10959654/',
    'rossler': 'https://github.com/GilpinLab/dysts',
    'van_der_pol': 'https://github.com/GilpinLab/dysts',
    'selkov': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10959654/',
    'published_benchmark_catalog': 'https://cavalab.org/srbench/datasets/',
    'feynman': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC7159912/',
    'ecgsyn': 'https://physionet.org/content/ecgsyn/1.0.0/',
}

def _lorenz(t, v):
    x,y,z=v
    return np.array([10*(y-x), x*(28-z)-y, x*y-(8/3)*z])

def _rossler(t,v):
    x,y,z=v
    return np.array([-y-z, x+0.2*y, 0.2+z*(x-5.7)])

def _fhn(t,v):
    x,y=v
    return np.array([x-x**3/3-y+0.5, 0.08*(x+0.7-0.8*y)])

def _vdp(t,v):
    x,y=v
    return np.array([y, 2*(1-x*x)*y-x])

def _selkov(t,v):
    u,vv=v
    return np.array([0.1*u*(u*vv-1), 1-u*u*vv])

ODE_CASES = {
    'lorenz_dx': dict(f=_lorenz, state=['x','y','z'], target=0, init=[-8,8,27], burn=2, duration=9,
                      equation='dx/dt = 10*(y-x)', notes='Lorenz 1963 dynamical system; 3D chaotic attractor'),
    'lorenz_dz': dict(f=_lorenz, state=['x','y','z'], target=2, init=[-8,8,27], burn=2, duration=9,
                      equation='dz/dt = x*y - (8/3)*z', notes='Lorenz: nonlinear interaction term'),
    'rossler_dz': dict(f=_rossler, state=['x','y','z'], target=2, init=[-9.0,0.0,1.0], burn=3, duration=24,
                      equation='dz/dt = 0.2 + z*(x-5.7)', notes='Roessler attractor; third nonlinear ODE'),
    'fitzhugh_nagumo_dv': dict(f=_fhn, state=['v','w'], target=0, init=[-1.3,0.3], burn=3, duration=16,
                      equation='dv/dt = v - v**3/3 - w + 0.5', notes='Simplified neuron excitation dynamics'),
    'van_der_pol_dw': dict(f=_vdp, state=['x','w'], target=1, init=[1.0,0.0], burn=3, duration=17,
                      equation='dw/dt = 2*(1-x**2)*w - x', notes='Nonlinear self-sustained oscillator'),
    'selkov_du': dict(f=_selkov, state=['u','v'], target=0, init=[0.3,3.0], burn=0.5, duration=20,
                      equation='du/dt = 0.1*u*(u*v-1)', notes='Biological glycolysis oscillator / Selkov form'),
}

def generate_ode_case(name, n=600, seed=42, noise=.02, n_trajectories=6):
    if n < n_trajectories*12: raise ValueError('n must be >= n_trajectories*12')
    case=ODE_CASES[name]
    rng=np.random.default_rng(seed)
    features=case['state']
    base=np.array(case['init'],dtype=float)
    frames=[]
    # Multiple independently simulated trajectories => group-independent split available.
    for g in range(n_trajectories):
        m=n//n_trajectories+(g < n%n_trajectories)
        # perturb initial state ONLY; governing parameters are fixed and globally known.
        initial=base+rng.normal(0,.15,size=len(base))
        times=np.linspace(0,case['burn']+case['duration'],int(np.ceil(m*(case['burn']+case['duration'])/case['duration']))+10)
        sim=solve_ivp(case['f'],(times[0],times[-1]),initial,t_eval=times,
                      rtol=1e-9,atol=1e-10,method='DOP853')
        if not sim.success: raise RuntimeError(f'{name}: {sim.message}')
        keep=times>=case['burn']; states=sim.y[:,keep].T[:m]
        if len(states)<m: raise RuntimeError('Not enough time points')
        if not np.isfinite(states).all(): raise RuntimeError('Dynamical system diverged')
        exact=np.array([case['f'](0,v)[case['target']] for v in states])
        sigma=noise*max(np.std(exact),1e-6)
        data=pd.DataFrame(states,columns=features)
        data['target']=exact+rng.normal(0,sigma,size=len(exact))
        data['ground_truth_target']=exact
        data['trajectory_id']=f'traj_{g:02d}'
        frames.append(data)
    return pd.concat(frames,ignore_index=True)

def generate_modulated_signal(n=600,seed=42,noise=.02):
    """Original synthetic nonlinear modulated signal (not published benchmark data)."""
    rng=np.random.default_rng(seed)
    t=np.linspace(0,18,n)
    baseline=0.16*np.sin(2*np.pi*0.11*t)
    phase=2*np.pi*(0.65*t+0.018*t*t)
    envelope=np.exp(-0.045*t)
    exact=envelope*(0.85*np.sin(phase)+0.25*np.sin(3*phase+0.4))+baseline
    sigma=noise*np.std(exact)
    # Strict chronological split is recommended: interpolation is much easier
    # than extrapolating time-dependent chirp phase.
    return pd.DataFrame({'t':t,'target':exact+rng.normal(0,sigma,n),'ground_truth_target':exact})

def generate_oscillatory_windows(n=420,seed=42,noise=.10,window_length=96,n_subjects=7):
    """Original EMG-inspired synthetic window classification. Not real EMG/ECG."""
    if n < n_subjects*10: raise ValueError('n too small')
    rng=np.random.default_rng(seed)
    t=np.arange(window_length)/200.0
    rows=[]
    for i in range(n):
        subject=i % n_subjects
        label=(i//n_subjects) % 3
        # Individual frequency shifts, gains, unknown phase, and artifacts
        f=[12,27,43][label]*(1+rng.normal(0,0.035))
        phase=rng.uniform(0,2*np.pi)
        amplitude=rng.uniform(.7,1.3)
        wave=amplitude*(np.sin(2*np.pi*f*t+phase)+.3*np.sin(2*np.pi*2*f*t+phase/2))
        wave += .20*np.sin(2*np.pi*(1.4+.1*subject)*t+phase)
        wave += rng.normal(0,noise,len(t))
        row={f's_{j:03d}':float(v) for j,v in enumerate(wave)}
        row.update(target=label,subject_id=f'subject_{subject}')
        rows.append(row)
    # Shuffle rows so group split is not correlated with class or time.
    return pd.DataFrame(rows).sample(frac=1,random_state=seed).reset_index(drop=True)

def generate_advanced(out='advanced_benchmarks',n=600,seed=42,noise=.02):
    folder=Path(out);folder.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for i,(name,case) in enumerate(ODE_CASES.items()):
        df=generate_ode_case(name,n=n,seed=seed+71*i,noise=noise)
        file=f'{name}.csv';df.to_csv(folder/file,index=False)
        family=name.split('_')[0]
        source = SOURCES.get(family,SOURCES['rossler'])
        if name.startswith('fitzhugh'):source=SOURCES['fitzhugh_nagumo']
        if name.startswith('van_der'):source=SOURCES['van_der_pol']
        if name.startswith('selkov'):source=SOURCES['selkov']
        manifest.append(dict(name=name,file=file,task='regression',features=case['state'],target='target',
                     truth='ground_truth_target',groups='trajectory_id',views=['raw'],
                     recommended_split='group',kind='published-equation-inspired simulation',
                     equation=case['equation'],source=source,notes=case['notes'],
                     n_rows=len(df),seed=seed+71*i,noise_relative_to_target_sd=noise))
    chirp=generate_modulated_signal(n=n,seed=seed+500,noise=noise)
    chirp.to_csv(folder/'chirp_multiharmonic.csv',index=False)
    manifest.append(dict(name='chirp_multiharmonic',file='chirp_multiharmonic.csv',task='regression',
                    features=['t'],target='target',truth='ground_truth_target',groups=None,
                    views=['raw'],recommended_split='chronological',kind='original simulation',
                    equation='exp(-0.045*t)*(0.85*sin(2*pi*(0.65*t+0.018*t**2)) + 0.25*sin(3*2*pi*(0.65*t+0.018*t**2)+0.4)) + 0.16*sin(2*pi*0.11*t)',
                    source=None,notes='Nonstationary multi-harmonic signal. Test extrapolation.',n_rows=n,seed=seed+500))
    win=generate_oscillatory_windows(n=max(350,n),seed=seed+600)
    win.to_csv(folder/'emg_inspired_windows.csv',index=False)
    manifest.append(dict(name='emg_inspired_windows',file='emg_inspired_windows.csv',task='classification',
                    features=[c for c in win if c.startswith('s_')],target='target',truth=None,
                    groups='subject_id',views=['raw','stats','fft'],recommended_split='group',
                    kind='original simulation',equation=None,source=None,n_rows=len(win),seed=seed+600,
                    notes='Synthetic signal windows, 200 Hz, 96 samples/window. NOT physiological ground truth.'))
    (folder/'advanced_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest

def main(argv=None):
    p=argparse.ArgumentParser(description='Simulate advanced, equation-grounded scientific datasets')
    p.add_argument('--out',default='advanced_benchmarks')
    p.add_argument('--n',type=int,default=600)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--noise',type=float,default=.02,help='Relative measurement noise for regression target')
    args=p.parse_args(argv)
    items=generate_advanced(args.out,args.n,args.seed,args.noise)
    print('Generated',len(items),'datasets in',Path(args.out).resolve())
    for item in items: print(' ',item['name'],item['n_rows'],'rows',item['kind'])
if __name__=='__main__':main()
