"""CeSR command router; existing paretosignal module paths remain supported."""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    tokens=sys.argv[1:] if argv is None else list(argv)
    if not tokens or tokens[0] in ('-h','--help'):
        print('CeSR — Your data. Your model.\n'
              'Model Studio commands: train, predict, score, inspect, catalog\n'
              'Preserved research commands: goal, run, evaluate, blind, blind-legacy, recordings, profile, inspect-signal\n'
              'Use: python cesr.py COMMAND --help\n'
              'Start Model Studio: python app.py\n'
              'Previous research interface: python -m streamlit run research_app.py')
        return 0
    if tokens[0] in ('train', 'predict', 'score', 'inspect', 'catalog'):
        from paretosignal.automl.cli import main as go
        return go(tokens)
    p=argparse.ArgumentParser(description='CeSR: Computationally Efficient Signal Regression',add_help=False)
    p.add_argument('command',choices=['goal','run','evaluate','recordings','profile','inspect-signal','blind','blind-legacy'],help='Use <command> --help for options')
    args,rest=p.parse_known_args(tokens)
    if args.command=='blind-legacy':
        from paretosignal.blind_cli_v11 import main as go
        return go(rest)
    if args.command=='blind':
        from paretosignal.blind_cli import main as go
        return go(rest)
    if args.command=='goal':
        from paretosignal.goal_cli import main as go
        return go(rest)
    if args.command=='run':
        from paretosignal.workbench_cli import main as go
        return go(['run']+rest)
    if args.command=='evaluate':
        from paretosignal.evaluation_cli import main as go
        return go(rest)
    if args.command=='recordings':
        from paretosignal.recording_cli import main as go
        return go(rest)
    if args.command=='profile':
        import pandas as pd
        from paretosignal.profile import profile_dataset
        q=argparse.ArgumentParser(description='Inspect dataset roles and potential leakage')
        q.add_argument('--data',required=True);q.add_argument('--target');q.add_argument('--groups');q.add_argument('--out')
        a=q.parse_args(rest);result=profile_dataset(pd.read_csv(a.data),target=a.target,groups=a.groups)
        text=json.dumps(result,indent=2)
        if a.out:Path(a.out).write_text(text,encoding='utf-8')
        print(text);return 0
    import numpy as np
    from scipy.signal import welch
    from paretosignal.recordings import load_recording
    q=argparse.ArgumentParser(description='Describe one signal without inventing labels')
    q.add_argument('--data',required=True);q.add_argument('--channel',required=True);q.add_argument('--fs',type=float);q.add_argument('--time-column');q.add_argument('--out')
    a=q.parse_args(rest);x,fs,units=load_recording(a.data,channel=a.channel,fs=a.fs,time_column=a.time_column)
    finite=np.isfinite(x);valid=x[finite]
    report={'samples':len(x),'sampling_rate_hz':fs,'duration_seconds':len(x)/fs,'channel':a.channel,'units':units,
            'missing_fraction':float(1-finite.mean()),'valid_samples':int(finite.sum()),
            'note':'Descriptive exploratory analysis, no labels or diagnostic conclusions.'}
    if len(valid):report.update(mean=float(np.mean(valid)),std=float(np.std(valid)),rms=float(np.sqrt(np.mean(valid**2))))
    if finite.all() and len(x)>=8:
        f,power=welch(x,fs=fs,nperseg=min(len(x),max(8,int(2*fs))))
        report['dominant_frequency_hz']=float(f[1+np.argmax(power[1:])]) if np.max(power)>0 else None
    text=json.dumps(report,indent=2)
    if a.out:Path(a.out).write_text(text,encoding='utf-8')
    print(text);return 0

if __name__=='__main__':raise SystemExit(main())
