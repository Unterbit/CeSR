"""Prepare labelled recordings and optionally launch a group-isolated search."""
import argparse
from pathlib import Path
from .recordings import prepare_manifest


def main(argv=None):
    p=argparse.ArgumentParser(description='CeSR: make group-preserving windows from labelled CSV/WFDB recordings')
    p.add_argument('--manifest',required=True,help='CSV with file,group,target; group is patient/subject ID')
    p.add_argument('--channel',required=True);p.add_argument('--fs',type=float);p.add_argument('--time-column')
    p.add_argument('--window',type=float,default=2.);p.add_argument('--overlap',type=float,default=0.)
    p.add_argument('--highpass',type=float);p.add_argument('--lowpass',type=float);p.add_argument('--notch',type=float)
    p.add_argument('--goal',help='Optional limited CeSR goal; requires several independent groups')
    p.add_argument('--positive-label');p.add_argument('--backends',default='adaptive,sklearn')
    p.add_argument('--trials',type=int,default=35);p.add_argument('--seconds',type=float,default=45.)
    p.add_argument('--out',required=True);a=p.parse_args(argv)
    from .output_paths import fresh_run_directory
    chosen=fresh_run_directory(a.out)
    if str(chosen)!=a.out:print('Existing output preserved; writing new run to',chosen)
    a.out=str(chosen)
    path,meta=prepare_manifest(a.manifest,a.out,channel=a.channel,fs=a.fs,window_seconds=a.window,overlap=a.overlap,
        time_column=a.time_column,highpass=a.highpass,lowpass=a.lowpass,notch=a.notch)
    print(f"Saved {meta['n_windows']} windows from {meta['n_groups']} independent groups to {path}")
    if a.goal:
        if meta['n_groups']<5:raise ValueError('At least five independent groups are needed for train/validation/test; more are needed for reliable group CV')
        from .goal_cli import main as run_goal
        names=','.join(f's_{i:04d}' for i in range(meta['n_samples_per_window']))
        cmd=['--goal',a.goal,'--data',str(path),'--target','target','--features',names,'--groups','group',
             '--input-kind','signal_window','--backends',a.backends,'--adaptive-trials',str(a.trials),
             '--adaptive-seconds',str(a.seconds),'--out',str(Path(a.out)/'model')]
        if a.positive_label is not None:cmd+=['--positive-label',a.positive_label]
        return run_goal(cmd)
    return 0

if __name__=='__main__':raise SystemExit(main())
