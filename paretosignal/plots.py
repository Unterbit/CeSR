"""Basic static data and model-selection figures."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def gallery(root,dest):
    root=Path(root)
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,name,xx in zip(axes.flat,
                         ['sine','polynomial','damped_oscillator','piecewise','circle_radius','synthetic_emg_gestures'],
                         ['t','x','t','x','x',None]):
        df=pd.read_csv(root/(name+'.csv'))
        if name=='synthetic_emg_gestures':
            for cl in range(3):
                row=df.loc[df.target==cl].iloc[0]
                ax.plot(np.arange(128)/128.0,row[[f's_{i:03d}' for i in range(128)]].values.astype(float),lw=1.2,label=f'class {cl}')
            ax.legend(loc='upper right',fontsize=7)
            ax.set_xlabel('Time (s)')
        elif name=='circle_radius':
            ax.scatter(df.x,df.y,c=df.target,s=6,cmap='viridis',alpha=.75)
            ax.set_aspect('equal',adjustable='box')
            ax.set_xlabel('x');ax.set_ylabel('y')
        else:
            order=np.argsort(df[xx].to_numpy())
            ax.scatter(df[xx],df.target,s=7,alpha=.5)
            ax.set_xlabel(xx)
        ax.set_title(name.replace('_',' ').title())
    fig.suptitle('Synthetic Ground Truth Benchmarks — not human biosignals',fontsize=15)
    fig.tight_layout()
    fig.savefig(dest,dpi=160,bbox_inches='tight')
    plt.close(fig)


def result_plot(engine,dest):
    fig,ax=plt.subplots(figsize=(8,5))
    for backend in sorted(set(c.backend for c in engine.candidates)):
        points=[c for c in engine.candidates if c.backend==backend]
        ax.scatter([c.latency_ms for c in points],[c.val_error for c in points],label=backend,alpha=.8)
    sel=engine.selected_
    ax.scatter([sel.latency_ms],[sel.val_error],s=160,marker='*',edgecolors='black',
               linewidths=.8,label='Selected',zorder=10)
    ax.set_xscale('log');ax.set_xlabel('Latency / sample, measured in batches (ms)')
    ax.set_ylabel('Validation RMSE' if engine.s.task=='regression' else 'Validation (1 - balanced accuracy)')
    ax.set_title('Accuracy vs. measured pipeline prediction cost')
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest,dpi=160)
    plt.close(fig)
