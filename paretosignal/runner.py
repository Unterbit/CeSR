"""Externally enforced whole-arm wall limits and immutable resumable trials."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import uuid

THREAD_ENV = ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','JULIA_NUM_THREADS')

def atomic_json(path, value):
    path=Path(path)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,default=str),encoding='utf-8')
    os.replace(temp,path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def cleanup_process_tree(proc):
    # The session encompasses Julia and any grandchildren, including children
    # whose immediate parent has already exited. No shell interpolation.
    if os.name=='posix':
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    elif proc.poll() is None:
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True)
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()

def isolated_run(item,suite,out,arm,seed,budget,max_features=12,tolerance=.05,constraints=None,save_full=True):
    if budget<=0:raise ValueError('Budget must be positive')
    folder=Path(out)/item['name']/arm/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    payload=dict(item=item,suite=str(Path(suite).resolve()),out=str(Path(out).resolve()),
                 arm=arm,seed=int(seed),budget=float(budget),max_features=max_features,
                 tolerance=tolerance,constraints=constraints or {},save_full=save_full)
    request=folder/'request.json'; response=folder/'worker_result.json'
    atomic_json(request,payload)
    response.unlink(missing_ok=True)
    env=os.environ.copy();env.update({key:'1' for key in THREAD_ENV})
    env['PYTHONHASHSEED']=str(int(seed));env['PYTHONUNBUFFERED']='1'
    env['PARETOSIGNAL_CPU']=str(min(os.sched_getaffinity(0))) if hasattr(os,'sched_getaffinity') else ''
    env['PYTHONPATH']=str(Path(__file__).resolve().parent.parent)+os.pathsep+env.get('PYTHONPATH','')
    command=[sys.executable,str(Path(__file__).with_name('trial_worker.py')),str(request.resolve()),str(response.resolve())]
    started=time.perf_counter(); timed_out=False; peak=0.; cpu=0.
    with (folder/'worker.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=(os.name=='posix'))
        try:
            import psutil
            parent=psutil.Process(proc.pid)
            cpu_seen={}
            while proc.poll() is None:
                remaining=budget-(time.perf_counter()-started)
                if remaining<=0:
                    timed_out=True;break
                try:
                    processes=[parent]+parent.children(recursive=True)
                    rss=0
                    for child in processes:
                        try:
                            rss+=child.memory_info().rss
                            times=child.cpu_times();cpu_seen[(child.pid,child.create_time())]=times.user+times.system
                        except psutil.Error:pass
                    peak=max(peak,rss/(1024**2));cpu=sum(cpu_seen.values())
                except psutil.Error:pass
                try:proc.wait(timeout=min(.05,remaining))
                except subprocess.TimeoutExpired:pass
            elapsed=time.perf_counter()-started
            if elapsed>budget:timed_out=True
        finally:
            cleanup_process_tree(proc)
    total=time.perf_counter()-started
    base=dict(dataset=item['name'],arm=arm,seed=seed,strict_total_wall_budget_s=budget,
              actual_total_wall_s=elapsed,cleanup_wall_s=total-elapsed,
              arm_peak_rss_mb=peak,observed_cpu_seconds=cpu,
              cpu_affinity_requested=env['PARETOSIGNAL_CPU'],threads=1)
    if timed_out:
        record=dict(status='TIMEOUT',error_message=f'Whole-arm deadline exceeded ({budget:g}s); partial outputs are not scored.')
    elif response.exists():
        record=json.loads(response.read_text(encoding='utf-8'))
    else:
        record=dict(status='FAILED',error_message=f'Worker exit {proc.returncode}; see worker.log')
    record.update(base)
    record['budget_overrun']=bool(elapsed>budget)
    record['actual_over_budget_ratio']=elapsed/budget
    atomic_json(folder/'result.json',record)
    return record

def run_resumable_suite(suite,out,dataset_names,arms,seeds,budget,max_features,tolerance,constraints,save_full):
    import pandas as pd
    from .comparison import ARMS,summarize,make_plots
    suite=Path(suite).resolve()
    if out is None:out=Path('comparison_reports')/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Seeds must be nonempty and unique')
    if budget<=0:raise ValueError('Budget must be positive')
    manifest=json.loads((suite/'advanced_manifest.json').read_text(encoding='utf-8'))
    items=[i for i in manifest if dataset_names is None or i['name'] in dataset_names]
    if not items:raise ValueError('No selected datasets found in manifest')
    if dataset_names and set(dataset_names)-{i['name'] for i in items}:raise ValueError('Unknown requested dataset')
    arms=arms or ['sklearn_only','flaml_only','pysr_only','pysr_native','paretosignal_full']
    if set(arms)-set(ARMS) or len(set(arms))!=len(arms):raise ValueError('Unknown or duplicate arms')
    for item in items:
        if Path(item['name']).name!=item['name'] or item['name'] in ('.','..'):raise ValueError('Dataset name must be a basename')
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    config=dict(datasets=items,arms=arms,seeds=list(seeds),budget=budget,max_features=max_features,
                tolerance=tolerance,constraints=constraints or {},save_full=save_full,
                data_hashes={i['name']:digest(suite/i['file']) for i in items},
                code_hashes={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
                environment=versions,python=sys.version,platform=platform.platform())
    lock=out/'.running.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:raise RuntimeError('This output folder is already locked; use a new folder, or remove the lock only after confirming its process stopped')
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        config_path=out/'config.json'
        if config_path.exists():
            if json.loads(config_path.read_text())!=config:raise ValueError('Resume configuration, source, data or environment changed; choose a new output directory')
        else:atomic_json(config_path,config)
        atomic_json(out/'protocol.json',dict(strict_total_wall_budget=True,
            budget_seconds=budget,threads=1,startup_included=True,export_profiling_included=True,
            timeout_policy='Kill process tree; do not score partial outputs',
            search_fraction=.55,measurement='sampled process-tree RSS; CPU seconds sampled, not capped',
            inference_memory='Fresh Python process including interpreter, imports and loaded pipeline; not model-only RAM',
            test_policy='One scored prediction per selected model. Validation inputs used for profiling and export verification.',
            startup_policy='Fresh process per trial; shared installed package and OS disk caches. Julia import/compilation counts.',
            summary_policy='Only COMPLETED arms; skips, failures and timeouts remain in individual records',
            seed_interpretation='Split/search seeds on fixed datasets, not independent physiological cohorts'))
        rows=[]
        for item in items:
            for seed in seeds:
                # Rotate arm order by seed, avoiding a fixed first-arm cache advantage.
                order=list(arms);offset=int(seed)%len(order);order=order[offset:]+order[:offset]
                for arm in order:
                    result=out/item['name']/arm/f'seed_{seed}'/'result.json'
                    row=json.loads(result.read_text()) if result.exists() else isolated_run(item,suite,out,arm,seed,budget,max_features,tolerance,constraints,save_full)
                    rows.append(row)
                    tmp=out/'comparison_runs.tmp.csv';pd.DataFrame(rows).to_csv(tmp,index=False);os.replace(tmp,out/'comparison_runs.csv')
                    print(f"{item['name']} {arm} seed={seed} {row['status']}",flush=True)
        df=pd.DataFrame(rows);summary,pairs=summarize(df)
        summary.to_csv(out/'comparison_summary.csv',index=False);pairs.to_csv(out/'paired_comparisons.csv',index=False)
        make_plots(df,out)
        print('Results:',out.resolve(),flush=True)
        return df
    finally:lock.unlink(missing_ok=True)
