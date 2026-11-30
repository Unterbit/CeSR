"""Process/RSS and repeatable latency benchmarks; measured values are hardware-specific."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
import os
import time
import threading
import numpy as np

@dataclass
class MemoryObservation:
    baseline_mb: float = float('nan')
    peak_mb: float = float('nan')
    peak_increment_mb: float = float('nan')
    samples: int = 0

@contextmanager
def observed_process_memory(interval_s=.025):
    """RSS approximation for this process + spawned children, sampled in a thread.

    Unlike tracemalloc, includes native and child-process RSS approximately.
    Sampling may miss short-lived spikes and double-count shared memory.
    Not a hard device RAM bound, especially during Julia startup.
    """
    result=MemoryObservation()
    try:
        import psutil
        process=psutil.Process(os.getpid())
        def rss():
            allp=[process]
            try: allp+=process.children(recursive=True)
            except psutil.Error: pass
            total=0
            for p in allp:
                try: total+=p.memory_info().rss
                except psutil.Error: pass
            return total/(1024*1024)
        result.baseline_mb=rss()
        result.peak_mb=result.baseline_mb
        stopping=threading.Event()
        def scan():
            while not stopping.wait(interval_s):
                x=rss()
                result.peak_mb=max(result.peak_mb,x)
                result.samples+=1
        thread=threading.Thread(target=scan,daemon=True); thread.start()
    except (ImportError,Exception):
        thread=None
    try:
        yield result
    finally:
        if thread is not None:
            stopping.set(); thread.join(timeout=2)
            try: result.peak_mb=max(result.peak_mb,rss())
            except Exception: pass
            result.peak_increment_mb=max(0.0,result.peak_mb-result.baseline_mb)


def inference_latency(estimator, X, repeats=13, batch_size=64) -> dict:
    """p50/p95 of **wall time** per predict call, plus batched per-row latency.

    End-to-end pipeline includes preprocessing; independent per-sample is different
    from batched amortized latency, and neither is a guarantee on another device.
    """
    X=np.asarray(X)
    if len(X)==0: raise ValueError('Cannot time an empty input')
    repeats=max(5,int(repeats))
    batch=X[:min(batch_size,len(X))]
    single=X[:1]
    estimator.predict(batch)  # warmup before measuring
    estimator.predict(single)
    def profile(rows):
        timings=[]
        for _ in range(repeats):
            t0=time.perf_counter_ns();pred=estimator.predict(rows)
            if len(pred)!=len(rows):raise ValueError('Timing prediction shape mismatch')
            timings.append((time.perf_counter_ns()-t0)/1e6)
        return np.asarray(timings)
    one=profile(single); many=profile(batch)
    return {'single_p50_ms':float(np.median(one)),
            'single_p95_ms':float(np.percentile(one,95)),
            'batch_p50_ms':float(np.median(many)),
            'batch_p95_ms':float(np.percentile(many,95)),
            'batch_size':int(len(batch)),
            'batch_per_row_ms':float(np.median(many)/len(batch))}


def latency_scale(estimator, X, sizes=(1,8,32,64,128), repeats=5):
    """Empirical total wall-clock predict time vs batch size. NOT formal Big-O."""
    X=np.asarray(X)
    if not len(X):return []
    results=[]
    for n in sizes:
        samples=X[np.arange(n)%len(X)]
        estimator.predict(samples)
        times=[]
        for _ in range(repeats):
            t0=time.perf_counter_ns();estimator.predict(samples)
            times.append((time.perf_counter_ns()-t0)/1e6)
        results.append({'batch_rows':int(n),'median_total_ms':float(np.median(times))})
    return results
