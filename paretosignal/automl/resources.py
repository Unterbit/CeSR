"""Persistent, isolated training worker with externally enforced deadlines.

Limits cover worker startup, training, validation predictions and model export.
RSS is sampled for the worker and descendants; it is not an OS address-space cap.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import signal
import time


class BoundedWorker:
    def __init__(self, dataset_path, *, memory_limit_mb=2048, threads=1):
        self.dataset_path = str(Path(dataset_path).resolve())
        self.memory_limit_mb = int(memory_limit_mb)
        self.threads = int(threads)
        self.process = self.connection = None
        self.peak_rss_mb = 0.0
        self.starts = 0

    def _start(self):
        from .worker import worker_main
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        self.process = context.Process(target=worker_main, args=(child, self.dataset_path, self.threads), daemon=False)
        self.process.start()
        child.close()
        self.connection = parent
        self.starts += 1

    def _rss(self):
        import psutil
        try:
            parent = psutil.Process(self.process.pid)
            processes = [parent] + parent.children(recursive=True)
            rss = 0
            for process in processes:
                try:
                    rss += process.memory_info().rss
                except psutil.Error:
                    pass
            return rss / 1024**2
        except psutil.Error:
            return 0.0

    def run(self, request, *, timeout_s, on_event=None):
        start = time.monotonic()
        partial_scores, last_phase = [], "worker_startup"
        trial_peak = 0.0
        def stopped(status, error, elapsed):
            return {"status": status, "error": error, "elapsed_s": elapsed,
                    "partial_fold_scores": list(partial_scores), "folds_completed": len(partial_scores),
                    "stopped_phase": last_phase, "peak_rss_mb": trial_peak}
        if timeout_s <= 0:
            return {"status": "timeout", "error": "No remaining training budget.", "elapsed_s": 0.0}
        try:
            if self.process is None or not self.process.is_alive():
                self.close()
                self._start()
            self.connection.send(request)
            while True:
                elapsed = time.monotonic() - start
                if elapsed >= timeout_s:
                    self.close()
                    return stopped("timeout", "Trial or shared training deadline reached.", elapsed)
                rss = self._rss()
                self.peak_rss_mb = max(self.peak_rss_mb, rss)
                trial_peak = max(trial_peak, rss)
                if rss > self.memory_limit_mb:
                    self.close()
                    return stopped("memory_limit", f"Worker process tree exceeded {self.memory_limit_mb} MB.", elapsed)
                if self.connection.poll(min(.05, max(.001, timeout_s - elapsed))):
                    result = self.connection.recv()
                    if result.get("event"):
                        last_phase = result["event"]
                        if result["event"] == "fold":
                            partial_scores.append(result["score"])
                        if on_event is not None and on_event(result) is False:
                            self.close()
                            return stopped("pruned", "Stopped after interim validation evidence.", time.monotonic() - start)
                        continue
                    result["elapsed_s"] = time.monotonic() - start
                    result["peak_rss_mb"] = trial_peak
                    return result
                if not self.process.is_alive():
                    code = self.process.exitcode
                    self.close()
                    return {"status": "failed", "error": f"Training worker exited with code {code}.", "elapsed_s": time.monotonic() - start}
        except (EOFError, BrokenPipeError, ConnectionError, OSError) as exc:
            self.close()
            return {"status": "failed", "error": f"Training worker: {type(exc).__name__}: {exc}", "elapsed_s": time.monotonic() - start}

    def close(self):
        process = self.process
        self.process = None
        if process is not None:
            import psutil
            try:
                parent = psutil.Process(process.pid)
                children = parent.children(recursive=True)
            except psutil.Error:
                children = []
            if os.name == "posix":
                try:
                    # Worker starts a new session; never kill the caller's group.
                    if os.getpgid(process.pid) == process.pid:
                        os.killpg(process.pid, signal.SIGKILL)
                    elif process.is_alive():
                        process.kill()
                except (ProcessLookupError, PermissionError):
                    pass
            elif process.is_alive():
                process.kill()
            for child in children:
                try:
                    child.kill()
                except psutil.Error:
                    pass
            process.join(timeout=.5)
            if process.is_alive():
                process.kill()
                process.join(timeout=.5)
            try:
                process.close()
            except ValueError:
                pass
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
