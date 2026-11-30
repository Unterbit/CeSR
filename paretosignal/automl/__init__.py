"""CeSR's task-aware, budgeted AutoML engine (v0.16)."""

__version__ = "0.16.0"

from .contracts import TaskSpec, SearchSettings, PipelineSpec

__all__ = ["AutoML", "TaskSpec", "SearchSettings", "PipelineSpec", "infer_task", "load_dataset", "load_bundle"]


def __getattr__(name):
    if name == "AutoML":
        from .engine import AutoML
        return AutoML
    if name == "infer_task":
        from .intake import infer_task
        return infer_task
    if name == "load_dataset":
        from .data import load_dataset
        return load_dataset
    if name == "load_bundle":
        from .artifacts import load_bundle
        return load_bundle
    raise AttributeError(name)

