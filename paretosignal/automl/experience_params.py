"""Validate prior recipe values against the current public suggestion space."""
from __future__ import annotations
import math

class _SpaceProbe:
    def __init__(self):
        self.space = {}
    def suggest_categorical(self, name, choices):
        self.space[name] = ('categorical', tuple(choices), None)
        return choices[0]
    def suggest_float(self, name, low, high, *, log=False, step=None):
        self.space[name] = ('float', (low, high), step)
        return low
    def suggest_int(self, name, low, high, *, step=1, log=False):
        self.space[name] = ('int', (low, high), step)
        return low


def valid_enqueued_parameters(spec, recipe, profile):
    from .registry import suggest_parameters
    if not isinstance(recipe, dict):
        return {}
    probe = _SpaceProbe()
    suggest_parameters(spec, probe, profile)
    selected = {}
    for name, (kind, values, step) in probe.space.items():
        key = name[len(spec.id)+1:]
        if key not in recipe:
            continue
        val = recipe[key]
        if kind == 'categorical':
            if not any(type(val) is type(v) and val == v for v in values):
                continue
        elif isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not values[0] <= val <= values[1]:
            continue
        elif kind == 'int' and (not isinstance(val, int) or (val-values[0]) % step):
            continue
        elif kind == 'float' and step is not None and not math.isclose((val-values[0])/step, round((val-values[0])/step), abs_tol=1e-8):
            continue
        selected[name] = val
    return selected
