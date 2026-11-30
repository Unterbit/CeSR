"""Conservative dataset inspection; suggestions are never silently applied."""
from __future__ import annotations
import pandas as pd


def profile_dataset(df, *, target=None, groups=None):
    if df.columns.duplicated().any():raise ValueError('Duplicate column names are not supported')
    hints={};fields=[]
    for col in df.columns:
        series=df[col];name=str(col);lower=name.lower()
        if lower in ('subject','subject_id','patient','patient_id','participant_id','group','group_id','recording_id'):
            hints[name]='possible subject or recording identifier; verify it identifies independent subjects'
        elif lower in ('timestamp','time','datetime','date'):
            hints[name]='possible time column; verify units and ordering'
        elif lower in ('target','label','diagnosis','class','outcome'):
            hints[name]='possible target; verify before use'
        fields.append({'name':name,'dtype':str(series.dtype),'missing':int(series.isna().sum()),'unique':int(series.nunique(dropna=True))})
    warnings=[]
    if len(df)<100:warnings.append('Small dataset: estimates and model selection can be unstable.')
    if groups is None:warnings.append('No group column supplied: independent rows are assumed; repeated subjects or overlapping windows may leak.')
    if target is not None:
        if target not in df:raise ValueError(f'Target {target} missing')
        copies=[str(c) for c in df.columns if c!=target and df[c].equals(df[target])]
        if copies:warnings.append('Exact copies of the target detected in: '+', '.join(copies)+'; do not use as predictors without review.')
    return {'rows':len(df),'columns':fields,'suspected_roles':hints,'target':target,'group_column':groups,'warnings':warnings,
            'note':'Suggestions are heuristics, not verified data semantics. Numeric finite predictors are currently required.'}
