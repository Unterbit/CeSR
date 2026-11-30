"""Separate, validation-only rankings using the supplied rank_metrics module.

Candidate IDs distinguish repeated model names. Exclude missing measures only
from the affected ranking; no test metric enters these lists.
"""
import math
import pandas as pd
from rank_metrics import rank_metrics


def candidate_rankings(table):
    required={'id','label','backend','view','validation_error','batch_ms_per_row','model_kib','feasible','selected'}
    missing=required-set(table.columns)
    if missing:raise ValueError('Candidate table missing: '+', '.join(sorted(missing)))
    if table['id'].duplicated().any():raise ValueError('Candidate IDs must be unique')
    rows=[]
    # Input to user module calls all share aligned IDs; each criterion gets its
    # own finite subset. Negative validation error is higher-is-better, whether
    # the task is RMSE or a classification error. Returned values stay errors.
    for metric,col,which in [('validation_error','validation_error',1),('batch_ms_per_row','batch_ms_per_row',0),('model_kib','model_kib',2)]:
        subset=table[pd.to_numeric(table[col],errors='coerce').map(lambda x: math.isfinite(x))]
        ids=subset['id'].tolist(); vals=[float(v) for v in subset[col]]
        order=rank_metrics(vals,[-v for v in vals],vals,ids)[which]
        lookup={int(row['id']):row for _,row in subset.iterrows()}
        for rank,(candidate_id,_) in enumerate(order,start=1):
            row=lookup[int(candidate_id)]
            rows.append({'criterion':metric,'position':rank,'candidate_id':int(candidate_id),
                         'candidate':row['label'],'backend':row['backend'],'view':row['view'],
                         'value':float(row[col]),'unit':{'validation_error':'task error (lower is better)',
                              'batch_ms_per_row':'milliseconds per row, batched','model_kib':'KiB, joblib pipeline'}[metric],
                         'feasible':bool(row['feasible']),'selected':bool(row['selected'])})
    return pd.DataFrame(rows,columns=['criterion','position','candidate_id','candidate','backend','view','value','unit','feasible','selected'])
