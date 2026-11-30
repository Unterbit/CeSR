"""Fixed, synthetic development catalogue used by the local pilot only."""
from __future__ import annotations
from functools import lru_cache
from io import StringIO
import pandas as pd
from sklearn.datasets import make_classification
from paretosignal.automl.data import dataset_fingerprint

SEEDS={'dev.synthetic.001':101,'dev.synthetic.002':102,'dev.synthetic.003':103}


def dataset(catalogue_id):
    if catalogue_id not in SEEDS:raise ValueError('Unknown public development dataset')
    X,y=make_classification(n_samples=130,n_features=6,n_informative=4,n_redundant=0,class_sep=1.1,random_state=SEEDS[catalogue_id])
    return pd.DataFrame(X,columns=[f'x{i}' for i in range(6)]),y


def csv_bytes(catalogue_id):
    X,y=dataset(catalogue_id);X['outcome']=y
    return X.to_csv(index=False).encode('utf-8')


@lru_cache(maxsize=3)
def approved_fingerprints(catalogue_id):
    X,y=dataset(catalogue_id)
    frame=pd.read_csv(StringIO(csv_bytes(catalogue_id).decode('utf-8')))
    csv_X=frame.drop(columns=['outcome']);csv_y=frame['outcome'].to_numpy()
    # Studio deliberately preserves classification labels as strings; both
    # representations denote exactly the same fixed public synthetic labels.
    return frozenset({dataset_fingerprint(X,y),dataset_fingerprint(X,y.astype(str)),
                      dataset_fingerprint(csv_X,csv_y),dataset_fingerprint(csv_X,csv_y.astype(str))})
