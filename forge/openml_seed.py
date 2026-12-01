"""Reviewed, immutable OpenML development inputs for the local Forge queue."""
from __future__ import annotations
import hashlib
from io import StringIO
from pathlib import Path

CATALOGUE = {
    61: {'sha256':'38110f3fd3cef003ca4909038a4d6b235f36a85d036dc7eedeff67c5925e826c',
         'fingerprint':'cb33256afc2f664134f853a60d961a3a4deedb7bd7135b2c5d46715e9a528305',
         'lineage':'uci.iris','target':'class','rows':150,'features':4},
    187: {'sha256':'b05527e551936188ae8a202a66b0ad74bd08d360f391e8476707a91466f0bffe',
          'fingerprint':'be3d43d10ee99af7f121c4e759e6db786344f316d1c3a98f2f53e59803c6520a',
          'lineage':'uci.wine-recognition','target':'class','rows':178,'features':13},
    1499: {'sha256':'046bdfe0e5fd61facc8866ed04cece5720f23827290cb3a1461c53155e746847',
           'fingerprint':'1adfdbbe75991ec5cab368e5973a62c3aa1d3f938441b29481295fec4b78a31f',
           'lineage':'uci.wheat-seeds','target':'Class','rows':210,'features':7},
}
MAX_BYTES = 1024 * 1024


def dataset_spec(identifier):
    if type(identifier) is not int or identifier not in CATALOGUE:
        raise ValueError('Unknown reviewed OpenML dataset')
    item=CATALOGUE[identifier]
    return {'kind':'openml_development','openml_id':identifier,'sha256':item['sha256'],
            'lineage':item['lineage'],'role':'meta_train'}


def read_checked(folder, identifier):
    item=CATALOGUE[identifier]
    path=Path(folder)/f'openml_{identifier}.arff'
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p.exists()):
        raise ValueError('Unsafe development data path')
    if path.stat().st_size>MAX_BYTES:
        raise ValueError('Development input exceeds size limit')
    with path.open('rb') as stream:
        raw=stream.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES or hashlib.sha256(raw).hexdigest()!=item['sha256']:
        raise ValueError('Development input checksum mismatch')
    return raw


def parse_checked(raw, identifier):
    import numpy as np
    import pandas as pd
    from scipy.io import arff
    from paretosignal.automl.data import dataset_fingerprint
    item=CATALOGUE[identifier]
    if len(raw)>MAX_BYTES or hashlib.sha256(raw).hexdigest()!=item['sha256']:
        raise ValueError('Development input checksum mismatch')
    records,metadata=arff.loadarff(StringIO(raw.decode('utf-8')))
    frame=pd.DataFrame(records);target=item['target']
    if target not in frame or metadata[target][0]!='nominal':
        raise ValueError('Unexpected development target schema')
    X=frame.drop(columns=[target])
    if X.shape!=(item['rows'],item['features']) or not all(metadata[name][0]=='numeric' for name in X.columns):
        raise ValueError('Unexpected development feature schema')
    y=np.array([v.decode('utf-8') if isinstance(v,bytes) else str(v) for v in frame[target]])
    if dataset_fingerprint(X,y)!=item['fingerprint']:
        raise ValueError('Development training fingerprint mismatch')
    return X,y
