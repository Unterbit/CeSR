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
    11: {'sha256':'87d3943cea423bb376be52b5dfec17f79c63108dddcf40e0a46e5ba7196a5c24',
         'fingerprint':'225ea3c7ca97c3bab63126e8692f4cbc483cca3a989a39cdf7705f4f91739bb0',
         'lineage':'uci.balance-scale','target':'class','rows':625,'features':4},
    41: {'sha256':'1a25ef32fda9f5dac5b1e4222a4e7b3e76005d9785f3751e877ce900d84600b1',
         'fingerprint':'ade30a6fded32a64aaa2762a143922ec63cf982a51558142afe158a3b8260a5b',
         'lineage':'uci.glass-identification','target':'Type','rows':214,'features':9},
    59: {'sha256':'bcbf8c656fe9a44a87df76003b9b2b6b36bfc52c01f0e316014cebbce9ccb701',
         'fingerprint':'01fe0e25a2b72a757f58ad3ba062f000b91c8bfdce33ee55b187220eefe9a014',
         'lineage':'uci.ionosphere','target':'class','rows':351,'features':34},
    1462: {'sha256':'ba23e986caffafbdce29c651278bb0455cdae5c2274e86afe4716c47a4fb278d',
           'fingerprint':'b96d2640c6873ee73ebaf06797970871d7741e8c591d48ae24dea38ec3f71124',
           'lineage':'uci.banknote-authentication','target':'Class','rows':1372,'features':4},
    1494: {'sha256':'959bdf9d436405525d63b01c85d8d5f6f9d5f8ff90f9b1d163ef8b5d7255722c',
           'fingerprint':'efdca17aa0a8912db52c79904a9f2d2d906bf660f7f6e557c28daf816b88dd34',
           'lineage':'uci.qsar-biodegradation','target':'Class','rows':1055,'features':41},
}
DEFAULT_IDS=(61,187,1499)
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
