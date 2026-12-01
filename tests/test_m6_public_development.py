"""The curated acquisition cannot follow arbitrary links or accept changed data."""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acquire_m6_openml import DATASETS, check_url
from seed_m6_openml import checked_data


def test_openml_download_host_allowlist():
    check_url('https://openml.org/datasets/0000/0061/dataset_61.arff')
    for url in ('http://openml.org/data', 'https://openml.org.evil.example/data',
                'https://name:password@openml.org/data', 'https://openml.org:444/data'):
        with pytest.raises(ValueError):
            check_url(url)
    assert len(DATASETS) <= 10
    assert len({item['lineage'] for item in DATASETS}) == len(DATASETS)


def test_checked_data_rejects_changes_and_incorrect_schema(tmp_path):
    raw = b'@relation fixture\n@attribute x numeric\n@attribute class {a,b}\n@data\n1,a\n2,b\n'
    (tmp_path/'openml_1.arff').write_bytes(raw)
    item = {'id': 1, 'md5': hashlib.md5(raw).hexdigest(), 'target': 'class'}
    X,y,digest = checked_data(tmp_path, item)
    assert X.shape == (2,1) and list(y) == ['a','b']
    assert digest == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match='target schema'):
        checked_data(tmp_path, {**item, 'target':'x'})
    (tmp_path/'openml_1.arff').write_bytes(raw+b'changed')
    with pytest.raises(ValueError, match='changed'):
        checked_data(tmp_path, item)
    (tmp_path/'openml_1.arff').write_bytes(b'x' * (1024 * 1024 + 1))
    with pytest.raises(ValueError, match='changed'):
        checked_data(tmp_path, item)
