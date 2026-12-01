"""The curated acquisition cannot follow arbitrary links or accept changed data."""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acquire_m6_openml import DATASETS, check_url
from acquire_m6_openml_extension import DATASETS as EXTENSION_DATASETS
from seed_m6_openml import checked_data
from check_m6_openml_neighbors import paired_results


def test_openml_download_host_allowlist():
    check_url('https://openml.org/datasets/0000/0061/dataset_61.arff')
    for url in ('http://openml.org/data', 'https://openml.org.evil.example/data',
                'https://name:password@openml.org/data', 'https://openml.org:444/data'):
        with pytest.raises(ValueError):
            check_url(url)
    assert len(DATASETS) <= 10
    assert len({item['lineage'] for item in DATASETS}) == len(DATASETS)


def test_reviewed_extension_stays_within_approved_dataset_limit():
    from forge.openml_seed import CATALOGUE,DEFAULT_IDS
    ids=[item['id'] for item in DATASETS+EXTENSION_DATASETS]
    assert len(ids)==len(set(ids))==8 and len(ids)<=10
    assert set(ids)==set(CATALOGUE) and set(DEFAULT_IDS)=={61,187,1499}
    assert all(CATALOGUE[item['id']]['lineage']==item['lineage'] for item in DATASETS+EXTENSION_DATASETS)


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


def test_comparison_excludes_failed_fallback_or_different_folds():
    row = {'openml_id':61,'status':'complete','confirmation_status':'complete',
           'confirmation_audit':'verified','score_kind':'confirmation_cv','score':.8,
           'discovery_split_sha256':'discovery','confirmation_split_sha256':['confirmation']}
    cold={**row,'arm':'cold'};guided={**row,'arm':'neighbors','score':.9}
    assert paired_results([cold,guided])[0]['neighbor_minus_cold'] == pytest.approx(.1)
    for change in ({'status':'failed'},{'confirmation_status':'fallback'},
                   {'confirmation_split_sha256':['other']},{'discovery_split_sha256':'other'},
                   {'discovery_split_sha256':None}):
        assert paired_results([cold,{**guided,**change}])[0]['neighbor_minus_cold'] is None
    assert len(paired_results([cold,guided],datasets=DATASETS+EXTENSION_DATASETS))==8
