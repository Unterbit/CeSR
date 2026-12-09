import io
import json
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from paretosignal.automl.cli import read_prediction_input
from paretosignal.automl.contracts import TaskSpec
from paretosignal.automl.data import load_dataset
from paretosignal.automl.image_data import FEATURES
from paretosignal.cortex.probe_research import ProbeResearchPolicy, prioritize_contenders
from forge.benchmark import build_config

TASK = TaskSpec(task='classification', input_kind='tabular', metric='accuracy', split='iid')
LINEAR = 'classification.tabular.raw.logistic'
TREE = 'classification.tabular.raw.extra_trees'
OTHER = 'classification.tabular.raw.lightgbm'


def _policy(correlated=True):
    entries = []
    for i in range(8):
        tree_wins = i < 4
        rank = (90 if tree_wins else 10) if correlated else 50
        entries.append({'lineage': f'source{i}', 'task': 'classification', 'input_kind': 'tabular',
                        'metric': 'accuracy', 'split': 'iid', 'folds': 3,
                        'pipelines': [{'pipeline_id': LINEAR, 'rank': 20 if tree_wins else 80},
                                      {'pipeline_id': TREE, 'rank': 80 if tree_wins else 20},
                                      {'pipeline_id': OTHER, 'rank': rank}]})
    policy = ProbeResearchPolicy.__new__(ProbeResearchPolicy)
    policy._bytes = json.dumps({'entries': entries}).encode()
    return policy


def _probes():
    return [{'pipeline_id': LINEAR, 'stage': 'anchor', 'status': 'complete', 'fold_count': 3, 'loss': .4},
            {'pipeline_id': TREE, 'stage': 'anchor', 'status': 'complete', 'fold_count': 3, 'loss': .2}]


def test_probe_requires_complete_training_folds_and_validated_source_signal():
    policy = _policy()
    result, info = policy.recommend_after_probes(TASK, [OTHER], _probes(), folds=3)
    assert result[OTHER]['priority_delta'] > 0
    assert result[OTHER]['loo_mse'] < result[OTHER]['loo_baseline_mse']
    assert info['tree_beats_linear']
    for bad in ([*_probes()[:1]], [{**p, 'fold_count': 2} for p in _probes()]):
        assert not policy.recommend_after_probes(TASK, [OTHER], bad, folds=3)[0]
    assert not _policy(False).recommend_after_probes(TASK, [OTHER], _probes(), folds=3)[0]
    assert not policy.recommend_after_probes(TASK, [OTHER], _probes(), folds=3,
                                               excluded_lineages=['source0', 'source1', 'source2'])[0]


def test_probe_is_opt_in_and_forge_arms_are_matched():
    with pytest.raises(ValueError, match='local research'):
        build_config({'format': 1, 'datasets': [{'name': 'example'}]}, 'history', probe_research_cortex=True)
    config = build_config({'format': 1, 'datasets': [{'name': 'example'}]}, 'history',
                          research_cortex_package='policy', research_cortex_keys='keys', probe_research_cortex=True)
    arms = {v['name']: v for v in config['variants']}
    assert arms['probe_cortex']['cortex_mode'] == 'probe_research'
    assert arms['probe_cortex']['settings'] == arms['cold']['settings']


def test_probe_never_reorders_unrelated_contenders_on_abstention_or_anchor_only():
    choices = [SimpleNamespace(id=name) for name in ('a', 'b', 'c')]
    assert prioritize_contenders(choices, {}) == choices
    assert prioritize_contenders(choices, {'already_tested_anchor': {'priority_delta': .2}}) == choices
    assert [x.id for x in prioritize_contenders(choices, {'c': {'priority_delta': .2}})] == ['a', 'c', 'b']


def _image(color):
    result = io.BytesIO()
    Image.new('RGB', (10, 8), color).save(result, format='PNG')
    return result.getvalue()


def _archive(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        for name, content in entries:
            archive.writestr(name, content)
    stream.name = 'images.zip'
    stream.seek(0)
    return stream


def test_labelled_images_and_prediction_have_identical_feature_schema():
    img = _image('red')
    archive = _archive([('red/a.png', img), ('red/b.png', img), ('blue/c.png', _image('blue')), ('blue/d.png', _image('blue'))])
    dataset = load_dataset(archive)
    assert dataset.X.shape == (4, 3072) and dataset.task_hint == 'classification'
    assert list(dataset.X.columns) == FEATURES
    X, frame = read_prediction_input(archive, SimpleNamespace(task={'input_kind': 'tabular'}, feature_names=FEATURES))
    assert np.array_equal(dataset.X.to_numpy(), X.to_numpy())
    assert frame['image_file'].tolist() == ['blue/c.png', 'blue/d.png', 'red/a.png', 'red/b.png']
    with pytest.raises(ValueError, match='not trained'):
        read_prediction_input(archive, SimpleNamespace(task={}, feature_names=['x']))


def test_rejects_unsafe_or_unlabelled_image_archives_and_explains_other_formats():
    with pytest.raises(ValueError, match='unsafe'):
        load_dataset(_archive([('../escape.png', _image('red'))]))
    with pytest.raises(ValueError, match='class folder'):
        load_dataset(_archive([('one.png', _image('red'))]))
    stream = io.BytesIO(b'not an Excel workbook'); stream.name = 'data.xlsx'
    with pytest.raises(ValueError, match='Export one worksheet as CSV'):
        load_dataset(stream)


def test_file_path_columns_warn_that_content_is_not_loaded():
    import pandas as pd
    data = pd.DataFrame({'photo': ['a.png', 'b.jpg', 'c.png', 'd.jpg'], 'target': [0, 1, 0, 1]})
    dataset = load_dataset(data)
    assert any('does not read the files' in warning and 'photo' in warning for warning in dataset.warnings)


def test_image_training_and_exported_prediction_script(tmp_path):
    from paretosignal.automl import AutoML, SearchSettings
    from paretosignal.automl.artifacts import save_bundle
    entries = [(f'{label}/{i}.png', _image(color))
               for label, color in [('red', 'red'), ('blue', 'blue')] for i in range(6)]
    archive = _archive(entries)
    dataset = load_dataset(archive)
    settings = SearchSettings(experimental_models=True, search_policy='fixed_portfolio',
        candidate_ids=['classification.tabular.raw.logistic'], time_budget_s=45,
        trial_timeout_s=18, max_trials=3, shortlist_size=3, folds=2,
        ensemble=False, symbolic='off', signal_backends=False, threads_per_trial=1)
    model = AutoML(TaskSpec(task='classification', input_kind='tabular', metric='accuracy', split='iid'), settings)
    model.fit(dataset.X, dataset.y, feature_names=dataset.feature_names)
    bundle = tmp_path/'bundle'
    save_bundle(model, bundle)
    image_file = tmp_path/'new.png'; image_file.write_bytes(_image('red'))
    output = tmp_path/'predictions.csv'
    proc = subprocess.run([sys.executable, str(bundle/'predict.py'), '--data', str(image_file), '--out', str(output)],
                          text=True, capture_output=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    import pandas as pd
    result = pd.read_csv(output)
    assert result['prediction'].tolist() == ['red']
    assert result['image_file'].tolist() == ['new.png']
    assert 'Pillow==' in (bundle/'requirements-predict.txt').read_text()
