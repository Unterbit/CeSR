"""Synthetic unit checks; these fixtures are not meta-learning evidence."""
import copy

import pytest

from paretosignal.automl.meta_research import grouped_quality_diagnostic


def portfolios():
    return [{'lineage':f'group-{i}','profile':{'n_rows':100+i,'n_features':4},
             'results':[{'id':'a','loss':float(i%2)},{'id':'b','loss':float(1-i%2)}]}
            for i in range(4)]


def test_grouped_diagnostic_is_research_only_and_ignores_test_fields():
    rows=portfolios()
    baseline=grouped_quality_diagnostic(rows)
    changed=copy.deepcopy(rows)
    for row in changed:
        row['test_score']=999
        for result in row['results']:
            result['test_score']=-999
    assert grouped_quality_diagnostic(changed)==baseline
    assert baseline['completed_folds']==4
    assert baseline['activated'] is False and baseline['activation_status']=='not_eligible'
    assert baseline['minimum_activation_lineages']==50
    with pytest.raises(ValueError,match='below 50'):
        grouped_quality_diagnostic(rows,minimum_activation_lineages=3)


def test_groups_cannot_be_duplicated_and_unknown_candidates_reduce_coverage():
    rows=portfolios()
    with pytest.raises(ValueError,match='one portfolio'):
        grouped_quality_diagnostic(rows+[rows[0]])
    rows[0]['results'].append({'id':'unknown','loss':-100})
    fold=grouped_quality_diagnostic(rows)['folds'][0]
    assert fold['known_candidates']==2 and fold['observed_candidates']==3
    assert fold['coverage_complete'] is False and fold['top1_hit_all_observed'] is False


def test_ties_and_tiny_corpora_do_not_fabricate_comparisons():
    rows=portfolios()[:2]
    assert grouped_quality_diagnostic(rows)['completed_folds']==0
    rows=portfolios()
    for row in rows:
        row['results'][1]['loss']=row['results'][0]['loss']
    result=grouped_quality_diagnostic(rows)
    assert result['completed_folds']==0
    assert result['fold_status_counts']=={'insufficient_non_tied_comparisons':4}
