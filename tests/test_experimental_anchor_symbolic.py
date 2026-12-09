from types import SimpleNamespace

from paretosignal.automl.scheduling import reserve_experimental_anchor


def spec(family):
    return SimpleNamespace(family=family, representation='raw', id='regression.tabular.raw.'+family)


def test_experimental_anchor_cannot_displace_the_only_symbolic_anchor():
    ridge,symbolic,boost=map(spec,('ridge','sparse_equation','xgboost'))
    anchors,chosen=reserve_experimental_anchor([ridge,symbolic,boost],[ridge,symbolic],seed=42)
    assert anchors==[ridge,symbolic]
    assert chosen is None


def test_experimental_anchor_can_replace_another_non_symbolic_slot():
    ridge,symbolic,tree,boost=map(spec,('ridge','sparse_equation','extra_trees','xgboost'))
    anchors,chosen=reserve_experimental_anchor([ridge,symbolic,tree,boost],[ridge,symbolic,tree],seed=42)
    assert ridge in anchors and symbolic in anchors and boost in anchors
    assert tree not in anchors and chosen==boost.id
