from types import SimpleNamespace

import pytest

from conifer.converters.onnx import convert_graph


def _attribute(name, **values):
    return SimpleNamespace(name=name, **values)


def _greater_than(value, threshold):
    return value > threshold


def _greater_than_or_equal(value, threshold):
    return value >= threshold


def _one_split_model(mode):
    """Build the small ONNX object shape consumed by convert_graph."""
    tree = SimpleNamespace(
        attribute=[
            _attribute("nodes_treeids", ints=[0, 0, 0]),
            _attribute("nodes_falsenodeids", ints=[2, -1, -1]),
            _attribute("nodes_truenodeids", ints=[1, -1, -1]),
            _attribute("nodes_values", floats=[0.5, 0.0, 0.0]),
            _attribute("nodes_featureids", ints=[0, 0, 0]),
            _attribute("class_weights", floats=[10.0, 20.0]),
            _attribute("nodes_modes", strings=[mode, b"LEAF", b"LEAF"]),
            _attribute("base_values", floats=[0.0]),
        ]
    )
    zip_map = SimpleNamespace(name="ZipMap", attribute=[SimpleNamespace(ints=[0, 1])])
    shape = SimpleNamespace(dim=[SimpleNamespace(dim_value=1), SimpleNamespace(dim_value=1)])
    graph_input = SimpleNamespace(type=SimpleNamespace(tensor_type=SimpleNamespace(shape=shape)))
    return SimpleNamespace(graph=SimpleNamespace(node=[tree, zip_map], input=[graph_input]))


@pytest.mark.parametrize(
    ("mode", "onnx_comparison"),
    [
        (b"BRANCH_GT", _greater_than),
        (b"BRANCH_GTE", _greater_than_or_equal),
    ],
)
@pytest.mark.parametrize("value", [0.25, 0.5, 0.75])
def test_gt_and_gte_modes_keep_onnx_child_semantics(mode, onnx_comparison, value):
    trees, _, _, _, _, splitting_convention = convert_graph(_one_split_model(mode))
    tree = trees[0][0]

    if splitting_convention == "<":
        goes_left = value < 0.5
    else:
        goes_left = value <= 0.5
    conifer_child = tree["children_left"][0] if goes_left else tree["children_right"][0]
    expected_child = 1 if onnx_comparison(value, 0.5) else 2

    assert conifer_child == expected_child
