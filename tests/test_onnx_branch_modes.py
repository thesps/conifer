import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

import conifer


def _classifier(mode, missing):
    # The true child of the root tests a second feature. Each leaf has a distinct score.
    attrs = {}
    if missing is not None:
        attrs["nodes_missing_value_tracks_true"] = [*missing, 0, 0, 0]
    tree = helper.make_node(
        "TreeEnsembleClassifier", ["x"], ["label", "scores"], domain="ai.onnx.ml",
        nodes_treeids=[0] * 5,
        nodes_nodeids=[0, 1, 2, 3, 4],
        nodes_modes=[mode, mode, "LEAF", "LEAF", "LEAF"],
        nodes_featureids=[0, 1, 0, 0, 0],
        nodes_values=[0.5, 0.25, 0., 0., 0.],
        nodes_truenodeids=[1, 3, 0, 0, 0],
        nodes_falsenodeids=[2, 4, 0, 0, 0],
        class_treeids=[0, 0, 0], class_nodeids=[2, 3, 4], class_ids=[0, 0, 0],
        class_weights=[0.25, 0.5, 0.75], classlabels_int64s=[0, 1], base_values=[0.],
        **attrs,
    )
    zip_map = helper.make_node(
        "ZipMap", ["scores"], ["probs"], name="ZipMap", domain="ai.onnx.ml", classlabels_int64s=[0, 1]
    )
    probs = helper.make_sequence_type_proto(
        helper.make_map_type_proto(TensorProto.INT64, helper.make_tensor_type_proto(TensorProto.FLOAT, []))
    )
    graph = helper.make_graph(
        [tree, zip_map], "branch_modes",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 2])],
        [helper.make_tensor_value_info("label", TensorProto.INT64, [None]), helper.make_value_info("probs", probs)],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 15), helper.make_opsetid("ai.onnx.ml", 3)], ir_version=8
    )
    onnx.checker.check_model(model)
    return model


def _reference(model):
    # Include equality at both thresholds and NaNs in either or both features.
    x = np.array([[a, b] for a in (0., 0.5, 1., np.nan) for b in (0., 0.25, 1., np.nan)], dtype=np.float32)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return x, [row[1] for row in session.run(["probs"], {"x": x})[0]]


@pytest.mark.parametrize("mode", ["BRANCH_GT", "BRANCH_GTE", "BRANCH_LT", "BRANCH_LEQ"])
@pytest.mark.parametrize("missing", [None, (0, 1), (1, 0)], ids=["default", "false_true", "true_false"])
def test_onnx_branch_modes(mode, missing, tmp_path):
    model = _classifier(mode, missing)
    x, expected = _reference(model)
    converted = conifer.converters.convert_from_onnx(model)
    np.testing.assert_array_equal(converted.decision_function(x), expected)

    path = str(tmp_path / "model.json")
    converted.save(path)
    np.testing.assert_array_equal(conifer.model.load_model(path).decision_function(x), expected)


@pytest.mark.parametrize("backend,options", [
    ("cpp", {}),
    ("xilinxhls", {"Unroll": True}),
    ("xilinxhls", {"Unroll": False}),
])
def test_onnx_missing_values_compiled(backend, options, tmp_path):
    model = _classifier("BRANCH_GTE", (0, 1))
    x, expected = _reference(model)
    config = conifer.backends.get_backend(backend).auto_config()
    config.update(options, Precision="float", OutputDir=str(tmp_path))
    converted = conifer.converters.convert_from_onnx(model, config)
    converted.compile()
    np.testing.assert_array_equal(converted.decision_function(x).ravel(), expected)
