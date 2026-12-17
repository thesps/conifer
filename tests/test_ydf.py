"""Test conifer import of ydf models."""

import dataclasses

import conifer
import pytest
import numpy as np
import ydf
from sklearn.datasets import load_iris, load_diabetes
from sklearn.datasets import make_hastie_10_2


@dataclasses.dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    X_test: np.ndarray
    kind: str


@pytest.fixture(params=["hastie", "iris", "diabetes"])
def toy_dataset(request) -> Dataset:
    """Buids a toy dataset."""

    if request.param == "hastie":
        X, y = make_hastie_10_2(random_state=0, n_samples=4000)
        return Dataset(X[:2000], y[:2000] == 1, X[2000:], "classification")

    elif request.param == "iris":
        iris = load_iris()
        return Dataset(iris.data, iris.target, iris.data, "classification")
    
    elif request.param == "diabetes":
        diabetes = load_diabetes()
        return Dataset(diabetes.data, diabetes.target, diabetes.data, "regression")
    
    else:
        raise ValueError("Unknown dataset")


@pytest.fixture(params=[("exact", "GradientBoostedTreesLearner", ydf.Task.CLASSIFICATION),
                        ("oblique", "GradientBoostedTreesLearner", ydf.Task.CLASSIFICATION),
                        ("exact", "GradientBoostedTreesLearner", ydf.Task.REGRESSION),
                        ("oblique", "GradientBoostedTreesLearner", ydf.Task.REGRESSION),
                        ("exact", "IsolationForestLearner", ydf.Task.ANOMALY_DETECTION)])
def toy_ydf_model(toy_dataset, request) -> ydf.GenericModel:
    """Trains a YDF model on a toy dataset."""

    # skip the combinations of regression dataset with [classification|anomaly detection] model
    if toy_dataset.kind == "regression" and request.param[2] == ydf.Task.CLASSIFICATION:
        pytest.skip("Skipping classification task on regression dataset")
    # skip classification dataset with regression model
    if toy_dataset.kind == "classification" and request.param[2] == ydf.Task.REGRESSION:
        pytest.skip("Skipping regression task on classification dataset")
    if toy_dataset.kind == "regression" and request.param[2] == ydf.Task.ANOMALY_DETECTION:
        pytest.skip("Skipping anomaly detection task on regression dataset")

    if request.param[0] == "exact":
        extra_kwargs = {}
    elif request.param[0] == "oblique":
        extra_kwargs = {"split_axis": "SPARSE_OBLIQUE","sparse_oblique_weights": "CONTINUOUS"}
    else:
        assert False

    # See https://ydf.readthedocs.io/en/latest/py_api/GradientBoostedTreesLearner/
    if request.param[1] == "GradientBoostedTreesLearner":
        Learner = ydf.GradientBoostedTreesLearner
        learner_kwargs = {"apply_link_function" : False}
    elif request.param[1] == "IsolationForestLearner":
        Learner = ydf.IsolationForestLearner
        learner_kwargs = {}
    else:
        assert False

    learner = Learner(
        label="y",
        num_trees=5,
        max_depth=6,
        task=request.param[2],
        **learner_kwargs,
        **extra_kwargs,
    )
    model = learner.train({"x": toy_dataset.X, "y": toy_dataset.y})
    return model

def conifer_leaf_index(conifer_model, X) -> np.ndarray:
    """Index of the leaf reached in each tree, with the ordering of ydf's predict_leaves.

    conifer gives the index of the leaf among all nodes of the tree, while ydf counts only the leaves.
    Both visit the nodes depth first with the negative child before the positive one.
    """
    n_classes = len(conifer_model.trees[0])
    # conifer shape is (batch, class, tree) with dimensions of size 1 squeezed, ydf is (batch, tree * class)
    nodes = conifer_model.decision_function(X, return_leaf=True).astype(int)
    nodes = nodes.reshape(len(X), n_classes, -1).transpose(0, 2, 1).reshape(len(X), -1)
    trees = [tree for trees_class in conifer_model.trees for tree in trees_class]
    leaves = [(np.cumsum(np.array(tree.feature) == -2) - 1)[nodes[:, i]] for i, tree in enumerate(trees)]
    return np.stack(leaves, axis=1)


def test_toy_model(toy_dataset, toy_ydf_model):
    X = toy_dataset.X_test
    conifer_model = conifer.converters.convert_from_ydf(toy_ydf_model)

    # Get leaf index predictions. ydf requires the label column here, but its values are not used
    ydf_leaf = toy_ydf_model.predict_leaves({"x": X, "y": np.full(len(X), toy_dataset.y[0])})
    conifer_leaf = conifer_leaf_index(conifer_model, X)
    assert conifer_leaf.shape == ydf_leaf.shape

    # Get numerical predictions
    conifer_pred = np.squeeze(conifer_model.decision_function(X))
    if isinstance(toy_ydf_model, ydf.IsolationForestModel):
        conifer_pred = 2**conifer_pred
    ydf_pred = np.squeeze(toy_ydf_model.predict({"x": X}))

    # First test the fraction of mismatched leaves. Some are tolerated since examples very close to a
    # threshold can be split differently due to the different floating point arithmetic of ydf and conifer
    mismatches = conifer_leaf != ydf_leaf
    assert np.mean(mismatches) < 1e-3, f"Mismatched leaf reached in {np.sum(mismatches)} of {mismatches.size} cases"

    # Second test the numerical predictions for the examples where the same leaves were reached
    same_leaf = ~np.any(mismatches, axis=1)
    np.testing.assert_allclose(conifer_pred[same_leaf], ydf_pred[same_leaf], atol=1e-3, rtol=1e-3)


@pytest.fixture(scope="module")
def oblique_model_and_data():
    """Trains a ydf model with oblique splits, returned with test data not used in the training."""
    X, y = make_hastie_10_2(random_state=0, n_samples=2200)
    model = ydf.GradientBoostedTreesLearner(
        label="y",
        num_trees=5,
        max_depth=4,
        apply_link_function=False,
        split_axis="SPARSE_OBLIQUE",
        sparse_oblique_weights="CONTINUOUS",
    ).train({"x": X[:2000], "y": y[:2000] == 1})
    return model, X[2000:]


def oblique_backend_config(backend, output_dir):
    cfg = conifer.backends.get_backend(backend).auto_config()
    cfg["OutputDir"] = str(output_dir)
    cfg["Precision"] = "double" if backend == "cpp" else "ap_fixed<40,16,AP_RND_CONV,AP_SAT>"
    return cfg


# ydf is the only converter providing oblique splits, so test the support of the backends here
@pytest.mark.parametrize("backend", ["python", "cpp", "xilinxhls"])
def test_oblique_supported_backends(oblique_model_and_data, backend, tmp_path):
    ydf_model, X = oblique_model_and_data
    if backend == "python":
        conifer_model = conifer.converters.convert_from_ydf(ydf_model)
    else:
        conifer_model = conifer.converters.convert_from_ydf(ydf_model, oblique_backend_config(backend, tmp_path))
        conifer_model.compile()
    assert conifer_model.config.backend == backend
    assert conifer_model.is_oblique()

    conifer_pred = np.squeeze(conifer_model.decision_function(X))
    ydf_pred = np.squeeze(ydf_model.predict({"x": X}))
    np.testing.assert_allclose(conifer_pred, ydf_pred, atol=1e-3, rtol=1e-3)


def test_oblique_unsupported_vhdl(oblique_model_and_data, tmp_path):
    ydf_model, _ = oblique_model_and_data
    with pytest.raises(AssertionError, match="Oblique splits are not supported by the VHDL backend"):
        conifer.converters.convert_from_ydf(ydf_model, oblique_backend_config("vhdl", tmp_path))


def test_four_nodes_model():
    # Train a model on y = x1 AND x2. The repeated (1, 0) example makes x2 the best root split, without it
    # x1 and x2 are equally good and the choice depends on the random seed and platform
    dataset = {
        "x1": np.array([0, 0, 1, 1, 1]),
        "x2": np.array([0, 1, 0, 1, 0]),
        "y": np.array([0, 0, 0, 1, 0]),
    }
    model = ydf.GradientBoostedTreesLearner(
        label="y",
        num_trees=1,
        max_depth=4,
        apply_link_function=False,
        min_examples=1,
        validation_ratio=0.0,  # train on all of the examples, independent of the random seed
    ).train(dataset)

    # Check the model structure.
    root = model.get_tree(0).root
    feature_names = [model.data_spec().columns[node.condition.attribute].name for node in (root, root.pos_child)]
    assert feature_names == ["x2", "x1"]
    assert root.condition.threshold == 0.5
    assert root.pos_child.condition.threshold == 0.5
    leaves = [root.neg_child, root.pos_child.neg_child, root.pos_child.pos_child]
    assert all(leaf.is_leaf for leaf in leaves)
    np.testing.assert_allclose([leaf.value.value for leaf in leaves], [-0.125, -0.125, 0.5], rtol=1e-6)
    np.testing.assert_allclose(model.initial_predictions(), [np.log(0.2 / 0.8)], rtol=1e-6)

    # Injest the model in Conifer.
    conifer_model_dict = conifer.converters.ydf.convert(model)

    # Check the Conifer model. The values should be exactly those of the ydf model
    assert conifer_model_dict == {
        "max_depth": 2,
        "n_trees": 1,
        "n_classes": 2,
        "n_features": 2,
        "init_predict": model.initial_predictions().tolist(),
        "norm": 1,
        "library": "ydf",
        "splitting_convention": conifer.converters.splitting_conventions["ydf"],
        "trees": [
            [
                {
                    "feature": [1, -2, 0, -2, -2],
                    "weight": [[0, 1], [0, 0], [1, 0], [0, 0], [0, 0]],
                    "threshold": [0.5, -2.0, 0.5, -2.0, -2.0],
                    "children_left": [1, -1, 3, -1, -1],
                    "children_right": [2, -1, 4, -1, -1],
                    "value": [
                        0,
                        root.neg_child.value.value,
                        0,
                        root.pos_child.neg_child.value.value,
                        root.pos_child.pos_child.value.value,
                    ],
                }
            ]
        ],
    }

    # injest the model again into conifer for inference
    conifer_model = conifer.converters.convert_from_ydf(model)

    # create a test dataset including some examples on the threshold to check the splitting convention
    test_dataset = {
        "x1": np.array([0, 0, 1, 1, 0.5, 0, 0.5, 0.5, 1]),
        "x2": np.array([0, 1, 0, 1, 0.5, 0.5, 0, 1, 0.5]),
    }

    # perform inference with ydf and conifer
    ydf_pred = np.squeeze(model.predict(test_dataset))
    X = np.transpose(np.array([test_dataset["x1"], test_dataset["x2"]]))
    conifer_pred = np.squeeze(conifer_model.decision_function(X))

    # assert numerical closeness
    np.testing.assert_allclose(conifer_pred, ydf_pred, atol=1e-5, rtol=1e-5)
