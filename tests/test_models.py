import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.linear_model import LogisticRegression

from src.classification import ModelClassifier, train_and_evaluate
from src.clustering import ModelClusterer, find_optimal_k
from src.evaluation import ModelEvaluator, create_evaluation_report
from src.regression import ModelRegressor, train_and_evaluate_regression


@pytest.fixture
def classification_data():
    X, y = make_classification(
        n_samples=200, n_features=6, n_informative=4, random_state=0
    )
    return X[:150], y[:150], X[150:], y[150:]


@pytest.fixture
def regression_data():
    X, y = make_regression(n_samples=200, n_features=5, noise=5.0, random_state=0)
    return X[:150], y[:150], X[150:], y[150:]


@pytest.mark.parametrize(
    "model_type", ["logistic", "decision_tree", "random_forest", "svm", "knn"]
)
def test_classifiers_learn_signal(classification_data, model_type):
    X_train, y_train, X_test, y_test = classification_data
    clf = ModelClassifier(model_type)
    clf.train(X_train, y_train)

    assert clf.predict(X_test).shape == y_test.shape
    assert clf.predict_proba(X_test).shape == (len(X_test), 2)
    assert clf.score(X_test, y_test) > 0.7


def test_feature_importance_depends_on_model(classification_data):
    X_train, y_train, _, _ = classification_data
    forest = ModelClassifier("random_forest")
    forest.train(X_train, y_train)
    knn = ModelClassifier("knn")
    knn.train(X_train, y_train)

    assert forest.get_feature_importance().shape == (X_train.shape[1],)
    assert knn.get_feature_importance() is None


def test_train_and_evaluate(classification_data):
    result = train_and_evaluate("logistic", *classification_data)
    assert result["model_type"] == "logistic"
    assert 0.7 < result["accuracy"] <= 1.0
    assert len(result["predictions"]) == 50


@pytest.mark.parametrize(
    "model_type", ["linear", "ridge", "random_forest", "gradient_boosting"]
)
def test_regressors_learn_signal(regression_data, model_type):
    X_train, y_train, X_test, y_test = regression_data
    reg = ModelRegressor(model_type)
    reg.train(X_train, y_train)
    assert reg.score(X_test, y_test) > 0.7
    assert reg.get_coefficients() is not None


def test_train_and_evaluate_regression(regression_data):
    result = train_and_evaluate_regression("linear", *regression_data)
    assert result["r2_score"] > 0.95
    assert result["coefficients"].shape == (5,)


@pytest.fixture
def blobs():
    X, y = make_blobs(n_samples=150, centers=3, cluster_std=0.5, random_state=0)
    return X, y


@pytest.mark.parametrize("algorithm", ["kmeans", "hierarchical", "gmm"])
def test_clusterers_find_three_groups(blobs, algorithm):
    X, _ = blobs
    labels = ModelClusterer(algorithm, n_clusters=3).fit_predict(X)
    assert len(set(labels)) == 3


def test_cluster_centers_only_for_kmeans(blobs):
    X, _ = blobs
    kmeans = ModelClusterer("kmeans", n_clusters=3)
    kmeans.fit_predict(X)
    hierarchical = ModelClusterer("hierarchical", n_clusters=3)
    hierarchical.fit_predict(X)

    assert kmeans.get_cluster_centers().shape == (3, 2)
    assert hierarchical.get_cluster_centers() is None


@pytest.mark.parametrize("method", ["elbow", "silhouette"])
def test_find_optimal_k_recovers_true_clusters(blobs, method):
    X, _ = blobs
    result = find_optimal_k(X, max_k=8, method=method)
    assert result["k_range"] == list(range(2, 9))
    assert len(result["inertias"]) == 7
    assert result["recommended_k"] == 3


def test_find_optimal_k_rejects_unknown_method(blobs):
    with pytest.raises(ValueError):
        find_optimal_k(blobs[0], method="gap")


def test_classification_metrics():
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    metrics = ModelEvaluator.evaluate_classification(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert ModelEvaluator.confusion_matrix(y_true, y_pred).tolist() == [[2, 0], [1, 2]]


def test_regression_metrics():
    metrics = ModelEvaluator.evaluate_regression(
        np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0])
    )
    assert metrics["mse"] == pytest.approx(1 / 3)
    assert metrics["mae"] == pytest.approx(1 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(1 / 3))


def test_cross_validate(classification_data):
    X_train, y_train, _, _ = classification_data
    result = ModelEvaluator.cross_validate(
        LogisticRegression(max_iter=1000), X_train, y_train, cv=3
    )
    assert len(result["scores"]) == 3
    assert 0 <= result["mean"] <= 1


def test_create_evaluation_report():
    y = np.array([0, 1, 1, 0])
    clf_report = create_evaluation_report(y, y)
    reg_report = create_evaluation_report(
        y.astype(float), y.astype(float), task_type="regression"
    )

    assert clf_report["metrics"]["f1"] == 1.0
    assert "precision" in clf_report["classification_report"]
    assert reg_report["metrics"]["r2"] == 1.0
    assert reg_report["sample_size"] == 4
