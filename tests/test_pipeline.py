"""
test_pipeline.py
----------------
Basic unit tests for the ML pipeline components.
Run with: python -m pytest tests/ -v
"""

import sys
import os
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_data():
    X, y = make_classification(
        n_samples=200, n_features=13, n_informative=8,
        random_state=42, n_classes=2
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    split = 160
    return X_scaled[:split], X_scaled[split:], y[:split], y[split:]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLogisticRegression:
    def test_train_and_predict(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        model = LogisticRegression(max_iter=200, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)

    def test_accuracy_above_threshold(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        model = LogisticRegression(max_iter=200, random_state=42)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        assert acc > 0.60, f"Accuracy too low: {acc:.3f}"

    def test_predict_proba_shape(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        model = LogisticRegression(max_iter=200, random_state=42)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        assert proba.shape == (len(X_test), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_predictions_binary(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        model = LogisticRegression(max_iter=200, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert set(preds).issubset({0, 1})


class TestDecisionTree:
    def test_train_and_predict(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)

    def test_depth_respected(self, sample_data):
        X_train, _, y_train, _ = sample_data
        model = DecisionTreeClassifier(max_depth=3, random_state=42)
        model.fit(X_train, y_train)
        assert model.get_depth() <= 3

    def test_accuracy_above_threshold(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        assert acc > 0.60

    def test_feature_importances_sum_to_one(self, sample_data):
        X_train, _, y_train, _ = sample_data
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        assert abs(model.feature_importances_.sum() - 1.0) < 1e-6


class TestRandomForest:
    def test_train_and_predict(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)

    def test_accuracy_above_threshold(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        assert acc > 0.65

    def test_number_of_estimators(self, sample_data):
        X_train, _, y_train, _ = sample_data
        model = RandomForestClassifier(n_estimators=25, random_state=42)
        model.fit(X_train, y_train)
        assert len(model.estimators_) == 25

    def test_feature_importances_shape(self, sample_data):
        X_train, _, y_train, _ = sample_data
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(X_train, y_train)
        assert len(model.feature_importances_) == X_train.shape[1]


class TestDataPreprocessing:
    def test_scaler_zero_mean(self):
        X = np.random.randn(100, 5) * 10 + 50
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-6)

    def test_scaler_unit_variance(self):
        X = np.random.randn(100, 5) * 10 + 50
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        assert np.allclose(X_scaled.std(axis=0), 1, atol=1e-6)

    def test_no_nan_after_scaling(self):
        X = np.random.randn(50, 13)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        assert not np.isnan(X_scaled).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
