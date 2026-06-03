"""
train.py
--------
Train Logistic Regression, Decision Tree, and Random Forest models.
Supports hyperparameter tuning via GridSearchCV.
"""

import os
import argparse
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score

from preprocess import run_preprocessing


# ---------------------------------------------------------------------------
# Model definitions with default hyperparameters
# ---------------------------------------------------------------------------

MODELS = {
    "logistic_regression": {
        "model": LogisticRegression(max_iter=200, random_state=42),
        "params": {
            "C": [0.01, 0.1, 1.0, 10.0],
            "solver": ["lbfgs", "liblinear"],
            "penalty": ["l2"]
        }
    },
    "decision_tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 3, 5],
            "criterion": ["gini", "entropy"]
        }
    },
    "random_forest": {
        "model": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 8, 10, None],
            "min_samples_split": [2, 5],
            "max_features": ["sqrt", "log2"]
        }
    }
}


def train_model(model, X_train, y_train, model_name: str = "model"):
    """Fit a model on training data and return it."""
    print(f"\n[TRAIN] Fitting {model_name}...")
    model.fit(X_train, y_train)
    print(f"[TRAIN] {model_name} training complete.")
    return model


def tune_hyperparameters(model_name: str, X_train, y_train, cv: int = 5):
    """
    Run GridSearchCV to find the best hyperparameters for a given model.
    Returns the best fitted estimator.
    """
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODELS.keys())}")

    config = MODELS[model_name]
    base_model = config["model"]
    param_grid = config["params"]

    print(f"\n[TUNE] GridSearchCV for {model_name} | cv={cv} folds...")
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    print(f"[TUNE] Best params: {grid_search.best_params_}")
    print(f"[TUNE] Best CV accuracy: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def cross_validate(model, X_train, y_train, cv: int = 5):
    """
    Evaluate model stability using k-fold cross-validation.
    Prints mean and std of accuracy across folds.
    """
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"[CV] {cv}-Fold CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


def save_model(model, model_name: str, save_dir: str = "../models"):
    """Serialize model to disk using joblib."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{model_name}.pkl")
    joblib.dump(model, path)
    print(f"[SAVE] Model saved to {path}")
    return path


def load_model(model_name: str, load_dir: str = "../models"):
    """Load a serialized model from disk."""
    path = os.path.join(load_dir, f"{model_name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model found at {path}")
    model = joblib.load(path)
    print(f"[LOAD] Model loaded from {path}")
    return model


def train_all_models(X_train, y_train, tune: bool = False, save: bool = True):
    """
    Train (and optionally tune) all three models.
    Returns a dict of {model_name: fitted_model}.
    """
    trained_models = {}

    for name in MODELS:
        if tune:
            model = tune_hyperparameters(name, X_train, y_train)
        else:
            model = train_model(MODELS[name]["model"], X_train, y_train, name)

        cross_validate(model, X_train, y_train)

        if save:
            save_model(model, name)

        trained_models[name] = model

    return trained_models


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ML models for heart disease prediction")
    parser.add_argument("--model", type=str, default="all",
                        choices=["logistic_regression", "decision_tree", "random_forest", "all"],
                        help="Which model to train")
    parser.add_argument("--data", type=str, default="../data/heart.csv",
                        help="Path to raw CSV dataset")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune", action="store_true",
                        help="Run GridSearchCV for hyperparameter tuning")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test, scaler = run_preprocessing(
        args.data, args.test_size, args.seed
    )

    if args.model == "all":
        train_all_models(X_train, y_train, tune=args.tune)
    else:
        cfg = MODELS[args.model]
        if args.tune:
            m = tune_hyperparameters(args.model, X_train, y_train)
        else:
            m = train_model(cfg["model"], X_train, y_train, args.model)
        cross_validate(m, X_train, y_train)
        save_model(m, args.model)
