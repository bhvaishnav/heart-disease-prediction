"""
main.py
-------
Full pipeline entry point:
  1. Generate / load dataset
  2. Preprocess & split
  3. Train all three models
  4. Evaluate & visualize
  5. Save models

Run: python main.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR    = "data"
MODEL_DIR   = "models"
FIGURES_DIR = "reports/figures"

for d in [DATA_DIR, MODEL_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1 — Generate synthetic heart disease dataset
#          (mirrors the UCI Heart Disease feature space)
# ---------------------------------------------------------------------------

def generate_dataset(n_samples: int = 303, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset that approximates the UCI Heart Disease dataset.
    In a real project, replace this with:
        df = pd.read_csv('data/heart.csv')
    """
    np.random.seed(seed)
    X, y = make_classification(
        n_samples=n_samples,
        n_features=13,
        n_informative=8,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        weights=[0.46, 0.54],
        random_state=seed,
        flip_y=0.05
    )

    columns = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
        'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
    ]

    df = pd.DataFrame(X, columns=columns)
    df['target'] = y

    # Scale to realistic ranges
    df['age']      = (df['age'] * 10 + 55).clip(29, 77).round(0).astype(int)
    df['trestbps'] = (df['trestbps'] * 15 + 132).clip(94, 200).round(0).astype(int)
    df['chol']     = (df['chol'] * 50 + 246).clip(126, 564).round(0).astype(int)
    df['thalach']  = (df['thalach'] * 23 + 150).clip(71, 202).round(0).astype(int)
    df['oldpeak']  = (df['oldpeak'] * 0.8 + 1.0).clip(0, 6.2).round(1)
    df['sex']      = (df['sex'] > 0).astype(int)
    df['fbs']      = (df['fbs']  > 0.5).astype(int)
    df['exang']    = (df['exang'] > 0.3).astype(int)
    df['cp']       = df['cp'].apply(lambda v: int(abs(v) % 4))
    df['restecg']  = df['restecg'].apply(lambda v: int(abs(v) % 3))
    df['slope']    = df['slope'].apply(lambda v: int(abs(v) % 3))
    df['ca']       = df['ca'].apply(lambda v: int(abs(v) % 4))
    df['thal']     = df['thal'].apply(lambda v: int(abs(v) % 3) + 1)

    path = os.path.join(DATA_DIR, "heart.csv")
    df.to_csv(path, index=False)
    print(f"[DATA] Dataset saved → {path}  ({len(df)} rows, {df.shape[1]} columns)")
    return df


# ---------------------------------------------------------------------------
# Step 2 — Preprocessing
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    df = df.drop_duplicates()

    # Feature engineering
    df['age_group']  = pd.cut(df['age'], bins=[0,40,55,65,100], labels=[0,1,2,3]).astype(int)
    df['high_chol']  = (df['chol'] > 240).astype(int)
    df['hr_reserve'] = df['thalach'] - df['age']

    X = df.drop(columns=['target'])
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"[PREP] Train: {len(X_train)} | Test: {len(X_test)} | Features: {X.shape[1]}")
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    return X_train_sc, X_test_sc, y_train.values, y_test.values, list(X.columns)


# ---------------------------------------------------------------------------
# Step 3 — Train
# ---------------------------------------------------------------------------

def train_all(X_train, y_train) -> dict:
    models = {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=200, random_state=42),
        "decision_tree":       DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42),
        "random_forest":       RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
    }
    for name, m in models.items():
        m.fit(X_train, y_train)
        joblib.dump(m, os.path.join(MODEL_DIR, f"{name}.pkl"))
        print(f"[TRAIN] {name:30s} ✓  saved to models/")
    return models


# ---------------------------------------------------------------------------
# Step 4 — Evaluate
# ---------------------------------------------------------------------------

def evaluate_all(models: dict, X_test, y_test) -> list:
    results = []
    for name, m in models.items():
        y_pred = m.predict(X_test)
        y_prob = m.predict_proba(X_test)[:, 1] if hasattr(m, "predict_proba") else None
        r = {
            "name":      name.replace("_", " ").title(),
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall":    recall_score(y_test, y_pred, zero_division=0),
            "f1":        f1_score(y_test, y_pred, zero_division=0),
            "auc":       roc_auc_score(y_test, y_prob) if y_prob is not None else None,
            "cm":        confusion_matrix(y_test, y_pred),
            "y_pred":    y_pred,
            "y_prob":    y_prob,
        }
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# Step 5 — Visualizations
# ---------------------------------------------------------------------------

def plot_confusion_matrices(models: dict, X_test, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cmap = sns.color_palette("Blues", as_cmap=True)

    for ax, (name, m) in zip(axes, models.items()):
        y_pred = m.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=["No Disease","Disease"],
                    yticklabels=["No Disease","Disease"],
                    linewidths=0.5, annot_kws={"size":13,"weight":"bold"})
        acc = accuracy_score(y_test, y_pred)
        ax.set_title(f"{name.replace('_',' ').title()}\nAccuracy: {acc:.1%}",
                     fontsize=11, fontweight='bold')
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)

    plt.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Confusion matrices → {path}")


def plot_roc_curves(models: dict, X_test, y_test):
    COLORS = {"logistic_regression": "#378ADD",
              "decision_tree":       "#1D9E75",
              "random_forest":       "#D85A30"}
    LINES  = {"logistic_regression": "-",
              "decision_tree":       "--",
              "random_forest":       "-."}

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, m in models.items():
        if not hasattr(m, "predict_proba"):
            continue
        y_prob = m.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        label = f"{name.replace('_',' ').title()} (AUC = {auc:.3f})"
        ax.plot(fpr, tpr, color=COLORS[name], linestyle=LINES[name],
                linewidth=2.2, label=label)

    ax.plot([0,1],[0,1],'k--', linewidth=1, label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=13, fontweight='bold')
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0,1]); ax.set_ylim([0,1.05])
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] ROC curves       → {path}")


def plot_feature_importance(rf_model, feature_names: list):
    imps = rf_model.feature_importances_
    idx  = np.argsort(imps)
    names = [feature_names[i] for i in idx]
    vals  = imps[idx]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.Blues(np.linspace(0.35, 0.85, len(vals)))
    ax.barh(range(len(vals)), vals, color=colors, edgecolor='none')
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for i, v in enumerate(vals):
        ax.text(v + 0.001, i, f"{v:.3f}", va='center', fontsize=9, color='#444')
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Feature importance → {path}")


def print_summary(results: list):
    print("\n" + "="*70)
    print(f"  {'Model':<30} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'AUC':>7}")
    print("="*70)
    for r in results:
        auc = f"{r['auc']:.4f}" if r['auc'] else "  N/A "
        print(f"  {r['name']:<30} {r['accuracy']:>7.4f} {r['precision']:>7.4f} "
              f"{r['recall']:>7.4f} {r['f1']:>7.4f} {auc:>7}")
    print("="*70)
    best = max(results, key=lambda x: x['auc'] or 0)
    print(f"\n  Best model: {best['name']}  (AUC = {best['auc']:.4f})\n")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  Heart Disease Prediction — ML Pipeline")
    print("="*60)

    # 1. Data
    df = generate_dataset()

    # 2. Preprocess
    X_train, X_test, y_train, y_test, feat_names = preprocess(df)

    # 3. Train
    print("\n[STEP 3] Training models...")
    models = train_all(X_train, y_train)

    # 4. Evaluate
    print("\n[STEP 4] Evaluating models...")
    results = evaluate_all(models, X_test, y_test)
    print_summary(results)

    # 5. Visualize
    print("[STEP 5] Generating visualizations...")
    plot_confusion_matrices(models, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)
    plot_feature_importance(models["random_forest"], feat_names)

    print("\n[DONE] All outputs saved.")
    print(f"  Models   → {MODEL_DIR}/")
    print(f"  Figures  → {FIGURES_DIR}/\n")
