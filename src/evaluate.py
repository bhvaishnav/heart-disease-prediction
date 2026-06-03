"""
evaluate.py
-----------
Compute metrics, plot confusion matrices, and ROC curves for all models.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report
)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(model, X_test, y_test, model_name: str = "model") -> dict:
    """
    Compute classification metrics for a trained model.
    Returns a dictionary of all key metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    metrics = {
        "model": model_name,
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "auc_roc":   round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
        "y_pred":    y_pred,
        "y_prob":    y_prob,
    }

    print(f"\n{'='*50}")
    print(f"  Results — {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1 Score  : {metrics['f1_score']:.4f}")
    if metrics['auc_roc']:
        print(f"  AUC-ROC   : {metrics['auc_roc']:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

    return metrics


# ---------------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    model, X_test, y_test,
    model_name: str = "model",
    save_dir: str = "../reports/figures"
):
    """
    Plot and save a styled confusion matrix heatmap.
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"}
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight='bold', pad=12)

    # Annotate TN, FP, FN, TP
    labels = [['TN', 'FP'], ['FN', 'TP']]
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.75, labels[i][j],
                    ha='center', va='center', fontsize=9,
                    color='gray', style='italic')

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Confusion matrix saved to {path}")
    return path


# ---------------------------------------------------------------------------
# ROC Curves
# ---------------------------------------------------------------------------

def plot_roc_curves(
    models_dict: dict,
    X_test, y_test,
    save_dir: str = "../reports/figures"
):
    """
    Plot ROC curves for multiple models on the same axes.
    models_dict: {model_name: fitted_model}
    """
    COLORS = {
        "logistic_regression": "#378ADD",
        "decision_tree":       "#1D9E75",
        "random_forest":       "#D85A30"
    }
    LINESTYLES = {
        "logistic_regression": "-",
        "decision_tree":       "--",
        "random_forest":       "-."
    }

    fig, ax = plt.subplots(figsize=(7, 6))

    for name, model in models_dict.items():
        if not hasattr(model, "predict_proba"):
            continue
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        display_name = name.replace("_", " ").title()
        ax.plot(
            fpr, tpr,
            color=COLORS.get(name, "#888"),
            linestyle=LINESTYLES.get(name, "-"),
            linewidth=2.2,
            label=f"{display_name} (AUC = {auc:.3f})"
        )

    # Diagonal baseline
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label="Random baseline (AUC = 0.500)")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "roc_curve_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] ROC curve comparison saved to {path}")
    return path


# ---------------------------------------------------------------------------
# Feature Importance
# ---------------------------------------------------------------------------

def plot_feature_importance(
    model,
    feature_names: list,
    model_name: str = "Random Forest",
    top_n: int = 13,
    save_dir: str = "../reports/figures"
):
    """
    Plot horizontal bar chart of feature importances (tree-based models).
    """
    if not hasattr(model, "feature_importances_"):
        print(f"[WARN] {model_name} does not have feature_importances_. Skipping.")
        return None

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    names = [feature_names[i] for i in indices]
    values = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.85, len(values)))[::-1]
    bars = ax.barh(range(len(values)), values[::-1], color=colors[::-1], edgecolor='none')

    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(names[::-1], fontsize=11)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Feature Importance — {model_name}", fontsize=13, fontweight='bold', pad=12)
    ax.grid(axis='x', alpha=0.3)

    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=9, color='#444')

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[PLOT] Feature importance saved to {path}")
    return path


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def evaluate_all(models_dict: dict, X_test, y_test, feature_names: list) -> list:
    """
    Run full evaluation on all models:
    - Print metrics
    - Save confusion matrices
    - Save ROC curve comparison
    - Save feature importance for RF
    Returns list of metric dicts.
    """
    all_metrics = []

    for name, model in models_dict.items():
        display = name.replace("_", " ").title()
        m = compute_metrics(model, X_test, y_test, display)
        all_metrics.append(m)
        plot_confusion_matrix(model, X_test, y_test, display)

    plot_roc_curves(models_dict, X_test, y_test)

    if "random_forest" in models_dict:
        plot_feature_importance(
            models_dict["random_forest"],
            feature_names,
            model_name="Random Forest"
        )

    # Summary table
    print("\n" + "="*65)
    print(f"  {'Model':<30} {'Acc':>8} {'F1':>8} {'AUC':>8}")
    print("="*65)
    for m in all_metrics:
        auc = f"{m['auc_roc']:.4f}" if m['auc_roc'] else "  N/A "
        print(f"  {m['model']:<30} {m['accuracy']:>8.4f} {m['f1_score']:>8.4f} {auc:>8}")
    print("="*65)

    return all_metrics


if __name__ == "__main__":
    print("[INFO] Run main.py or train.py to trigger evaluation.")
