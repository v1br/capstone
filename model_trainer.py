"""
=====================================================================
MODULE 3 (REBUILT): SPECIALIST ENSEMBLE MODEL TRAINER
=====================================================================
Instead of one model trying to classify 7 classes, we train 6
SPECIALIST binary models — each one answers a single question:
  "Does this image contain [METHOD] steganography? Yes or No?"

Then a VOTING COMBINER collects all 6 verdicts and decides:
  • Which method was used (if any)
  • How confident the ensemble is overall

Architecture:
  rf_lsb     : clean vs LSB
  rf_lsb2    : clean vs 2-bit LSB
  rf_dct     : clean vs DCT
  rf_spread  : clean vs Spread Spectrum
  rf_palette : clean vs Palette
  rf_pvd     : clean vs PVD

  VotingCombiner → aggregates all 6 specialist outputs
=====================================================================
"""

import os
import time
import pickle
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_score, recall_score, f1_score
)

from feature_extractor import extract_features_from_folder

warnings.filterwarnings("ignore")


# ── constants ─────────────────────────────────────────────────────────

STEGO_METHODS = ["lsb", "lsb2", "dct", "spread", "palette", "pvd"]
DATASET_DIR   = "dataset"
MODELS_DIR    = "models"
RESULTS_DIR   = "results"


# ── data loading ──────────────────────────────────────────────────────

def load_clean_features(verbose: bool = True) -> np.ndarray:
    """Load features for all CLEAN images (shared negative class)."""
    folder = os.path.join(DATASET_DIR, "clean")
    if verbose:
        print("  Loading clean image features …")
    X_clean, _ = extract_features_from_folder(folder, label=0, verbose=verbose)
    return X_clean


def load_stego_features(method: str, verbose: bool = True) -> np.ndarray:
    """Load features for one specific stego method (positive class)."""
    folder = os.path.join(DATASET_DIR, method)
    if verbose:
        print(f"  Loading [{method}] stego features …")
    X_stego, _ = extract_features_from_folder(folder, label=1, verbose=verbose)
    return X_stego


# ── specialist trainer ────────────────────────────────────────────────

def train_specialist(method: str, X_clean: np.ndarray, verbose: bool = True) -> dict:
    """
    Train one binary Random Forest specialist:
      Label 0 = clean image
      Label 1 = image with [method] steganography
    """
    X_stego = load_stego_features(method, verbose=verbose)

    X = np.vstack([X_clean, X_stego])
    y = np.array([0] * len(X_clean) + [1] * len(X_stego))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y,
    )

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)
    cm   = confusion_matrix(y_test, y_pred)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X_scaled, y, cv=cv, scoring="accuracy", n_jobs=-1)

    metrics = {
        "accuracy":  acc,
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "auc":       auc,
        "cv_mean":   cv_scores.mean(),
        "cv_std":    cv_scores.std(),
        "cm":        cm,
        "y_test":    y_test,
        "y_prob":    y_prob,
    }

    if verbose:
        print(f"\n  ── {method.upper()} specialist ──────────────────────────")
        print(f"     Accuracy  : {acc  * 100:.2f}%")
        print(f"     Precision : {prec * 100:.2f}%")
        print(f"     Recall    : {rec  * 100:.2f}%")
        print(f"     F1 Score  : {f1   * 100:.2f}%")
        print(f"     AUC-ROC   : {auc:.4f}")
        print(f"     CV Acc    : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    return {"method": method, "model": rf, "scaler": scaler, "metrics": metrics}


# ── train all specialists ─────────────────────────────────────────────

def train_all_specialists(verbose: bool = True) -> dict:
    """Train all 6 specialist models and save them to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n  Loading shared clean image features …")
    X_clean = load_clean_features(verbose=verbose)

    specialists = {}
    t_start = time.time()

    for method in STEGO_METHODS:
        print(f"\n  ══ Training specialist: {method.upper()} ══")
        spec = train_specialist(method, X_clean, verbose=verbose)
        specialists[method] = spec

    model_path = os.path.join(MODELS_DIR, "ensemble_steganalysis.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"specialists": specialists, "stego_methods": STEGO_METHODS}, f)

    elapsed = time.time() - t_start
    print(f"\n  ✓ All specialists trained in {elapsed:.1f}s")
    print(f"  ✓ Ensemble saved → {model_path}\n")
    return specialists


# ── plots ─────────────────────────────────────────────────────────────

def plot_specialist_comparison(specialists: dict):
    """Bar chart comparing all metrics across all specialists."""
    methods = list(specialists.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1", "auc"]
    colours     = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    fig, ax = plt.subplots(figsize=(13, 6))
    x     = np.arange(len(methods))
    width = 0.15

    for i, (metric, colour) in enumerate(zip(metric_keys, colours)):
        vals = [specialists[m]["metrics"][metric] * 100 for m in methods]
        ax.bar(x + i * width, vals, width, label=metric.capitalize(),
               color=colour, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels([m.upper() for m in methods], fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_title("Specialist Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.axhline(100, color="gray", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "specialist_comparison.png"), dpi=150)
    plt.close()
    print("  ✓ Saved specialist_comparison.png")


def plot_all_confusion_matrices(specialists: dict):
    """Grid of confusion matrices, one per specialist."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()

    for ax, (method, spec) in zip(axes, specialists.items()):
        cm = spec["metrics"]["cm"]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Clean", method.upper()],
            yticklabels=["Clean", method.upper()],
            ax=ax, cbar=False,
        )
        acc = spec["metrics"]["accuracy"] * 100
        ax.set_title(f"{method.upper()}  ({acc:.1f}% acc)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("Actual", fontsize=9)

    fig.suptitle("Confusion Matrices — All Specialist Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "all_confusion_matrices.png"), dpi=150)
    plt.close()
    print("  ✓ Saved all_confusion_matrices.png")


def plot_roc_curves(specialists: dict):
    """All ROC curves overlaid on one plot."""
    fig, ax = plt.subplots(figsize=(8, 7))
    colours = plt.cm.tab10(np.linspace(0, 0.8, len(specialists)))

    for (method, spec), colour in zip(specialists.items(), colours):
        fpr, tpr, _ = roc_curve(spec["metrics"]["y_test"], spec["metrics"]["y_prob"])
        auc = spec["metrics"]["auc"]
        ax.plot(fpr, tpr, label=f"{method.upper()} (AUC={auc:.3f})",
                color=colour, linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random baseline")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Specialist Models", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"), dpi=150)
    plt.close()
    print("  ✓ Saved roc_curves.png")


def plot_cv_comparison(specialists: dict):
    """Bar chart of CV accuracy per specialist with error bars."""
    methods = [m.upper() for m in specialists.keys()]
    means   = [specialists[m]["metrics"]["cv_mean"] * 100 for m in specialists.keys()]
    stds    = [specialists[m]["metrics"]["cv_std"]  * 100 for m in specialists.keys()]

    fig, ax = plt.subplots(figsize=(9, 5))
    colours = plt.cm.RdYlGn(np.array(means) / 100)
    bars    = ax.bar(methods, means, color=colours, edgecolor="black", linewidth=0.7)
    ax.errorbar(methods, means, yerr=stds, fmt="none", color="black", capsize=5, linewidth=1.5)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + std + 1,
                f"{mean:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylim(0, 115)
    ax.set_ylabel("CV Accuracy (%)", fontsize=12)
    ax.set_title("5-Fold Cross-Validation Accuracy — All Specialists",
                 fontsize=13, fontweight="bold")
    ax.axhline(50, color="red", linestyle="--", linewidth=1, label="Random baseline (50%)")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "cv_comparison.png"), dpi=150)
    plt.close()
    print("  ✓ Saved cv_comparison.png")


def plot_feature_importance_grid(specialists: dict):
    """Top-10 feature importances for each specialist."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for ax, (method, spec) in zip(axes, specialists.items()):
        imp     = spec["model"].feature_importances_
        top_idx = np.argsort(imp)[::-1][:10]
        ax.barh(range(10), imp[top_idx][::-1], color="steelblue")
        ax.set_yticks(range(10))
        ax.set_yticklabels([f"F{i}" for i in top_idx[::-1]], fontsize=8)
        ax.set_title(f"{method.upper()} — Top 10 Features", fontsize=10, fontweight="bold")
        ax.set_xlabel("Importance", fontsize=8)

    fig.suptitle("Feature Importances per Specialist", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "feature_importance_grid.png"), dpi=150)
    plt.close()
    print("  ✓ Saved feature_importance_grid.png")


def generate_summary_report(specialists: dict):
    """Write a detailed text performance report."""
    path = os.path.join(RESULTS_DIR, "ensemble_performance_report.txt")
    accs, f1s, aucs = [], [], []

    with open(path, "w") as f:
        f.write("=" * 65 + "\n")
        f.write("  SPECIALIST ENSEMBLE STEGANALYSIS — PERFORMANCE REPORT\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"  {'Method':<12} {'Accuracy':>10} {'Precision':>10} "
                f"{'Recall':>8} {'F1':>8} {'AUC':>8} {'CV Acc':>10}\n")
        f.write("  " + "-" * 63 + "\n")

        for method in STEGO_METHODS:
            m = specialists[method]["metrics"]
            f.write(f"  {method.upper():<12} "
                    f"{m['accuracy']*100:>9.2f}% "
                    f"{m['precision']*100:>9.2f}% "
                    f"{m['recall']*100:>7.2f}% "
                    f"{m['f1']*100:>7.2f}% "
                    f"{m['auc']:>8.4f} "
                    f"{m['cv_mean']*100:>9.2f}%\n")
            accs.append(m["accuracy"])
            f1s.append(m["f1"])
            aucs.append(m["auc"])

        f.write("  " + "-" * 63 + "\n")
        f.write(f"  {'MEAN':<12} "
                f"{np.mean(accs)*100:>9.2f}% "
                f"{'':>10} {'':>8} "
                f"{np.mean(f1s)*100:>7.2f}% "
                f"{np.mean(aucs):>8.4f}\n")
        f.write("\n" + "=" * 65 + "\n")

    print(f"  ✓ Ensemble report saved → {path}")
    return path


# ── entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  STEP 2 — TRAINING SPECIALIST ENSEMBLE")
    print("=" * 65)

    specialists = train_all_specialists()

    print("\n  Generating plots …")
    plot_specialist_comparison(specialists)
    plot_all_confusion_matrices(specialists)
    plot_roc_curves(specialists)
    plot_cv_comparison(specialists)
    plot_feature_importance_grid(specialists)
    generate_summary_report(specialists)

    accs = [specialists[m]["metrics"]["accuracy"] for m in STEGO_METHODS]
    aucs = [specialists[m]["metrics"]["auc"]      for m in STEGO_METHODS]
    print(f"\n  ══ FINAL SUMMARY ══")
    print(f"  Mean Accuracy : {np.mean(accs)*100:.2f}%")
    print(f"  Mean AUC-ROC  : {np.mean(aucs):.4f}")
    print(f"  Best  : {max(STEGO_METHODS, key=lambda m: specialists[m]['metrics']['accuracy']).upper()}")
    print(f"  Worst : {min(STEGO_METHODS, key=lambda m: specialists[m]['metrics']['accuracy']).upper()}")
