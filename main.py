"""
=====================================================================
MAIN PIPELINE — Specialist Ensemble Steganalysis System
=====================================================================
Title: "Random Forest Model using Statistical Feature Extraction
        for Image Steganalysis in Digital Forensics"

Entry point for the full system. Run this file and follow prompts.

Workflow:
  Step 1 → Generate dataset            (dataset_generator.py)
  Step 2 → Train 6 specialist RF models (model_trainer.py)
  Step 3 → Predict on new images        (predictor.py)

Usage:
  python main.py          # interactive menu
  python main.py --all    # run full pipeline automatically
  python main.py --predict path/to/image.png
=====================================================================
"""

import os
import sys
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

BANNER = r"""
  ╔══════════════════════════════════════════════════════════╗
  ║       IMAGE STEGANALYSIS — DIGITAL FORENSICS TOOL       ║
  ║  Specialist Ensemble · Statistical Feature Extraction   ║
  ╚══════════════════════════════════════════════════════════╝

  6 specialist Random Forest models, each detecting one method:
    LSB · 2-bit LSB · DCT · Spread Spectrum · Palette · PVD
"""


# ── steps ─────────────────────────────────────────────────────────────

def step1_generate(n_images=200, image_size=128):
    from dataset_generator import generate_dataset
    print("\n  ── STEP 1: DATASET GENERATION ──────────────────────────\n")
    print(f"  Images per class : {n_images}")
    print(f"  Image size       : {image_size}×{image_size} px")
    print(f"  Total images     : {n_images * 7}\n")
    generate_dataset(n_images=n_images, image_size=image_size, output_dir="dataset")
    print("  ✓ Dataset generation complete.\n")


def step2_train():
    from model_trainer import (
        train_all_specialists,
        plot_specialist_comparison,
        plot_all_confusion_matrices,
        plot_roc_curves,
        plot_cv_comparison,
        plot_feature_importance_grid,
        generate_summary_report,
        STEGO_METHODS,
    )
    import numpy as np

    print("\n  ── STEP 2: TRAINING 6 SPECIALIST MODELS ────────────────\n")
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
    print(f"\n  ┌──────────────────────────────────────────┐")
    print(f"  │  Mean Accuracy (all specialists): {np.mean(accs)*100:5.2f}%  │")
    print(f"  │  Mean AUC-ROC  (all specialists): {np.mean(aucs):.4f}   │")
    print(f"  └──────────────────────────────────────────┘\n")
    return specialists


def step3_predict(image_path=None):
    from predictor import load_ensemble, predict_image, predict_folder
    print("\n  ── STEP 3: ENSEMBLE PREDICTION ─────────────────────────\n")
    ensemble = load_ensemble("models/ensemble_steganalysis.pkl")
    if image_path:
        predict_image(image_path, ensemble)
    else:
        folder = "images_to_test"
        os.makedirs(folder, exist_ok=True)
        if not os.listdir(folder):
            print(f"  Drop images into '{folder}/' then re-run Step 3.")
            print("  Or call:  python main.py --predict path/to/image.png\n")
        else:
            predict_folder(folder, ensemble)


def show_summary():
    plots = {
        "Specialist Comparison": "results/specialist_comparison.png",
        "ROC Curves":            "results/roc_curves.png",
        "Confusion Matrices":    "results/all_confusion_matrices.png",
        "CV Comparison":         "results/cv_comparison.png",
    }
    available = {k: v for k, v in plots.items() if os.path.exists(v)}
    if not available:
        print("  No result plots found. Run Step 2 first.\n")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    for ax, (title, path) in zip(axes, available.items()):
        ax.imshow(mpimg.imread(path))
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")
    for ax in axes[len(available):]:
        ax.set_visible(False)

    fig.suptitle("Ensemble Steganalysis — Results Summary",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = "results/summary_all_plots.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\n  ✓ Summary saved → {out}\n")


# ── interactive menu ──────────────────────────────────────────────────

def interactive_menu():
    print(BANNER)
    while True:
        print("  What would you like to do?")
        print("    [1]  Generate dataset")
        print("    [2]  Train all specialist models")
        print("    [3]  Predict on images in images_to_test/")
        print("    [4]  Run full pipeline  (Steps 1 → 2 → 3)")
        print("    [5]  Show results summary plot")
        print("    [q]  Quit\n")
        choice = input("  Enter choice: ").strip().lower()

        if   choice == "1": step1_generate()
        elif choice == "2": step2_train()
        elif choice == "3": step3_predict()
        elif choice == "4":
            t0 = time.time()
            step1_generate()
            step2_train()
            show_summary()
            print(f"  Full pipeline complete in {time.time()-t0:.0f}s\n")
        elif choice == "5": show_summary()
        elif choice in ("q","quit","exit"):
            print("\n  Goodbye!\n"); break
        else:
            print("  Invalid choice. Try again.\n")


# ── CLI ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Specialist Ensemble Steganalysis")
    p.add_argument("--all",     action="store_true", help="Run full pipeline")
    p.add_argument("--gen",     action="store_true", help="Generate dataset only")
    p.add_argument("--train",   action="store_true", help="Train models only")
    p.add_argument("--predict", type=str, metavar="IMAGE", help="Predict one image")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if   args.gen:     step1_generate()
    elif args.train:   step2_train()
    elif args.predict: step3_predict(image_path=args.predict)
    elif args.all:
        print(BANNER)
        t0 = time.time()
        step1_generate()
        step2_train()
        show_summary()
        print(f"  ✓ Full pipeline complete in {time.time()-t0:.0f}s\n")
    else:
        interactive_menu()
