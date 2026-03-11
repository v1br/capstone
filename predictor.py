"""
=====================================================================
MODULE 4 (REBUILT): ENSEMBLE PREDICTOR WITH VOTING COMBINER
=====================================================================
Loads all 6 specialist models and runs them on a new image.

Voting logic:
  1. Each specialist scores the image: P(stego) ∈ [0, 1]
  2. Any specialist exceeding THRESHOLD votes "stego detected"
  3. The combiner picks the method with the HIGHEST stego probability
  4. If no specialist exceeds threshold → verdict = CLEAN

This gives us:
  • A binary verdict  (clean / stego)
  • The most likely method
  • Per-specialist confidence bars (like a forensics dashboard)
=====================================================================
"""

import os
import pickle
import numpy as np
from feature_extractor import extract_features

# Probability threshold above which a specialist votes "stego"
STEGO_THRESHOLD = 0.50


# ── load model ────────────────────────────────────────────────────────

def load_ensemble(model_path: str = "models/ensemble_steganalysis.pkl") -> dict:
    """Load the saved specialist ensemble from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Ensemble model not found at '{model_path}'.\n"
            "Please run model_trainer.py first."
        )
    with open(model_path, "rb") as f:
        return pickle.load(f)


# ── voting combiner ───────────────────────────────────────────────────

def voting_combiner(specialist_scores: dict, threshold: float = STEGO_THRESHOLD) -> dict:
    """
    Aggregate per-specialist stego probabilities into a final verdict.

    Parameters
    ----------
    specialist_scores : dict mapping method → P(stego) ∈ [0,1]
    threshold         : minimum P(stego) to count as a positive vote

    Returns
    -------
    dict with: verdict, method, confidence, votes, scores
    """
    votes = {m: score >= threshold for m, score in specialist_scores.items()}
    n_votes = sum(votes.values())

    if n_votes == 0:
        # No specialist triggered → clean
        verdict    = "CLEAN"
        top_method = "none"
        confidence = 1.0 - max(specialist_scores.values())
    else:
        # Pick the method with the highest stego probability
        top_method = max(specialist_scores, key=specialist_scores.get)
        verdict    = "STEGO"
        confidence = specialist_scores[top_method]

    return {
        "verdict":    verdict,
        "method":     top_method,
        "confidence": confidence,
        "votes":      votes,
        "scores":     specialist_scores,
        "n_votes":    n_votes,
    }


# ── single image prediction ───────────────────────────────────────────

def predict_image(image_path: str, ensemble: dict, verbose: bool = True) -> dict:
    """
    Run all specialists on one image and combine their votes.

    Returns a result dict with verdict, method, confidence, and scores.
    """
    specialists = ensemble["specialists"]

    # Extract features once — shared across all specialists
    features = extract_features(image_path)

    # Ask each specialist for its stego probability
    specialist_scores = {}
    for method, spec in specialists.items():
        feats_scaled = spec["scaler"].transform(features.reshape(1, -1))
        prob_stego   = spec["model"].predict_proba(feats_scaled)[0][1]
        specialist_scores[method] = float(prob_stego)

    result = voting_combiner(specialist_scores)
    result["image_path"] = image_path

    if verbose:
        _print_report(image_path, result)

    return result


def _print_report(path: str, result: dict):
    """Print a forensics-style dashboard to the terminal."""
    is_stego = result["verdict"] == "STEGO"
    verdict_str = "⚠  STEGO DETECTED" if is_stego else "✓  CLEAN IMAGE"
    bar_len = 28

    print("\n" + "═" * 62)
    print("  DIGITAL FORENSICS — IMAGE STEGANALYSIS REPORT")
    print("═" * 62)
    print(f"  File        : {os.path.basename(path)}")
    print(f"  Verdict     : {verdict_str}")
    if is_stego:
        print(f"  Method      : {result['method'].upper()}")
        print(f"  Confidence  : {result['confidence'] * 100:.1f}%")
        print(f"  Votes       : {result['n_votes']}/6 specialists flagged stego")
    print()
    print("  Specialist probabilities (P(stego)):")
    for method, score in sorted(result["scores"].items(), key=lambda x: -x[1]):
        filled  = int(score * bar_len)
        bar     = "█" * filled + "░" * (bar_len - filled)
        flag    = " ⚑" if result["votes"][method] else ""
        print(f"    {method.upper():<10} [{bar}] {score * 100:5.1f}%{flag}")
    print("═" * 62 + "\n")


# ── batch prediction ──────────────────────────────────────────────────

def predict_folder(folder_path: str, ensemble: dict, verbose: bool = True) -> list:
    """Run predictions on every image in a folder."""
    image_files = [
        os.path.join(folder_path, f)
        for f in sorted(os.listdir(folder_path))
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
    ]

    if not image_files:
        print(f"  No images found in: {folder_path}")
        return []

    print(f"\n  Analysing {len(image_files)} images in: {folder_path}\n")
    results = []
    stego_count = 0

    for path in image_files:
        try:
            result = predict_image(path, ensemble, verbose=False)
            results.append(result)
            flag = "⚠" if result["verdict"] == "STEGO" else "✓"
            method_str = result["method"].upper() if result["verdict"] == "STEGO" else "clean"
            print(f"  {flag}  {os.path.basename(path):40s} → "
                  f"{method_str:10s} ({result['confidence'] * 100:.1f}%)")
            if result["verdict"] == "STEGO":
                stego_count += 1
        except Exception as e:
            print(f"  ✗  {os.path.basename(path):40s} → ERROR: {e}")

    print(f"\n  Summary: {stego_count}/{len(results)} images flagged as STEGO")
    return results


# ── entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 62)
    print("  STEP 3 — ENSEMBLE PREDICTIONS")
    print("=" * 62)

    ensemble = load_ensemble("models/ensemble_steganalysis.pkl")
    methods  = ensemble["stego_methods"]
    print(f"  Ensemble loaded. Specialists: {[m.upper() for m in methods]}\n")

    if len(sys.argv) > 1:
        predict_image(sys.argv[1], ensemble)
    else:
        folder = "images_to_test"
        os.makedirs(folder, exist_ok=True)
        if not os.listdir(folder):
            print(f"  Drop images into '{folder}/' then re-run,")
            print("  or call:  python predictor.py path/to/image.png")
        else:
            predict_folder(folder, ensemble)
