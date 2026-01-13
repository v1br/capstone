from src.dataset import load_dataset
from sklearn.ensemble import RandomForestClassifier
import numpy as np


# -----------------------------
# Load full dataset
# -----------------------------

X, y, _ = load_dataset("data/cover", "data/stego")


# -----------------------------
# Train final model (for interpretation only)
# -----------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)
importances = model.feature_importances_

# -----------------------------
# Feature names
# -----------------------------

feature_names = (
    ["Hist Mean", "Hist Var", "Entropy", "Hist Skew", "Hist Kurt"] +
    ["LSB Mean", "LSB Var"] +
    [f"GLCM {p} ({i}°)" for p in
     ["Contrast", "Homogeneity", "Energy", "Correlation"]
     for i in ["0", "45", "90", "135"]]
)


# -----------------------------
# Grouped importance containers
# -----------------------------

groups = {
    "LSB": [],
    "GLCM": [],
    "Histogram": []
}


# -----------------------------
# Detailed importance output
# -----------------------------

print("\nFeature importance (highest → lowest):\n")

for name, score in sorted(
    zip(feature_names, importances),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{name}: {score:.4f}")


# -----------------------------
# Grouped summary
# -----------------------------

print("\nGrouped feature importance summary:\n")

for name, score in zip(feature_names, importances):
    if "LSB" in name:
        groups["LSB"].append(score)
    elif "GLCM" in name:
        groups["GLCM"].append(score)
    else:
        groups["Histogram"].append(score)

for g, vals in groups.items():
    print(f"{g} total importance: {sum(vals):.4f}")
