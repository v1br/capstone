import joblib

# -----------------------------
# Obtain model importances
# -----------------------------

model = joblib.load("rf_steganalysis.pkl")
importances = model.feature_importances_

feature_names = (
    ["Hist Mean", "Hist Var", "Entropy", "Hist Skew", "Hist Kurt"] +
    ["LSB Mean", "LSB Var"] +
    [f"GLCM {p} ({i}°)" for p in
     ["Contrast", "Homogeneity", "Energy", "Correlation"]
     for i in ["0", "45", "90", "135"]]
)

groups = {
    "LSB": [],
    "GLCM": [],
    "Histogram": []
}

# -----------------------------
# Show evaluation results
# -----------------------------

print(f"\nFeature importance, highest to lowest:\n")

for name, score in sorted(
    zip(feature_names, importances),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{name}: {score:.4f}")

print(f"\nQuick feature importance summary:\n")

for name, score in zip(feature_names, importances):
    if "LSB" in name:
        groups["LSB"].append(score)
    elif "GLCM" in name:
        groups["GLCM"].append(score)
    else:
        groups["Histogram"].append(score)

for g, vals in groups.items():
    print(f"{g} total importance: {sum(vals):.4f}")