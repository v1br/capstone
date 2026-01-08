import joblib

feature_names = [
    "Histogram Mean",
    "Histogram Variance",
    "Entropy",
    "LSB Ratio",
    "GLCM Contrast",
    "GLCM Homogeneity"
]

model = joblib.load("rf_steganalysis.pkl")

importances = model.feature_importances_

for name, score in sorted(
    zip(feature_names, importances),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{name}: {score:.4f}")
