import time
import numpy as np
from src.dataset import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from src.helpers.pair_cv import pairwise_kfold_indices


# -----------------------------
# Feature extraction timing
# -----------------------------

start_feat = time.perf_counter()
X, y, filenames = load_dataset("data/cover", "data/stego")
end_feat = time.perf_counter()

print(f"Feature extraction time: {end_feat - start_feat:.2f} seconds.\n")


# -----------------------------
# Pair-aware cross-validation
# -----------------------------

accs = []

print("Pair-aware cross-validation results:")

for fold, (train_idx, test_idx) in enumerate(
    pairwise_kfold_indices(filenames, n_splits=5, random_state=42),
    start=1
):
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    start_time = time.perf_counter()
    model.fit(X[train_idx], y[train_idx])
    end_time = time.perf_counter()

    train_time = end_time - start_time

    preds = model.predict(X[test_idx])
    acc = accuracy_score(y[test_idx], preds)
    accs.append(acc)

    print(f"  Fold {fold}: accuracy = {acc:.3f}, training time = {train_time:.3f}s")

print("\n--------------------------------")
print(f"Mean CV accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}")
print("--------------------------------")
