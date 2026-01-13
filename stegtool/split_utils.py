import numpy as np
from sklearn.model_selection import train_test_split

def paired_split(X, y, filenames, test_size=0.2, random_state=42):
    base_names = [f.split("_lsb")[0] for f in filenames]

    unique_bases = np.unique(base_names)

    train_bases, test_bases = train_test_split(
        unique_bases,
        test_size=test_size,
        random_state=random_state
    )

    train_idx = [i for i, b in enumerate(base_names) if b in train_bases]
    test_idx = [i for i, b in enumerate(base_names) if b in test_bases]

    return (
        X[train_idx], X[test_idx],
        y[train_idx], y[test_idx]
    )
