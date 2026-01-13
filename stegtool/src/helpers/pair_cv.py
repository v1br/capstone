import os
import numpy as np
from sklearn.model_selection import KFold

def get_base_name(fname):
    name = os.path.splitext(fname)[0]
    return name.replace("_lsb", "")

def pairwise_kfold_indices(filenames, n_splits=5, random_state=42):
    """
    Returns indices for pair-aware K-fold cross-validation.
    Ensures cover and stego images stay in the same fold.
    """
    base_names = [get_base_name(f) for f in filenames]

    unique_bases = np.unique(base_names)

    kf = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    for train_bases, test_bases in kf.split(unique_bases):
        train_base_set = set(unique_bases[train_bases])
        test_base_set = set(unique_bases[test_bases])

        train_idx = [
            i for i, b in enumerate(base_names) if b in train_base_set
        ]
        test_idx = [
            i for i, b in enumerate(base_names) if b in test_base_set
        ]

        yield train_idx, test_idx
