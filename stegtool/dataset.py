import os
import numpy as np
from features import extract_features

def load_dataset(cover_dir, stego_dir):
    X = []
    y = []

    for fname in os.listdir(cover_dir):
        path = os.path.join(cover_dir, fname)
        X.append(extract_features(path))
        y.append(0)

    for fname in os.listdir(stego_dir):
        path = os.path.join(stego_dir, fname)
        X.append(extract_features(path))
        y.append(1)

    return np.array(X), np.array(y)
