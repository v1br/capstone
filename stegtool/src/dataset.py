import os
import numpy as np
from src.features import extract_features

def load_dataset(cover_dir, stego_dir):
    X = []
    y = []
    filenames = []

    for fname in os.listdir(cover_dir):
        path = os.path.join(cover_dir, fname)
        X.append(extract_features(path))
        y.append(0)
        filenames.append(fname)   # cover filename

    for fname in os.listdir(stego_dir):
        path = os.path.join(stego_dir, fname)
        X.append(extract_features(path))
        y.append(1)
        filenames.append(fname)   # stego filename

    return np.array(X), np.array(y), filenames

