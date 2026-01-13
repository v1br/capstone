import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import entropy, skew, kurtosis

# -----------------------------
# Histogram-based features
# -----------------------------

def histogram_features(gray):
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-10)

    return [
        np.mean(hist),
        np.var(hist),
        entropy(hist + 1e-10),
        skew(hist),
        kurtosis(hist)
    ]

# -----------------------------
# LSB plane statistics
# -----------------------------

def lsb_features(gray):
    lsb = gray & 1
    return [
        np.mean(lsb),
        np.var(lsb)
    ]

# -----------------------------
# GLCM texture features
# -----------------------------

def glcm_features(gray):
    distances = [1]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]

    glcm = graycomatrix(
        gray,
        distances=distances,
        angles=angles,
        levels=256,
        symmetric=True,
        normed=True
    )

    features = []
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        values = graycoprops(glcm, prop)[0]
        features.extend(values.tolist())

    return features

# -----------------------------
# Main extraction function
# -----------------------------

def extract_features(image_path):
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if gray is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = cv2.resize(gray, (256, 256))

    feats = []
    feats.extend(histogram_features(gray))
    feats.extend(lsb_features(gray))
    feats.extend(glcm_features(gray))

    return np.array(feats, dtype=np.float32)
