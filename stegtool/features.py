import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import entropy

def extract_features(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img = cv2.resize(img, (256, 256))

    # Histogram
    hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
    hist = hist / hist.sum()

    hist_mean = np.mean(hist)
    hist_var = np.var(hist)

    # Entropy
    ent = entropy(hist + 1e-10)

    # LSB ratio
    lsb_ratio = np.mean(img & 1)

    # GLCM
    glcm = graycomatrix(
        img,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    return np.array([
        hist_mean,
        hist_var,
        ent,
        lsb_ratio,
        contrast,
        homogeneity
    ])
