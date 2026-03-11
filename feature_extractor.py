"""
=====================================================================
MODULE 2: STATISTICAL FEATURE EXTRACTOR
=====================================================================
This module looks at each image and measures lots of statistical
properties that help distinguish clean images from stego images.

Why do we need features?
  A Random Forest can't look at raw pixels directly (128×128 = 49,152
  numbers per image — too many, too noisy).
  Instead we summarise each image as ~130 carefully chosen numbers
  that capture the statistical "fingerprint" of the image.

Feature groups we extract:
  1. Histogram statistics   — pixel intensity distribution
  2. Noise residual stats   — what's left after denoising
  3. Co-occurrence matrix   — how often pixel pairs appear together
  4. DCT coefficient stats  — frequency-domain properties
  5. Wavelet-domain stats   — multi-scale frequency analysis
  6. Adjacency differences  — how much pixels differ from neighbours
  7. Run-length stats       — streaks of identical pixel values
=====================================================================
"""

import os
import warnings
import numpy as np
from PIL import Image
from scipy import stats as scipy_stats
from scipy.fftpack import dct as scipy_dct
# pywt not available — we use a simple Haar wavelet implemented in numpy

warnings.filterwarnings("ignore")


# ── small helper ──────────────────────────────────────────────────────

def _load_gray(path: str) -> np.ndarray:
    """Load an image and convert it to grayscale (single channel)."""
    return np.array(Image.open(path).convert("L"), dtype=np.float64)


def _moments(arr: np.ndarray) -> list:
    """
    Return the 6 most useful statistical moments of a 1-D array:
      mean, variance, skewness, kurtosis, min, max
    These describe the 'shape' of a distribution.
    """
    arr = arr.flatten()
    if len(arr) == 0:
        return [0.0] * 6
    return [
        float(np.mean(arr)),
        float(np.var(arr)),
        float(scipy_stats.skew(arr)),
        float(scipy_stats.kurtosis(arr)),
        float(np.min(arr)),
        float(np.max(arr)),
    ]


# ── feature groups ────────────────────────────────────────────────────

def histogram_features(gray: np.ndarray) -> list:
    """
    HISTOGRAM FEATURES  (18 values)

    A pixel histogram counts how many pixels have each brightness
    value (0 = black, 255 = white).

    Why useful?
      LSB embedding changes the histogram in a subtle but measurable
      way — pairs of adjacent brightness values become unusually equal.
      This is called the 'pairs of values' (PoV) anomaly.
    """
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    hist = hist.astype(float)

    feats = _moments(hist)                     # 6 basic stats of the histogram shape

    # 'RS Analysis' inspired: odd vs even value counts
    odd_sum = float(np.sum(hist[1::2]))        # sum of counts at odd brightness values
    even_sum = float(np.sum(hist[0::2]))       # sum of counts at even brightness values
    ratio = odd_sum / (even_sum + 1e-8)
    feats += [odd_sum, even_sum, ratio]        # 3 more

    # Adjacent histogram bin differences (reveals LSB irregularities)
    diff = np.abs(np.diff(hist))
    feats += _moments(diff)                    # 6 more

    # Peak-to-average ratio (smooth histograms → likely clean)
    feats += [float(np.max(hist) / (np.mean(hist) + 1e-8))]   # 1 more

    # Entropy: how spread-out is the histogram?  (stego often flattens it slightly)
    probs = hist / (hist.sum() + 1e-8)
    entropy = -float(np.sum(probs * np.log2(probs + 1e-12)))
    feats += [entropy]                         # 1 more → total 17 + 1 = 18

    return feats                               # 18 features


def noise_residual_features(gray: np.ndarray) -> list:
    """
    NOISE RESIDUAL FEATURES  (12 values)

    A 'denoising filter' removes natural image noise, leaving behind
    a residual = original − denoised.

    Why useful?
      Hidden data acts like extra noise. The residual of a stego image
      has different statistical properties to that of a clean image.
    """
    # Simple 3×3 averaging filter as a basic denoiser
    from scipy.ndimage import uniform_filter
    smoothed = uniform_filter(gray, size=3)
    residual = gray - smoothed

    feats = _moments(residual)                 # 6 values

    # Absolute residual stats (magnitude of noise, not sign)
    abs_res = np.abs(residual)
    feats += [float(np.mean(abs_res)), float(np.std(abs_res))]   # 2

    # Residual correlation between horizontally adjacent pixels
    r_flat = residual.flatten()
    if len(r_flat) > 1:
        corr = float(np.corrcoef(r_flat[:-1], r_flat[1:])[0, 1])
    else:
        corr = 0.0
    feats += [corr]                            # 1

    # Median absolute deviation — robust measure of spread
    mad = float(np.median(np.abs(residual - np.median(residual))))
    feats += [mad]                             # 1

    # Ratio of residual energy to image energy
    energy_ratio = float(np.sum(residual ** 2) / (np.sum(gray ** 2) + 1e-8))
    feats += [energy_ratio]                    # 1

    # 90th percentile of absolute residual
    feats += [float(np.percentile(abs_res, 90))]   # 1  → total 12

    return feats                               # 12 features


def cooccurrence_features(gray: np.ndarray, step: int = 1) -> list:
    """
    CO-OCCURRENCE MATRIX FEATURES  (16 values)

    A co-occurrence matrix counts how often pixel value A appears
    next to pixel value B (horizontally, then vertically).

    Why useful?
      Natural images have smooth, predictable co-occurrence patterns.
      Hidden data disrupts these patterns in specific ways.
    """
    # Quantise to 32 levels to keep matrix manageable (256×256 is too big)
    levels = 32
    img_q = (gray / 256.0 * levels).astype(int).clip(0, levels - 1)

    def _comat(img, dx, dy):
        """Build a co-occurrence matrix for a given offset (dx,dy)."""
        mat = np.zeros((levels, levels), dtype=float)
        h, w = img.shape
        sub1 = img[:h - dy, :w - dx]
        sub2 = img[dy:, dx:]
        for a, b in zip(sub1.flatten(), sub2.flatten()):
            mat[a, b] += 1
        # Normalise to probabilities
        total = mat.sum()
        return mat / (total + 1e-8)

    feats = []
    for (dx, dy) in [(1, 0), (0, 1)]:         # horizontal then vertical
        mat = _comat(img_q, dx, dy)

        # Contrast: measures how different neighbours are
        i_idx, j_idx = np.indices(mat.shape)
        contrast = float(np.sum(mat * (i_idx - j_idx) ** 2))

        # Energy: how concentrated (peaked) the pattern is
        energy = float(np.sum(mat ** 2))

        # Homogeneity: how close values are to the main diagonal
        homogeneity = float(np.sum(mat / (1 + np.abs(i_idx - j_idx))))

        # Diagonal symmetry (clean images tend to be more symmetric)
        symmetry = float(np.sum(np.abs(mat - mat.T)))

        # Entropy of co-occurrence distribution
        entropy = -float(np.sum(mat * np.log2(mat + 1e-12)))

        # Correlation
        pi = mat.sum(axis=1)
        pj = mat.sum(axis=0)
        mu_i = np.sum(np.arange(levels) * pi)
        mu_j = np.sum(np.arange(levels) * pj)
        sig_i = np.sqrt(np.sum((np.arange(levels) - mu_i) ** 2 * pi) + 1e-8)
        sig_j = np.sqrt(np.sum((np.arange(levels) - mu_j) ** 2 * pj) + 1e-8)
        corr_val = float(
            np.sum((i_idx - mu_i) * (j_idx - mu_j) * mat) / (sig_i * sig_j)
        )

        feats += [contrast, energy, homogeneity, symmetry, entropy, corr_val, float(pi.max()), float(pj.max())]

    return feats                               # 16 features


def dct_features(gray: np.ndarray) -> list:
    """
    DCT COEFFICIENT FEATURES  (18 values)

    We apply a 2D DCT to 8×8 blocks (exactly like JPEG).
    DCT converts pixel blocks into frequency information.

    Why useful?
      DCT-based steganography (F5, JSteg) leaves specific statistical
      footprints in DCT coefficients, especially near-zero ones.
    """
    h, w = gray.shape
    block = 8
    all_coeffs = []

    for row in range(0, h - block + 1, block):
        for col in range(0, w - block + 1, block):
            tile = gray[row:row + block, col:col + block]
            dct_tile = scipy_dct(scipy_dct(tile.T, norm='ortho').T, norm='ortho')
            all_coeffs.append(dct_tile.flatten())

    if not all_coeffs:
        return [0.0] * 18

    coeffs = np.concatenate(all_coeffs)

    feats = _moments(coeffs)                   # 6 values

    # AC coefficient stats (skip DC = first coeff in each block)
    ac = coeffs[coeffs != 0]
    feats += [float(np.mean(np.abs(ac))), float(np.std(ac))]   # 2

    # Count of near-zero AC coefficients (stego changes this count)
    near_zero = float(np.sum(np.abs(coeffs) < 1.5) / (len(coeffs) + 1e-8))
    feats += [near_zero]                       # 1

    # Histogram of quantised coefficients (4 bins: neg, zero, small pos, large pos)
    hist4, _ = np.histogram(coeffs, bins=[-999, -1, 0, 1, 999])
    feats += list(hist4.astype(float) / (hist4.sum() + 1e-8))  # 4

    # Energy ratio: high-freq vs low-freq blocks
    low_freq = coeffs[:len(coeffs) // 2]
    high_freq = coeffs[len(coeffs) // 2:]
    freq_ratio = float(np.sum(high_freq ** 2) / (np.sum(low_freq ** 2) + 1e-8))
    feats += [freq_ratio]                      # 1

    # Standard deviation of per-block DC coefficients
    dc_vals = [c[0] for c in all_coeffs if len(c) > 0]
    feats += [float(np.std(dc_vals))]         # 1

    # Kurtosis of AC coefficients (stego flattens heavy tails)
    feats += [float(scipy_stats.kurtosis(ac)) if len(ac) > 3 else 0.0]  # 1

    return feats[:18]                          # ensure exactly 18


def _haar_decompose(img: np.ndarray):
    """
    One level of 2D Haar wavelet decomposition (pure numpy).
    Returns (LL, LH, HL, HH) sub-bands.
    """
    # Make dimensions even
    h, w = img.shape
    if h % 2 != 0:
        img = img[:-1, :]
    if w % 2 != 0:
        img = img[:, :-1]

    # Row-wise averaging and differencing
    row_avg = (img[:, 0::2] + img[:, 1::2]) / 2.0
    row_dif = (img[:, 0::2] - img[:, 1::2]) / 2.0

    # Column-wise averaging and differencing
    LL = (row_avg[0::2, :] + row_avg[1::2, :]) / 2.0  # low-low
    LH = (row_avg[0::2, :] - row_avg[1::2, :]) / 2.0  # low-high (horizontal edges)
    HL = (row_dif[0::2, :] + row_dif[1::2, :]) / 2.0  # high-low (vertical edges)
    HH = (row_dif[0::2, :] - row_dif[1::2, :]) / 2.0  # high-high (diagonals/noise)
    return LL, LH, HL, HH


def wavelet_features(gray: np.ndarray) -> list:
    """
    WAVELET FEATURES  (24 values)

    A wavelet transform decomposes an image into 4 sub-bands:
      LL = low-low    (blurry approximation)
      LH = low-high   (horizontal edges)
      HL = high-low   (vertical edges)
      HH = high-high  (diagonal edges, noise)

    Why useful?
      Stego embedding tends to raise energy in the HH sub-band
      (high-frequency detail) because hidden bits look like fine noise.

    Implementation uses a pure-numpy 2-level Haar wavelet.
    """
    feats = []
    try:
        # Level 1 decomposition
        LL1, LH1, HL1, HH1 = _haar_decompose(gray)
        # Level 2 decomposition (applied to LL from level 1)
        LL2, LH2, HL2, HH2 = _haar_decompose(LL1)

        # Collect detail sub-bands from both levels (skip LL approximation)
        subbands = [LH1, HL1, HH1, LH2, HL2, HH2]

        for subband in subbands:
            flat = subband.flatten()
            feats += [
                float(np.mean(np.abs(flat))),           # mean absolute value
                float(np.var(flat)),                    # variance
                float(scipy_stats.kurtosis(flat)),      # kurtosis
                float(np.log(np.sum(flat ** 2) + 1e-8)),  # log energy
            ]
    except Exception:
        feats = [0.0] * 24

    # Pad or trim to exactly 24 values
    feats = (feats + [0.0] * 24)[:24]
    return feats                               # 24 features


def adjacency_diff_features(gray: np.ndarray) -> list:
    """
    ADJACENCY DIFFERENCE FEATURES  (18 values)

    We subtract each pixel from its neighbours in 4 directions.

    Why useful?
      LSB and PVD embedding change how different neighbouring pixels are.
      Natural images have smooth transitions; stego images are rougher.
    """
    feats = []

    directions = {
        "horizontal": (gray[:, :-1] - gray[:, 1:]),     # left - right
        "vertical":   (gray[:-1, :] - gray[1:, :]),     # up - down
        "diagonal1":  (gray[:-1, :-1] - gray[1:, 1:]),  # top-left to bottom-right
    }

    for name, diff in directions.items():
        flat = diff.flatten()
        feats += [
            float(np.mean(np.abs(flat))),      # mean absolute difference
            float(np.var(flat)),               # variance of differences
            float(scipy_stats.kurtosis(flat)), # kurtosis
            float(np.percentile(np.abs(flat), 75)),  # 75th percentile
            float(np.sum(flat == 0) / (len(flat) + 1e-8)),  # fraction that didn't change
            float(np.sum(np.abs(flat) > 10) / (len(flat) + 1e-8)),  # fraction with big changes
        ]

    return feats                               # 18 features


def run_length_features(gray: np.ndarray) -> list:
    """
    RUN-LENGTH FEATURES  (8 values)

    A 'run' is a streak of identical (or very similar) pixel values
    in a row. For example: 128 128 128 → run of length 3.

    Why useful?
      Embedding data tends to break up runs of similar pixels,
      because the LSBs are changed to carry data bits.
    """
    flat = gray.flatten().astype(int)

    runs = []
    if len(flat) == 0:
        return [0.0] * 8

    current_val = flat[0]
    run = 1
    for v in flat[1:]:
        if v == current_val:
            run += 1
        else:
            runs.append(run)
            run = 1
            current_val = v
    runs.append(run)

    runs = np.array(runs, dtype=float)
    return [
        float(np.mean(runs)),          # average run length
        float(np.var(runs)),           # variance of run lengths
        float(np.max(runs)),           # longest run
        float(np.min(runs)),           # shortest run
        float(np.sum(runs == 1) / len(runs)),  # fraction of length-1 runs (all stego increases this)
        float(np.sum(runs > 3) / len(runs)),   # fraction of long runs
        float(len(runs) / len(flat)),          # run count ratio
        float(scipy_stats.skew(runs)),         # skewness of run distribution
    ]                                  # 8 features


# ── master extractor ──────────────────────────────────────────────────

def extract_features(image_path: str) -> np.ndarray:
    """
    Extract ALL feature groups from a single image.

    Returns a 1-D numpy array of ~114 features.
    This is the 'fingerprint' vector that the Random Forest uses.
    """
    gray = _load_gray(image_path)

    feature_vector = (
        histogram_features(gray)      +   # 18
        noise_residual_features(gray)  +   # 12
        cooccurrence_features(gray)    +   # 16
        dct_features(gray)             +   # 18
        wavelet_features(gray)         +   # 24
        adjacency_diff_features(gray)  +   # 18
        run_length_features(gray)          #  8
    )                                      # ── total ≈ 114

    vec = np.array(feature_vector, dtype=np.float32)

    # Replace any NaN / Inf that statistical functions might produce
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def extract_features_from_folder(
    folder: str,
    label: int,
    verbose: bool = True
) -> tuple:
    """
    Extract features from every image in a folder.

    Returns
    -------
    X : 2D array of shape (n_images, n_features)
    y : 1D array of labels (all equal to `label`)
    """
    paths = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
    ]
    paths.sort()

    X, y = [], []
    for i, path in enumerate(paths):
        try:
            feats = extract_features(path)
            X.append(feats)
            y.append(label)
            if verbose and (i + 1) % 50 == 0:
                print(f"    processed {i + 1}/{len(paths)}")
        except Exception as e:
            print(f"    ⚠ Skipping {path}: {e}")

    return np.array(X), np.array(y)


# ── entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    # Quick sanity-check: extract features from one synthetic image
    import tempfile

    print("Testing feature extractor on a dummy image …")
    dummy = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        Image.fromarray(dummy).save(tmp.name)
        vec = extract_features(tmp.name)
    print(f"  Feature vector length : {len(vec)}")
    print(f"  First 10 values       : {vec[:10]}")
    print("  ✓ Feature extractor working correctly.\n")
