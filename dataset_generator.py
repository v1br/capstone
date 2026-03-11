"""
=====================================================================
MODULE 1: DATASET GENERATOR
=====================================================================
This module creates two types of images for training our model:
  1. CLEAN images  - normal images with NO hidden data
  2. STEGO images  - images with secret data hidden inside them

Steganography methods supported:
  - LSB      : hides data in the least significant bits of pixels
  - DCT      : hides data in the frequency domain (like JPEGs work)
  - Spread   : spreads hidden bits across many pixels (harder to detect)
  - Palette  : hides data by reordering colour palette entries
=====================================================================
"""

import os
import numpy as np
from PIL import Image
import struct
import random
import scipy.fftpack as fftpack


# ── helpers ──────────────────────────────────────────────────────────

def _random_payload(n_bytes: int) -> bytes:
    """Return n_bytes of random data to use as a fake hidden message."""
    return bytes([random.randint(0, 255) for _ in range(n_bytes)])


def _save(img_array: np.ndarray, path: str, as_jpeg: bool = False) -> None:
    """Save a numpy array as an image file."""
    img = Image.fromarray(img_array.astype(np.uint8))
    if as_jpeg:
        img.save(path, "JPEG", quality=85)
    else:
        img.save(path, "PNG")


# ── steganography methods ─────────────────────────────────────────────

def embed_lsb(image_array: np.ndarray, payload_fraction: float = 0.3) -> np.ndarray:
    """
    LSB (Least Significant Bit) embedding.

    HOW IT WORKS:
      Every pixel colour value is stored as a number 0-255.
      In binary, e.g. 200 = 11001000.
      The LAST bit (the '0') is the Least Significant Bit.
      Changing it barely affects the colour (200 vs 201 look identical).
      We hide one bit of our secret message in each pixel's LSB.

    payload_fraction: what fraction of pixels will carry hidden bits.
    """
    stego = image_array.copy()
    flat = stego.flatten()                     # treat the image as one long list of numbers
    n_pixels = len(flat)
    n_payload_bytes = int(n_pixels * payload_fraction / 8)
    payload = _random_payload(n_payload_bytes)

    # Convert payload bytes → individual bits
    bits = []
    for byte in payload:
        for i in range(7, -1, -1):             # 8 bits per byte, MSB first
            bits.append((byte >> i) & 1)

    # Embed: replace each pixel's LSB with one secret bit
    for i, bit in enumerate(bits):
        if i >= n_pixels:
            break
        flat[i] = (flat[i] & 0xFE) | bit      # clear LSB then set it to our bit

    return flat.reshape(image_array.shape)


def embed_lsb_2bit(image_array: np.ndarray, payload_fraction: float = 0.3) -> np.ndarray:
    """
    2-bit LSB embedding (hides 2 bits per pixel instead of 1).
    Carries twice as much data but is slightly more detectable.
    """
    stego = image_array.copy()
    flat = stego.flatten()
    n_pixels = len(flat)
    n_payload_bytes = int(n_pixels * payload_fraction / 4)
    payload = _random_payload(n_payload_bytes)

    bits = []
    for byte in payload:
        for i in range(6, -1, -2):
            bits.append((byte >> i) & 3)       # grab 2 bits at a time

    for i, two_bits in enumerate(bits):
        if i >= n_pixels:
            break
        flat[i] = (flat[i] & 0xFC) | two_bits  # clear bottom 2 bits, embed secret

    return flat.reshape(image_array.shape)


def embed_dct(image_array: np.ndarray, payload_fraction: float = 0.1) -> np.ndarray:
    """
    DCT (Discrete Cosine Transform) embedding.

    HOW IT WORKS:
      A DCT converts a block of pixels into 'frequency' numbers —
      similar to how JPEG compression works.
      We hide bits by slightly tweaking mid-frequency DCT coefficients.
      These changes survive JPEG compression better than LSB.
    """
    stego = image_array.copy().astype(float)
    h, w = stego.shape[:2]
    block = 8                                  # standard 8×8 DCT blocks (same as JPEG)

    # Work on one colour channel at a time
    channels = stego.shape[2] if stego.ndim == 3 else 1
    for c in range(channels):
        channel = stego[:, :, c] if channels > 1 else stego

        for row in range(0, h - block + 1, block):
            for col in range(0, w - block + 1, block):
                tile = channel[row:row + block, col:col + block]
                dct_tile = fftpack.dct(fftpack.dct(tile.T, norm='ortho').T, norm='ortho')

                # Embed a random bit in a mid-frequency coefficient
                if random.random() < payload_fraction:
                    coef = dct_tile[3, 4]      # mid-frequency position
                    coef = (int(coef) & ~1) | random.randint(0, 1)
                    dct_tile[3, 4] = coef

                # Inverse DCT: back to pixel space
                idct_tile = fftpack.idct(fftpack.idct(dct_tile.T, norm='ortho').T, norm='ortho')
                if channels > 1:
                    stego[row:row + block, col:col + block, c] = idct_tile
                else:
                    stego[row:row + block, col:col + block] = idct_tile

    return np.clip(stego, 0, 255).astype(np.uint8)


def embed_spread_spectrum(image_array: np.ndarray, payload_fraction: float = 0.2) -> np.ndarray:
    """
    Spread Spectrum embedding.

    HOW IT WORKS:
      Instead of hiding data in one place, we spread it across the
      entire image using a pseudo-random key.
      Each hidden bit is added as a tiny (+1 or -1) nudge to many
      pixels simultaneously — very hard to see, hard to detect.
    """
    stego = image_array.copy().astype(np.int32)
    flat = stego.flatten()
    n = len(flat)
    n_bits = int(n * payload_fraction / 8)

    rng = np.random.default_rng(seed=42)       # fixed seed = same pattern every run
    strength = 1                               # how strongly we nudge each pixel

    for _ in range(n_bits):
        bit = random.randint(0, 1)
        direction = (2 * bit - 1)              # convert 0→-1, 1→+1
        # Spread this bit's energy across a random subset of pixels
        indices = rng.choice(n, size=max(1, n // 100), replace=False)
        flat[indices] += direction * strength

    flat = np.clip(flat, 0, 255)
    return flat.reshape(image_array.shape).astype(np.uint8)


def embed_palette_based(image_array: np.ndarray) -> np.ndarray:
    """
    Palette / Colour-pair embedding.

    HOW IT WORKS:
      Colours in an image palette are re-ordered in pairs.
      Each pair encodes one secret bit through its relative position.
      Works best on images with limited colour sets (GIF-style).
      We simulate this on RGB images by quantising to 64 colours first.
    """
    # Quantise the image to a small palette (simulates palette-mode images)
    pil_img = Image.fromarray(image_array)
    quantised = pil_img.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    palette_img = quantised.convert("RGB")     # back to RGB for consistency

    # Simulate palette manipulation by nudging pairs of similar colours
    arr = np.array(palette_img)
    flat = arr.flatten()
    # Swap adjacent pairs to encode a 'bit' (0=original order, 1=swapped)
    for i in range(0, len(flat) - 1, 2):
        if random.random() < 0.3:
            flat[i], flat[i + 1] = flat[i + 1], flat[i]

    return flat.reshape(arr.shape)


def embed_pvd(image_array: np.ndarray, payload_fraction: float = 0.2) -> np.ndarray:
    """
    PVD (Pixel Value Differencing) embedding.

    HOW IT WORKS:
      Look at pairs of adjacent pixels. The DIFFERENCE between them
      tells us how many bits we can safely hide there.
      Edges (big differences) can hide more data than smooth areas.
      This makes the changes look natural.
    """
    stego = image_array.copy()
    h, w = stego.shape[:2]

    channel = stego[:, :, 0] if stego.ndim == 3 else stego  # use red channel

    for row in range(h):
        for col in range(0, w - 1, 2):
            if random.random() > payload_fraction:
                continue
            p1 = int(channel[row, col])
            p2 = int(channel[row, col + 1])
            diff = abs(p1 - p2)

            # Decide capacity based on difference magnitude
            if diff < 8:
                n_bits, lower, upper = 1, 0, 7
            elif diff < 16:
                n_bits, lower, upper = 2, 8, 15
            elif diff < 32:
                n_bits, lower, upper = 3, 16, 31
            else:
                n_bits, lower, upper = 4, 32, 63

            secret_val = random.randint(0, 2 ** n_bits - 1)
            new_diff = lower + secret_val
            delta = new_diff - diff
            half = delta // 2

            new_p1 = np.clip(p1 - half, 0, 255)
            new_p2 = np.clip(p2 + (delta - half), 0, 255)
            channel[row, col] = new_p1
            channel[row, col + 1] = new_p2

    if stego.ndim == 3:
        stego[:, :, 0] = channel
    else:
        stego = channel
    return stego


# ── image generator ───────────────────────────────────────────────────

def generate_synthetic_image(size: int = 128) -> np.ndarray:
    """
    Create a random test image that looks vaguely realistic.
    Uses gradients + noise so statistical tests are meaningful.
    """
    img = np.zeros((size, size, 3), dtype=np.uint8)

    # Random gradient background
    for c in range(3):
        base = random.randint(50, 200)
        gradient = np.linspace(base, base + random.randint(20, 60), size)
        img[:, :, c] = np.tile(gradient, (size, 1)).astype(np.uint8)

    # Add natural-looking noise
    noise = np.random.randint(-20, 20, (size, size, 3))
    img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)

    # Add some random shapes to increase texture complexity
    for _ in range(random.randint(3, 8)):
        x1, y1 = random.randint(0, size - 1), random.randint(0, size - 1)
        x2, y2 = random.randint(0, size - 1), random.randint(0, size - 1)
        colour = [random.randint(0, 255) for _ in range(3)]
        img[min(x1, x2):max(x1, x2), min(y1, y2):max(y1, y2)] = colour

    return img


# ── main dataset builder ──────────────────────────────────────────────

def generate_dataset(
    n_images: int = 200,
    image_size: int = 128,
    output_dir: str = "dataset",
    verbose: bool = True,
) -> None:
    """
    Generate a full dataset of clean and stego images.

    Parameters
    ----------
    n_images   : number of images to create PER CATEGORY
    image_size : width & height of each image in pixels
    output_dir : folder where images are saved
    verbose    : print progress messages
    """

    categories = {
        "clean":   None,                     # no embedding
        "lsb":     embed_lsb,
        "lsb2":    embed_lsb_2bit,
        "dct":     embed_dct,
        "spread":  embed_spread_spectrum,
        "palette": embed_palette_based,
        "pvd":     embed_pvd,
    }

    for cat, embed_fn in categories.items():
        folder = os.path.join(output_dir, cat)
        os.makedirs(folder, exist_ok=True)

        if verbose:
            print(f"  Generating {n_images} images  →  [{cat}]")

        for i in range(n_images):
            img = generate_synthetic_image(image_size)

            if embed_fn is not None:
                img = embed_fn(img)            # apply chosen stego method

            path = os.path.join(folder, f"{cat}_{i:04d}.png")
            _save(img, path)

        if verbose:
            print(f"    ✓ Saved to {folder}/")

    if verbose:
        total = n_images * len(categories)
        print(f"\n  Dataset complete — {total} images across {len(categories)} classes.\n")


# ── entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  STEP 1 — GENERATING DATASET")
    print("=" * 60)
    generate_dataset(
        n_images=200,
        image_size=128,
        output_dir="dataset",
    )
