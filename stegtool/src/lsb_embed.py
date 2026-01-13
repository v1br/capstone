import os
import cv2
import numpy as np


def embed_lsb_random(cover_img, payload_bits, seed=42):
    flat = cover_img.flatten()
    n_pixels = len(flat)
    n_bits = min(len(payload_bits), n_pixels)

    rng = np.random.default_rng(seed)
    indices = rng.choice(n_pixels, size=n_bits, replace=False)

    for i, idx in enumerate(indices):
        flat[idx] = (flat[idx] & 0xFE) | payload_bits[i]

    return flat.reshape(cover_img.shape)



def generate_payload(num_bits):
    """
    Generate a pseudo-random payload to simulate encrypted data.
    """
    return np.random.randint(0, 2, size=num_bits, dtype=np.uint8)


def lsb_embed_image(cover_path, stego_path, bpp=0.3, seed=42):
    img = cv2.imread(cover_path, cv2.IMREAD_GRAYSCALE)

    h, w = img.shape
    payload_len = int(h * w * bpp)

    payload = generate_payload(payload_len)
    stego = embed_lsb_random(img, payload, seed)

    cv2.imwrite(stego_path, stego)



def generate_lsb_dataset(cover_dir, stego_dir, bpp=0.3):
    os.makedirs(stego_dir, exist_ok=True)

    for fname in os.listdir(cover_dir):
        src = os.path.join(cover_dir, fname)
        name, ext = os.path.splitext(fname)
        dst = os.path.join(stego_dir, f"{name}_lsb{ext}")

        lsb_embed_image(src, dst, bpp)
        print(f"-> Added {dst}")


if __name__ == "__main__":
    print(f"\nConverting cover images with LSB embedding...\n")
    generate_lsb_dataset(
        cover_dir="data/cover",
        stego_dir="data/stego",
        bpp=0.3
    )
    print(f"\nDone!\n")
