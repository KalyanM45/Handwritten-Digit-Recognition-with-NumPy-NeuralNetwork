"""
Convert an arbitrary image of a handwritten digit into MNIST format.

MNIST digits are: white on black, 28x28, the digit scaled to fit a 20x20 box and
centered by its center of mass. A photo or a drawing from a web canvas looks
nothing like that, so we apply the same steps here. Without this, accuracy on
real-world images drops sharply even when test accuracy is 98%.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MNIST_SIZE = 28
DIGIT_BOX = 20


def load_image_as_mnist(path: Path) -> np.ndarray:
    """Read an image file and return a (28, 28) uint8 array in MNIST style."""
    with Image.open(path) as img:
        return to_mnist_format(img)


def to_mnist_format(img: Image.Image) -> np.ndarray:
    gray = ImageOps.exif_transpose(img).convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    # 1. MNIST is a light digit on a dark background: invert if the background is light
    if np.median(arr) > 127:
        arr = 255.0 - arr

    # 2. Crop to the digit's bounding box (ignore faint noise)
    mask = arr > 0.2 * arr.max() if arr.max() > 0 else np.zeros_like(arr, dtype=bool)
    if not mask.any():
        return np.zeros((MNIST_SIZE, MNIST_SIZE), dtype=np.uint8)  # blank image
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    arr = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    # 3. Resize so the longer side is 20 pixels, keeping the aspect ratio
    h, w = arr.shape
    scale = DIGIT_BOX / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit = Image.fromarray(arr.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS)
    digit = np.asarray(digit, dtype=np.float32)

    # 4. Paste into a 28x28 canvas so the center of mass is at the center
    canvas = np.zeros((MNIST_SIZE, MNIST_SIZE), dtype=np.float32)
    total = digit.sum()
    if total > 0:
        cy = (digit.sum(axis=1) * np.arange(new_h)).sum() / total
        cx = (digit.sum(axis=0) * np.arange(new_w)).sum() / total
    else:
        cy, cx = new_h / 2, new_w / 2
    top = int(np.clip(round(MNIST_SIZE / 2 - cy), 0, MNIST_SIZE - new_h))
    left = int(np.clip(round(MNIST_SIZE / 2 - cx), 0, MNIST_SIZE - new_w))
    canvas[top:top + new_h, left:left + new_w] = digit

    return np.clip(canvas, 0, 255).astype(np.uint8)
