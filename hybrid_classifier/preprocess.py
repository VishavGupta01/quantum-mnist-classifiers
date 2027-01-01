"""Turn any image file into an MNIST-style 28x28 tensor.

MNIST digits are white on black, roughly 20x20 pixels, centred in a 28x28 frame.
Photos or drawings usually look different (dark ink on white paper, any size),
so we convert them to look like MNIST before feeding them to the model.
"""

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
MIN_INK_COVERAGE = 0.24  # 10th percentile of MNIST: ink covers >= 24% of the digit's box


def ink_coverage(img):
    a = np.asarray(img, dtype=np.float32)
    return float((a > 0.5 * a.max()).mean()) if a.max() > 0 else 1.0


def thicken_strokes(img, max_steps=6):
    """MNIST was written with a thick pen. Thin pen/font strokes are dilated
    a little at a time until they cover a similar share of the digit's box."""
    for _ in range(max_steps):
        if ink_coverage(img) >= MIN_INK_COVERAGE:
            break
        img = img.filter(ImageFilter.MaxFilter(3))
    return img


def load_image(path, thicken=True):
    """Return (normalised (1, 1, 28, 28) tensor, 28x28 PIL image) for the image at `path`."""
    img = Image.open(path).convert("L")  # grayscale
    arr = np.asarray(img, dtype=np.float32)

    # MNIST is light digit on dark background: invert if the image is mostly light
    if arr.mean() > 127:
        img = ImageOps.invert(img)
        arr = 255.0 - arr

    # Crop to the digit's bounding box (ignore faint noise)
    mask = arr > 0.2 * arr.max()
    if mask.any():
        ys, xs = np.where(mask)
        img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

    # Fit inside 20x20 keeping the aspect ratio (via an 80px working copy)
    w, h = img.size
    scale = 80.0 / max(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    if thicken:
        img = thicken_strokes(img)
    img = img.resize((max(1, round(img.size[0] / 4)), max(1, round(img.size[1] / 4))), Image.LANCZOS)

    # Place on a 28x28 canvas so the digit's CENTRE OF MASS sits at the centre,
    # exactly how MNIST itself was built (models are sensitive to small shifts)
    a = np.asarray(img, dtype=np.float32)
    ys, xs = np.indices(a.shape)
    total = a.sum() or 1.0
    cy, cx = (ys * a).sum() / total, (xs * a).sum() / total
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, (int(round(14 - cx)), int(round(14 - cy))))

    x = torch.tensor(np.asarray(canvas, dtype=np.float32) / 255.0)
    x = (x - MNIST_MEAN) / MNIST_STD
    return x.view(1, 1, 28, 28), canvas
