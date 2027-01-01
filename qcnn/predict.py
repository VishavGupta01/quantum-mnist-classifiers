"""Classify an image of a handwritten digit with the trained QCNN.

    python predict.py path/to/image.png [more images ...]
    python predict.py samples/*.png

Works with MNIST images and with your own photos/drawings; preprocess.py makes
them look like MNIST, then the same crop + 16x16 resize as training is applied.
"""

import sys
from pathlib import Path

import torch

from model import QCNN
from preprocess import load_image
from train import TRANSFORM

HERE = Path(__file__).parent


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model = QCNN()
    model.load_state_dict(torch.load(HERE / "qcnn_model.pt"))
    model.eval()

    for path in sys.argv[1:]:
        _, canvas = load_image(path)            # MNIST-style 28x28 PIL image
        x = TRANSFORM(canvas).unsqueeze(0)      # (1, 1, 16, 16) in [0, 1]
        with torch.no_grad():
            probs = model(x).exp()[0]
        top = torch.topk(probs, 3)
        guesses = ", ".join(f"{d.item()} ({p.item():.1%})" for p, d in zip(top.values, top.indices))
        print(f"{path}: predicted {top.indices[0].item()}   [top 3: {guesses}]")


if __name__ == "__main__":
    main()
