"""Classify an image of a handwritten digit with the trained hybrid model.

    python predict.py path/to/image.png [more images ...]
    python predict.py samples/*.png

Works with MNIST images and with your own photos/drawings (dark-on-light or
light-on-dark); see preprocess.py for how the image is prepared.
"""

import sys
from pathlib import Path

import torch

from model import HybridNet
from preprocess import load_image

HERE = Path(__file__).parent


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model = HybridNet()
    model.load_state_dict(torch.load(HERE / "hybrid_model.pt"))
    model.eval()

    for path in sys.argv[1:]:
        x, _ = load_image(path)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        top = torch.topk(probs, 3)
        guesses = ", ".join(f"{d.item()} ({p.item():.1%})" for p, d in zip(top.values, top.indices))
        print(f"{path}: predicted {top.indices[0].item()}   [top 3: {guesses}]")


if __name__ == "__main__":
    main()
