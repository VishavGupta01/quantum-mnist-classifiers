"""Train the hybrid classical-quantum MNIST classifier.

    python train.py                 # full training (default settings)
    python train.py --epochs 1      # quicker run

Saves the trained weights to hybrid_model.pt and a few test images to samples/.
"""

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import HybridNet
from preprocess import MNIST_MEAN, MNIST_STD

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def save_samples(n=10):
    """Save some raw test images as PNGs so predict.py can be tried right away."""
    out = HERE / "samples"
    out.mkdir(exist_ok=True)
    raw = datasets.MNIST(DATA_DIR, train=False, download=True)
    seen = set()
    for i in range(len(raw)):
        img, label = raw[i]
        if label not in seen:
            img.save(out / f"digit_{label}_idx{i}.png")
            seen.add(label)
        if len(seen) == n:
            break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    torch.manual_seed(0)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))])
    # Augmentation: small random rotations/shifts/zooms so the model copes with
    # real-world digits that aren't perfectly centred or upright like MNIST
    train_tf = transforms.Compose([
        transforms.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=8),
        tf,
    ])
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=train_tf)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256)

    model = HybridNet()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    n_q = sum(p.numel() for p in model.quantum.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_all} total, {n_q} of them inside the quantum circuit")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * len(y)
            seen += len(y)
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step:4d}/{len(train_loader)}  loss {running / seen:.4f}", flush=True)
        acc = evaluate(model, test_loader)
        print(f"Epoch {epoch}: train loss {running / seen:.4f}  test accuracy {acc:.2%}  ({time.time() - t0:.0f}s)", flush=True)

    torch.save(model.state_dict(), HERE / "hybrid_model.pt")
    save_samples()
    print(f"Saved model to {HERE / 'hybrid_model.pt'} and sample images to {HERE / 'samples'}")


if __name__ == "__main__":
    main()
