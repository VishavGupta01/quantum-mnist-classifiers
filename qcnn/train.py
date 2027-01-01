"""Train the from-scratch QCNN on MNIST (all 10 digits).

    python train.py                 # full training (default settings)
    python train.py --epochs 2      # quicker run

55k images train, 5k images validate (the best epoch is kept), the 10k MNIST
test images give the final score. Saves qcnn_model.pt and samples/*.png.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import IMG_SIDE, QCNN

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"

# 28x28 → drop the empty border → 16x16 (pixel values stay in [0, 1])
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.CenterCrop(20),
    transforms.Resize((IMG_SIDE, IMG_SIDE), antialias=True),
])


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def save_samples(n=10):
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
    p.add_argument("--lr", type=float, default=0.01)
    args = p.parse_args()

    torch.manual_seed(0)
    full = datasets.MNIST(DATA_DIR, train=True, download=True, transform=TRANSFORM)
    perm = torch.randperm(len(full)).tolist()
    train_set, val_set = Subset(full, perm[5000:]), Subset(full, perm[:5000])
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=TRANSFORM)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=500)
    test_loader = DataLoader(test_set, batch_size=500)

    model = QCNN()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader))
    print(f"Trainable parameters (all quantum gate angles): {sum(p.numel() for p in model.parameters())}")

    best_val, path = 0.0, HERE / "qcnn_model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            opt.zero_grad()
            loss = F.nll_loss(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(y)
            seen += len(y)
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step:4d}/{len(train_loader)}  loss {running / seen:.4f}", flush=True)
        val = evaluate(model, val_loader)
        marker = ""
        if val > best_val:
            best_val, marker = val, "  ← best, saved"
            torch.save(model.state_dict(), path)
        print(f"Epoch {epoch}: train loss {running / seen:.4f}  val accuracy {val:.2%}  "
              f"({time.time() - t0:.0f}s){marker}", flush=True)

    model.load_state_dict(torch.load(path))
    print(f"\nFinal TEST accuracy (10,000 unseen images): {evaluate(model, test_loader):.2%}")
    save_samples()
    print(f"Saved model to {path} and sample images to {HERE / 'samples'}")


if __name__ == "__main__":
    main()
