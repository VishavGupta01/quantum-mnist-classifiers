# Quantum MNIST classifiers (PennyLane)

Two quantum image classifiers for handwritten digits 0–9, built with
[PennyLane](https://pennylane.ai) and PyTorch and trained on MNIST.
Both come with trained weights, so you can classify an image right away.

| Model | Folder | Quantum part | Parameters | Test accuracy (10,000 images) |
|---|---|---|---|---|
| Hybrid classical–quantum | [`hybrid_classifier/`](hybrid_classifier/) | 4-qubit circuit between a CNN and a linear layer | 46,426 (36 quantum) | **98.76%** |
| QCNN from scratch | [`qcnn/`](qcnn/) | the whole model: 8 qubits, no classical layers | 602 (all quantum) | **82.47%** |

Both run on PennyLane's exact simulator (`default.qubit`), not on quantum hardware.
Each folder's README explains the architecture, training and results.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

MNIST downloads automatically into `data/` the first time you train.

## Classify an image

```bash
cd hybrid_classifier
../.venv/bin/python predict.py samples/digit_7_idx0.png
../.venv/bin/python predict.py ../test_images/*.png
```

The same commands work in `qcnn/`. Images can be any size, dark-on-light or
light-on-dark; `preprocess.py` converts them to MNIST format (invert, crop, thicken
thin strokes, scale to 20×20, centre by centre of mass on a 28×28 canvas).

## Retrain

```bash
cd hybrid_classifier && ../.venv/bin/python train.py   # ~75 s on a laptop CPU
cd qcnn && ../.venv/bin/python train.py                # ~14 min on a laptop CPU
```

## Folder contents

| Path | Contents |
|---|---|
| `hybrid_classifier/` | model, training, prediction, preprocessing, trained weights, training log, sample images |
| `qcnn/` | the same for the QCNN; run `python model.py` to print the circuit |
| `test_images/` | 10 digits drawn in a handwriting font (dark ink on white), for testing non-MNIST input |
