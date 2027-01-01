# Hybrid Classical–Quantum Image Classifier (MNIST)

Classifies handwritten digits 0–9. A classical CNN extracts features, a
4-qubit PennyLane circuit processes them, and a small linear layer gives the
final answer. Everything is trained together with PyTorch.

```
image 28x28 ─► CNN (conv-pool-conv-pool-dense) ─► 4 angles
            ─► QUANTUM LAYER: AngleEmbedding + 3 StronglyEntanglingLayers ─► 4 x <Z>
            ─► Linear(4 → 10) ─► digit
```

## Results (already trained, `hybrid_model.pt`)

| | |
|---|---|
| Dataset | MNIST via `torchvision` (60k train / 10k test) |
| Test accuracy | **98.8%** (8 epochs, ~9 s each on CPU) |
| Parameters | 46,426 total, 36 of them are quantum gate angles |
| MNIST sample images (`samples/`) | 10 / 10 correct |
| Font-drawn digits, dark ink on white (`../test_images/`) | 9 / 10 correct (miss: the 6, read as 8 at 51% vs 6 at 39%) |

Full log: `train_log.txt`.

## Use it

From the `PennyLane` folder:

```bash
cd hybrid_classifier
../.venv/bin/python predict.py samples/digit_7_idx0.png
../.venv/bin/python predict.py path/to/your_photo.jpg
../.venv/bin/python predict.py samples/*.png ../test_images/*.png
```

Your own images can be any size, either dark-on-light or light-on-dark.
`preprocess.py` makes them look like MNIST: it inverts if needed, crops to the
digit, thickens thin pen strokes, scales the digit into a 20x20 box and places
its centre of mass at the centre of a 28x28 canvas (exactly how MNIST was made). Best results: one digit, thick stroke, plain background.

Retrain (~75 s):

```bash
../.venv/bin/python train.py            # --epochs, --lr, --batch-size
```

## Files

| File | What it does |
|---|---|
| `model.py` | The hybrid network; the quantum circuit is a `qml.qnn.TorchLayer` |
| `train.py` | Trains with data augmentation, saves `hybrid_model.pt` and `samples/` |
| `predict.py` | Classifies image files and shows the top-3 guesses |
| `preprocess.py` | Turns any digit image into MNIST format |

## An honest note on "quantum"

The classical CNN does most of the work. The quantum circuit is a 4-qubit
bottleneck in the middle: all information about the digit has to pass through
4 expectation values. This is the standard "dressed quantum circuit" setup used
in hybrid QML. It shows how to put a trainable quantum layer inside a real
network, but it doesn't claim a quantum advantage. To see a model where the
quantum circuit does *all* the work, look at `../qcnn`.
