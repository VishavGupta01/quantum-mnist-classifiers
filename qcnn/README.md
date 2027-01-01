# Quantum Convolutional Neural Network (QCNN) from scratch (MNIST)

Classifies handwritten digits 0–9 with a **purely quantum** model: no
classical layers, and every gate of the convolution and pooling blocks is
written by hand in `model.py`. All 602 trainable parameters are gate angles.

```
28x28 image ─► crop border (20x20) ─► resize 16x16 = 256 pixels
            ─► AMPLITUDE ENCODING: 256 pixels → amplitudes of 8 qubits (2^8 = 256)
            ─► Stage 1 (8 qubits):  CONV ×3 ─► POOL 8→4 qubits
            ─► Stage 2 (4 qubits):  CONV ×4
            ─► measure 4 qubits → 16 outcome probabilities → outcomes 0-9 = digits
```

| Block | Classical CNN equivalent | How it's built |
|---|---|---|
| `conv_block` | a convolution filter | general 2-qubit unitary: U3 gates + 3 CNOTs + rotations (15 angles) |
| `conv_layer` | sliding the filter over the image | block applied to neighbours (0,1)(2,3)… then (1,2)(3,4)…(7,0) |
| `pool_block` | max/avg pooling | CRZ + X + CRX: one qubit hands its information to its neighbour and is then ignored |
| `probs` readout | softmax output | Born-rule probabilities of the 4 remaining qubits |

## Results (already trained, `qcnn_model.pt`)

| | |
|---|---|
| Dataset | MNIST via `torchvision` (55k train / 5k validation / 10k test) |
| Test accuracy | **82.5%** on all 10 digits (8 epochs, ~100 s each on CPU) |
| MNIST sample images (`samples/`) | 8 / 10 correct |
| Font-drawn digits (`../test_images/`) | 7 / 10 correct |

Full log: `train_log.txt`.

For comparison: random guessing is 10%, and the hybrid model in
`../hybrid_classifier` gets 98.8%. 82% is a solid result for a pure 8-qubit
model on 10 classes; published QCNN results on MNIST mostly report binary
tasks such as "0 vs 1".

## Use it

```bash
cd qcnn
../.venv/bin/python predict.py samples/digit_7_idx0.png
../.venv/bin/python predict.py path/to/your_photo.jpg
../.venv/bin/python model.py          # print the whole circuit
../.venv/bin/python train.py          # retrain (~14 min); --epochs, --lr
```

The confidences look low (often 20–50%) even when the answer is right. That's
expected: they are real quantum measurement probabilities spread over 16
outcomes, with no classical layer to sharpen them. The **highest** one is the
prediction.

## What I tried, and what I learned

Short trials on 6k images, 5 epochs:

| Variant | Accuracy |
|---|---|
| 2+3 conv layers, shared weights, full 28→16 resize | ~51% |
| + crop MNIST's empty border first | ~52% |
| 4+6 conv layers, shared weights | ~57% |
| **3+4 conv layers, separate weights per qubit pair** | **~73%** (82.5% after full training) |

1. **Weight sharing hurts here.** In a classical CNN one filter slides over the
   whole image, and that works because neighbouring pixels are spatially close.
   With amplitude encoding, the qubits hold *bits of the pixel address* (qubits
   0–3 = row bits, 4–7 = column bits), not nearby pixels. So different qubit pairs
   do different jobs and benefit from their own filters. Set `SHARE_WEIGHTS =
   True` in `model.py` to try the classic version.
2. **Position matters a lot.** The model has no built-in tolerance for shifts.
   Centring images by bounding box instead of centre of mass dropped accuracy from
   80% to 59%. That's why `preprocess.py` copies MNIST's exact centring procedure.

## Files

| File | What it does |
|---|---|
| `model.py` | conv/pool blocks, the circuit and the `QCNN` PyTorch module |
| `train.py` | training with a validation split and cosine LR decay; saves the best epoch |
| `predict.py` | classifies image files and shows the top-3 guesses |
| `preprocess.py` | turns any digit image into MNIST format |
