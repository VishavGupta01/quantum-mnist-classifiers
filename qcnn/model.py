"""A Quantum Convolutional Neural Network (QCNN), built from scratch in PennyLane.

No classical layers and no ready-made templates for the network itself: every
gate of the convolution and pooling blocks is written out by hand below.

Pipeline
--------
  28x28 image → crop the empty 4-pixel border (20x20) → downsample to 16x16 = 256 pixels
              → AMPLITUDE ENCODING: 256 pixel values become the 256 amplitudes
                of an 8-qubit state (2^8 = 256)
              → QCNN: [conv x3, POOL 8→4 qubits] → [conv x4]
              → measure 4 qubits → 16 outcome probabilities → first 10 = digits 0-9

Layer by layer (8 qubits, wires 0..7)
-------------------------------------
  Stage 1 (8 qubits)   CONV  ─ a 2-qubit block applied to neighbours
                              (0,1)(2,3)(4,5)(6,7) then (1,2)(3,4)(5,6)(7,0),
                              (see SHARE_WEIGHTS below for how weights are reused)
                       CONV  ─ more conv layers, each with its own weights
                       POOL  ─ qubits 1,3,5,7 pass information into 0,2,4,6
                              through controlled rotations and are then ignored
  Stage 2 (4 qubits)   CONV × N_CONV_STAGE2 on qubits 0,2,4,6
  Readout              probabilities of the 4 remaining qubits

The analogy with a classical CNN:
  conv block   ↔  convolution filter (acts on neighbouring qubits)
  pool block   ↔  pooling (halves the number of "pixels" = qubits)
  measurement  ↔  final dense/softmax layer
"""

import pennylane as qml
import torch
from torch import nn

N_QUBITS = 8
IMG_SIDE = 16          # 16 * 16 = 256 = 2 ** N_QUBITS amplitudes
N_CLASSES = 10
N_CONV_STAGE1 = 3
N_CONV_STAGE2 = 4
CONV_PARAMS = 15       # a general 2-qubit unitary needs 15 parameters
POOL_PARAMS = 2
SHARE_WEIGHTS = False  # True: one filter per conv layer (classic CNN weight sharing)
                       # False: every qubit pair gets its own filter (more expressive).
                       # In trials on 10-digit MNIST, False reached ~73% vs ~56% for True.

READOUT_WIRES = [0, 2, 4, 6]


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def conv_block(p, a, b):
    """Two-qubit 'filter': can represent ANY 2-qubit unitary (15 params).

    Single-qubit rotations on both qubits, three CNOTs with rotations in
    between, then single-qubit rotations again (the standard universal
    decomposition of a two-qubit gate).
    """
    qml.U3(p[0], p[1], p[2], wires=a)
    qml.U3(p[3], p[4], p[5], wires=b)
    qml.CNOT(wires=[b, a])
    qml.RZ(p[6], wires=a)
    qml.RY(p[7], wires=b)
    qml.CNOT(wires=[a, b])
    qml.RY(p[8], wires=b)
    qml.CNOT(wires=[b, a])
    qml.U3(p[9], p[10], p[11], wires=a)
    qml.U3(p[12], p[13], p[14], wires=b)


def conv_pairs(wires):
    """Neighbouring pairs in a brick pattern: (0,1)(2,3)... then (1,2)(3,4)...(last,first)."""
    n = len(wires)
    pairs = [(wires[i], wires[i + 1]) for i in range(0, n - 1, 2)]
    pairs += [(wires[i], wires[(i + 1) % n]) for i in range(1, n, 2)]
    return pairs


def conv_layer(p, wires):
    """Apply the conv block to every neighbouring pair.

    p has shape (15,) when weights are shared, or (n_pairs, 15) when not.
    """
    for k, (a, b) in enumerate(conv_pairs(wires)):
        conv_block(p if p.ndim == 1 else p[k], a, b)


def pool_block(p, sink, keep):
    """Pass information from `sink` into `keep`, after which `sink` is dropped.

    If sink is |1> → apply RZ(p0) to keep; if sink is |0> → apply RX(p1).
    This is the 'measure and conditionally rotate' idea, done coherently.
    """
    qml.CRZ(p[0], wires=[sink, keep])
    qml.PauliX(wires=sink)
    qml.CRX(p[1], wires=[sink, keep])


def pool_layer(p, wires):
    """Halve the qubits: odd positions are pooled into even positions."""
    for i in range(0, len(wires), 2):
        pool_block(p, sink=wires[i + 1], keep=wires[i])
    return wires[::2]


# --------------------------------------------------------------------------- #
# The full circuit
# --------------------------------------------------------------------------- #
dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def qcnn_circuit(images, conv1, pool1, conv2):
    # images: (batch, 256) non-negative pixel values
    qml.AmplitudeEmbedding(images, wires=range(N_QUBITS), normalize=True)

    wires = list(range(N_QUBITS))
    for layer in range(N_CONV_STAGE1):
        conv_layer(conv1[layer], wires)
    wires = pool_layer(pool1, wires)             # 8 → 4 qubits: [0, 2, 4, 6]

    for layer in range(N_CONV_STAGE2):
        conv_layer(conv2[layer], wires)

    return qml.probs(wires=READOUT_WIRES)        # 16 probabilities


class QCNN(nn.Module):
    def __init__(self):
        super().__init__()
        init = lambda *shape: nn.Parameter(torch.rand(*shape) * 2 * torch.pi)
        pos1 = () if SHARE_WEIGHTS else (len(conv_pairs(range(N_QUBITS))),)
        pos2 = () if SHARE_WEIGHTS else (len(conv_pairs(READOUT_WIRES)),)
        self.conv1 = init(N_CONV_STAGE1, *pos1, CONV_PARAMS)
        self.pool1 = init(POOL_PARAMS)
        self.conv2 = init(N_CONV_STAGE2, *pos2, CONV_PARAMS)

    def forward(self, images):
        """images: (batch, 1, 16, 16) in [0, 1]. Returns log-probabilities (batch, 10)."""
        flat = images.reshape(images.shape[0], -1).double() + 1e-8   # avoid an all-zero vector
        probs = qcnn_circuit(flat, self.conv1, self.pool1, self.conv2)
        probs = probs[:, :N_CLASSES]                                   # outcomes 0..9 = digits
        probs = probs / probs.sum(dim=1, keepdim=True)
        return torch.log(probs + 1e-10).float()


def draw():
    """Print the circuit (handy for understanding the structure)."""
    m = QCNN()
    x = torch.rand(1, 1, IMG_SIDE, IMG_SIDE)
    flat = x.reshape(1, -1).double()
    print(qml.draw(qcnn_circuit, max_length=140)(flat, m.conv1, m.pool1, m.conv2))


if __name__ == "__main__":
    draw()
