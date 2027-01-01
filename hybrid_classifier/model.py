"""Hybrid classical-quantum network for MNIST digit classification.

    image (1x28x28)
        │
    ┌───▼──────────────────────────┐
    │ CLASSICAL CNN feature extractor│  conv → pool → conv → pool → dense
    └───┬──────────────────────────┘
        │  N_QUBITS numbers (squashed to angles in [-π/2, π/2])
    ┌───▼──────────────────────────┐
    │ QUANTUM LAYER (PennyLane)     │  AngleEmbedding → StronglyEntanglingLayers
    │                               │  → <Z> on every qubit
    └───┬──────────────────────────┘
        │  N_QUBITS expectation values in [-1, 1]
    ┌───▼──────────────────────────┐
    │ CLASSICAL linear head         │  → 10 class scores (digits 0-9)
    └──────────────────────────────┘

The quantum layer is a `qml.qnn.TorchLayer`, so PyTorch trains its rotation
angles together with the classical weights using ordinary backpropagation.
"""

import math

import pennylane as qml
import torch
from torch import nn

N_QUBITS = 4
N_QLAYERS = 3
N_CLASSES = 10

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    # 1. encode the classical features as rotation angles
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
    # 2. trainable, entangling variational layers
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    # 3. read out one number per qubit
    return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]


class HybridNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5),   # 28 → 24
            nn.ReLU(),
            nn.MaxPool2d(2),                   # 24 → 12
            nn.Conv2d(16, 32, kernel_size=5),  # 12 → 8
            nn.ReLU(),
            nn.MaxPool2d(2),                   # 8 → 4
            nn.Flatten(),                      # 32 * 4 * 4 = 512
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, N_QUBITS),
        )
        weight_shapes = {"weights": (N_QLAYERS, N_QUBITS, 3)}
        self.quantum = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        self.head = nn.Linear(N_QUBITS, N_CLASSES)

    def forward(self, x):
        angles = torch.tanh(self.features(x)) * (math.pi / 2)
        q_out = self.quantum(angles)
        return self.head(q_out)
