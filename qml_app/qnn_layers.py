"""Quantum circuits: data encodings, the variational ansatz and kernel states."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import reduce
from itertools import combinations, product

import pennylane as qml
import torch
from torch import nn


def rotation_encoding(x: torch.Tensor, n_qubits: int, layers: int) -> None:
    """Repeated RZ-RY-RX encoding of one feature per qubit (paper, Sec. 3.2.1)."""
    for _ in range(layers):
        for wire in range(n_qubits):
            qml.RZ(x[..., wire], wires=wire)
            qml.RY(x[..., wire], wires=wire)
            qml.RX(x[..., wire], wires=wire)


def ising_encoding(x: torch.Tensor, n_qubits: int, layers: int) -> None:
    """VQC encoding of release 1.0.0: RY angles, then fixed XX and ZZ entangling rings."""
    for wire in range(n_qubits):
        qml.RY(x[..., wire], wires=wire)
    for _ in range(layers):
        for gate in (qml.IsingXX, qml.IsingZZ):
            for wire in range(n_qubits):
                gate(math.pi / 2, wires=[wire, (wire + 1) % n_qubits])


VQC_ENCODINGS = {"rotation": rotation_encoding, "ising": ising_encoding}


def zz_feature_map(x: torch.Tensor, n_qubits: int, layers: int) -> None:
    """Second-order Pauli-Z evolution, identical to Qiskit's ``zz_feature_map``.

    Each layer applies H and P(2 x_i) to every qubit, then
    CNOT - P(2 (pi - x_i)(pi - x_j)) - CNOT to every pair i < j.
    """
    for _ in range(layers):
        for wire in range(n_qubits):
            qml.Hadamard(wires=wire)
            qml.PhaseShift(2 * x[..., wire], wires=wire)
        for i, j in combinations(range(n_qubits), 2):
            qml.CNOT(wires=[i, j])
            qml.PhaseShift(2 * (math.pi - x[..., i]) * (math.pi - x[..., j]), wires=j)
            qml.CNOT(wires=[i, j])


def angle_feature_map(x: torch.Tensor, n_qubits: int, layers: int) -> None:
    """Single RY angle encoding.

    ``layers`` is unused: without data re-uploading, further fixed gates cancel
    in the fidelity |<phi(x)|phi(y)>|^2, which equals prod_i cos^2((x_i - y_i) / 2).
    """
    del layers
    for wire in range(n_qubits):
        qml.RY(x[..., wire], wires=wire)


FEATURE_MAPS = {"zz": zz_feature_map, "adaptive": zz_feature_map, "angle": angle_feature_map}


def vqc_ansatz(x, weights, encoding: str, n_qubits: int, feature_layers: int) -> None:
    """Data encoding followed by hardware-efficient layers of rotations and CNOT rings."""
    VQC_ENCODINGS[encoding](x, n_qubits, feature_layers)
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))


def _rotations(angles: torch.Tensor) -> torch.Tensor:
    """Matrices of Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi), shape (..., 2, 2)."""
    phi, theta, omega = (angles / 2).unbind(-1)
    cosine, sine = torch.cos(theta), torch.sin(theta)
    entries = (
        cosine * torch.exp(-1j * (phi + omega)),
        -sine * torch.exp(1j * (phi - omega)),
        sine * torch.exp(1j * (omega - phi)),
        cosine * torch.exp(1j * (phi + omega)),
    )
    return torch.stack(entries, dim=-1).unflatten(-1, (2, 2))


def _cnot_ring(n_qubits: int, distance: int) -> torch.Tensor:
    """Row order of a register after CNOT(i, i + distance) on every qubit i in turn."""
    order = torch.arange(2**n_qubits)
    for control in range(n_qubits):
        control_bit = n_qubits - 1 - control
        target_bit = n_qubits - 1 - (control + distance) % n_qubits
        source = torch.arange(2**n_qubits)
        source = source ^ (((source >> control_bit) & 1) << target_bit)
        order = order[source]
    return order


class CircuitLayers(nn.Module):
    """Trainable part of the VQC: PennyLane's StronglyEntanglingLayers, then <Z_i> per qubit.

    The layers are one unitary for a whole batch of statevectors, and the data encoding before
    them has no trained parameters. Simulating them this way is exact and much faster than
    running the circuit gate by gate for every batch.
    """

    def __init__(self, n_layers: int, n_qubits: int) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.empty(n_layers, n_qubits, 3).uniform_(0, 2 * math.pi))
        distances = [layer % (n_qubits - 1) + 1 for layer in range(n_layers)]
        self.register_buffer("rings", torch.stack([_cnot_ring(n_qubits, d) for d in distances]))
        bits = torch.tensor(list(product((0, 1), repeat=n_qubits)))
        self.register_buffer("signs", 1.0 - 2.0 * bits)

    def unitary(self) -> torch.Tensor:
        total = None
        for rotations, ring in zip(_rotations(self.weights), self.rings, strict=True):
            layer = reduce(torch.kron, rotations.unbind(0))[ring]
            total = layer if total is None else layer @ total
        return total

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        final = states @ self.unitary().T
        return (final.real**2 + final.imag**2) @ self.signs


def build_state_circuit(
    feature_map: Callable[[torch.Tensor, int, int], None], n_qubits: int, layers: int
) -> qml.QNode:
    """QNode mapping a batch of inputs to the statevectors |phi(x)>."""
    device = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def state(x):
        feature_map(x, n_qubits, layers)
        return qml.state()

    return state
