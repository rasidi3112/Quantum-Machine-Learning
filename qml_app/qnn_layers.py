"""Quantum circuits: data encodings, the variational ansatz and kernel states."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import combinations

import pennylane as qml
import torch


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


def build_variational_circuit(
    encoding: str, n_qubits: int, feature_layers: int, variational_layers: int, shots: int | None
) -> tuple[qml.QNode, dict[str, tuple[int, ...]]]:
    """QNode returning <Z_i> of every qubit after the VQC circuit."""
    device = qml.device("default.qubit", wires=n_qubits)

    def circuit(inputs, weights):
        vqc_ansatz(inputs, weights, encoding, n_qubits, feature_layers)
        return [qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits)]

    diff_method = "backprop" if shots is None else "parameter-shift"
    qnode = qml.QNode(circuit, device, interface="torch", diff_method=diff_method)
    if shots is not None:
        qnode = qml.set_shots(qnode, shots=shots)
    return qnode, {"weights": (variational_layers, n_qubits, 3)}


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
