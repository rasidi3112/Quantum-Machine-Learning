"""How much narrower is the ZZ kernel than the angle kernel near the origin?

For a small step u, 1 - K(0, u) is approximately u^T M u. The width of the kernel in a direction is
inversely proportional to the square root of u^T M u. For the angle kernel M = I/4.

Usage: python kernel_width.py
"""
from functools import reduce
from itertools import combinations, product

import numpy as np

BITS = np.array(list(product((0, 1), repeat=4)))
HADAMARD = reduce(np.kron, [np.array([[1, 1], [1, -1]]) / np.sqrt(2)] * 4)


def state(x: np.ndarray, repetitions: int) -> np.ndarray:
    """ZZFeatureMap on four qubits, written without a quantum library."""
    phases = 2 * BITS @ x
    for i, j in combinations(range(4), 2):
        phases = phases + 2 * (np.pi - x[i]) * (np.pi - x[j]) * (BITS[:, i] ^ BITS[:, j])
    psi = np.eye(16)[0].astype(complex)
    for _ in range(repetitions):
        psi = np.exp(1j * phases) * (HADAMARD @ psi)
    return psi


def metric(repetitions: int, step: float = 1e-4) -> np.ndarray:
    origin, unit = state(np.zeros(4), repetitions), np.eye(4) * step
    loss = lambda u: 1 - abs(np.vdot(origin, state(u, repetitions))) ** 2  # noqa: E731
    return np.array([[(loss(a + b) - loss(a - b)) / (4 * step**2) for b in unit] for a in unit])


if __name__ == "__main__":
    signless_laplacian = 2 * np.eye(4) + np.ones((4, 4))
    print("theory, one repetition, I + pi^2 Q:", np.linalg.eigvalsh(np.eye(4) + np.pi**2 * signless_laplacian).round(2))
    for repetitions in (1, 2):
        eigenvalues = np.linalg.eigvalsh(metric(repetitions))
        print(f"numerical, {repetitions} repetition(s):", eigenvalues.round(2),
              "| times narrower than the angle kernel:", np.sqrt(4 * eigenvalues).round(1))
