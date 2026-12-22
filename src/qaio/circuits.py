"""Batched statevector simulation of the quantum models' circuits (M1, M3, M4; M2 lives in kernels.py).

All circuits act on n <= 10 qubits and are simulated exactly, batched over windows. Conventions as in
qaio.kernels: qubit 0 is the most significant bit; angles phi = c * X with X = 2 arctan z.

Status: decided 2026-11-12 (design.py QUANTUM_MODELS, docs/design_proposal.md D1-D6). The constants below are
defaults only; depth, seed and coupling graph are tuned (quantum_models.MODELS).

  M1  re-uploading variational circuit: L x [encoding (trainable frequencies w * phi), trainable
      single-qubit rotations, trainable ZZ couplings]; variants "per_qubit" and "entangling"
      (data-dependent ZZ(phi_j phi_k) after the R_Y encoding).
  M3  QELM: R_Y encoding, then D fixed random layers (random SU(2) per qubit + all-to-all ZZ with
      random angles, scaled by the coupling scale s); readout <X_j>, <X_j X_k> (21 features for n = 6).
  M4  recurrent QRC: 4 memory qubits + 6 fresh input qubits; lags injected oldest first, each by
      R_Y on its own input qubit, followed by a fixed random evolution of memory + that input qubit;
      readout <X>, <XX> on the memory register (10 features).
  All three are read out in the X basis (READOUT_RY below; decided 2026-11-21).
"""
from __future__ import annotations

import itertools

import numpy as np

from qaio.kernels import apply_ry, apply_zz, z_signs, zero_state

M1_LAYERS = 2              # default only; L is tuned over DEPTH_GRID = (1, 2, 3) in Step 3
M3_DEPTH, M3_SEED = 2, 0   # defaults; D and seed tuned
M4_MEMORY, M4_DEPTH, M4_SEED = 4, 1, 0  # depth 1 fixed; seed tuned


# ---------------------------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------------------------
def rx(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def ry(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(a):
    return np.array([[np.exp(-0.5j * a), 0], [0, np.exp(0.5j * a)]])


def apply_1q(psi: np.ndarray, q: int, U: np.ndarray, n: int) -> np.ndarray:
    """Fixed 2x2 unitary U on qubit q for every window."""
    N = psi.shape[0]
    v = psi.reshape(N, 2 ** q, 2, 2 ** (n - q - 1))
    v = np.einsum("ab,ibj->iaj", U, v.reshape(N * 2 ** q, 2, -1)).reshape(N, 2 ** q, 2, -1)
    return v.reshape(N, 2 ** n)


def apply_ry_on(psi: np.ndarray, qubits: list[int], angles: np.ndarray, n: int) -> np.ndarray:
    """Data-dependent R_Y(angles[:, m]) on qubits[m]."""
    N = psi.shape[0]
    for m, q in enumerate(qubits):
        v = psi.reshape(N, 2 ** q, 2, 2 ** (n - q - 1))
        c = np.cos(angles[:, m] / 2)[:, None, None]
        s = np.sin(angles[:, m] / 2)[:, None, None]
        a0, a1 = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
        v[:, :, 0, :] = c * a0 - s * a1
        v[:, :, 1, :] = s * a0 + c * a1
        psi = v.reshape(N, 2 ** n)
    return psi


def apply_zz_pairs(psi: np.ndarray, pairs: list[tuple[int, int]], theta: np.ndarray, n: int) -> np.ndarray:
    """prod exp(-i/2 theta_p Z_j Z_k) over the given pairs; theta (P,) fixed or (N, P) per window."""
    z = z_signs(n)
    zz = np.stack([z[:, j] * z[:, k] for j, k in pairs], axis=0)      # (P, 2^n)
    phase = (theta[None, :] if theta.ndim == 1 else theta) @ zz
    return psi * np.exp(-0.5j * phase)


def z_zz_expectations(psi: np.ndarray, n: int, qubits: list[int] | None = None) -> np.ndarray:
    """<Z_j> and <Z_j Z_k> (j < k) on the given qubits (default all), from statevectors. Applied after
    to_readout_basis, these are the X-basis features <X_j>, <X_j X_k> of the circuit before the rotation."""
    qubits = list(range(n)) if qubits is None else qubits
    p = np.abs(psi) ** 2
    z = z_signs(n)[:, qubits]
    ez = p @ z
    combos = list(itertools.combinations(range(len(qubits)), 2))
    if not combos:
        return ez
    ezz = np.stack([p @ (z[:, a] * z[:, b]) for a, b in combos], axis=1)
    return np.concatenate([ez, ezz], axis=1)


# Readout (decided 2026-11-21): R_Y(-pi/2) on every measured qubit before the computational-basis
# measurement, i.e. <X_j>, <X_j X_k>. With a Z-basis readout the final ZZ (and RZ) gates of M1 and M3
# commute with the measured observables and did nothing (M1 with L = 1 and M3 with D = 1 were product-state
# models), and M4 never saw the most recent lag (it reaches the memory only through the final ZZ gates).
# R_Y is used rather than H so that the hardware circuits need no gate type beyond the validated rx/ry/rz/zz.
READOUT_RY = -np.pi / 2


def to_readout_basis(psi: np.ndarray, qubits, n: int) -> np.ndarray:
    U = ry(READOUT_RY)
    for q in qubits:
        psi = apply_1q(psi, q, U, n)
    return psi


# Coupling scale s of the fixed random reservoirs (M3, M4; decided 2026-11-21): ZZ angles uniform in
# [0, 2 pi s). s = 1 is maximally random (fast scrambling, concentration); smaller s keeps the dynamics
# closer to the identity (Xiong et al. 2025; Dao et al. 2026). Tuned like any other hyperparameter.
COUPLING_SCALES = (0.1, 0.3, 1.0)


def random_su2(rng) -> np.ndarray:
    a, b, c = rng.uniform(0, 2 * np.pi, 3)
    return rz(a) @ ry(b) @ rz(c)


# ---------------------------------------------------------------------------------------------
# M1: re-uploading variational circuit
# ---------------------------------------------------------------------------------------------
CONNECTIVITY = ("all", "ring")  # tuned for M1's trainable couplings and M3's reservoir (decided 2026-11-12)


def coupling_pairs(n: int, conn: str = "all") -> list[tuple[int, int]]:
    """Qubit pairs carrying two-qubit gates: all n(n-1)/2 pairs, or the n nearest neighbours on a ring."""
    if conn == "all":
        return list(itertools.combinations(range(n), 2))
    if conn == "ring":
        return [(j, (j + 1) % n) if j < (j + 1) % n else ((j + 1) % n, j) for j in range(n)]
    raise ValueError(conn)


def m1_n_params(n: int, layers: int = M1_LAYERS, conn: str = "all") -> int:
    """Per layer: n trainable frequencies, 3n single-qubit angles, one ZZ coupling per coupled pair."""
    return layers * (n + 3 * n + len(coupling_pairs(n, conn)))


def m1_states(X: np.ndarray, c: float, params: np.ndarray, variant: str = "per_qubit",
              layers: int = M1_LAYERS, conn: str = "all") -> np.ndarray:
    """conn applies to the trainable couplings; the data-dependent ZZ encoding of the entangling
    variant always uses all pairs (joint frequencies between every pair of lags)."""
    N, n = X.shape
    pairs = list(itertools.combinations(range(n), 2))
    cpairs = coupling_pairs(n, conn)
    P = len(cpairs)
    psi = zero_state(N, n)
    k = 0
    for _ in range(layers):
        w = params[k:k + n]; k += n
        phi = c * X * w[None, :]
        psi = apply_ry(psi, phi, n)
        if variant == "entangling":
            psi = apply_zz(psi, np.stack([phi[:, a] * phi[:, b] for a, b in pairs], axis=1), n)
        for q in range(n):
            psi = apply_1q(psi, q, rz(params[k + 2]) @ ry(params[k + 1]) @ rx(params[k]), n)
            k += 3
        psi = apply_zz_pairs(psi, cpairs, params[k:k + P], n); k += P
    return to_readout_basis(psi, range(n), n)      # state rotated for the X-basis readout


def m1_encoding_states(X: np.ndarray, c: float, variant: str = "per_qubit") -> np.ndarray:
    """Encoding block only (one layer, unit frequencies): for the encoding fidelity kernels."""
    N, n = X.shape
    phi = c * X
    psi = apply_ry(zero_state(N, n), phi, n)
    if variant == "entangling":
        pairs = list(itertools.combinations(range(n), 2))
        psi = apply_zz(psi, np.stack([phi[:, a] * phi[:, b] for a, b in pairs], axis=1), n)
    return psi


# ---------------------------------------------------------------------------------------------
# M3: QELM (memoryless reservoir)
# ---------------------------------------------------------------------------------------------
def m3_reservoir(n: int, depth: int = M3_DEPTH, seed: int = M3_SEED, conn: str = "all", s: float = 1.0) -> list:
    rng = np.random.default_rng(seed)
    pairs = coupling_pairs(n, conn)
    return [([random_su2(rng) for _ in range(n)], s * rng.uniform(0, 2 * np.pi, len(pairs))) for _ in range(depth)]


def m3_features(X: np.ndarray, c: float, depth: int = M3_DEPTH, seed: int = M3_SEED, conn: str = "all",
                s: float = 1.0) -> np.ndarray:
    N, n = X.shape
    pairs = coupling_pairs(n, conn)
    psi = apply_ry(zero_state(N, n), c * X, n)
    for us, th in m3_reservoir(n, depth, seed, conn, s):
        for q, U in enumerate(us):
            psi = apply_1q(psi, q, U, n)
        psi = apply_zz_pairs(psi, pairs, th, n)
    return z_zz_expectations(to_readout_basis(psi, range(n), n), n)


# ---------------------------------------------------------------------------------------------
# M4: recurrent QRC with fresh input qubits
# ---------------------------------------------------------------------------------------------
def m4_features(X: np.ndarray, c: float, memory: int = M4_MEMORY, depth: int = M4_DEPTH,
                seed: int = M4_SEED, oldest_first_cols: list[int] | None = None, s: float = 1.0) -> np.ndarray:
    """X columns are the lags in increasing lag order (lag 1 first); injection is oldest first."""
    N, d = X.shape
    n = memory + d
    order = oldest_first_cols if oldest_first_cols is not None else list(range(d))[::-1]
    rng = np.random.default_rng(seed)
    psi = zero_state(N, n)
    for step, col in enumerate(order):
        q_in = memory + step
        psi = apply_ry_on(psi, [q_in], c * X[:, [col]], n)
        block = list(range(memory)) + [q_in]
        pairs = list(itertools.combinations(block, 2))
        for _ in range(depth):
            for q in block:
                psi = apply_1q(psi, q, random_su2(rng), n)
            psi = apply_zz_pairs(psi, pairs, s * rng.uniform(0, 2 * np.pi, len(pairs)), n)
    return z_zz_expectations(to_readout_basis(psi, range(memory), n), n, list(range(memory)))
