"""Kernel infrastructure for the kernel-based indicators (P1, P2; concentration, alignment and effective rank kept as utilities, not used in the study).

Contents
  * batched statevector simulation of the encodings (n = 6 qubits, 64 amplitudes per window):
    R_Y layers, data-dependent ZZ phases, single-qubit Pauli expectations;
  * the projected quantum kernel of M2 (Huang et al. 2021): Gaussian kernel on the single-qubit
    reduced states, i.e. on the 3n features <X_j>, <Y_j>, <Z_j>;
  * classical kernels: linear and Gaussian on Huang's bandwidth grid, on the encoded inputs X and on
    the unsquashed standardised inputs z (the classical side is not bound to the angle range);
  * one eigendecomposition per kernel (Spectrum), from which all spectral quantities follow:
      - Huang's regularised prediction-error bound B_{K,lambda} (SI Thm 1, Eq. S133)  -> P1
      - regularised geometric difference g_gen (SI S112-S113; utility only, not used in the study)
      - spectral-bias predicted error E_g (Bordelon et al. 2020; Canatar et al. 2021)   -> P2
      - kernel concentration (off-diagonal variance), kernel-target alignment, effective rank.
Conventions: kernels are trace-normalised (tr K = N); bitstring / qubit order: qubit 0 is the most
significant bit (leftmost character), as in qaio.execution.

M2 feature map: 2 layers of [R_Y(phi_j); ZZ(phi_j phi_k) all pairs] (decided 2026-11-12). The bandwidth grid used by
the study is classical_refs.C_GRID; C_GRID here is only the default of quantum_kernels() for quick checks.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

# Huang et al. (2021) SI grids
LAMBDA_GRID = (1e-5, 1e-4, 1e-3, 0.01, 0.025, 0.05, 0.1)          # Eq. S114
GAMMA_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)  # Eq. S115, x 1/(d Var[x])
G_TRA_MAX = 0.045                                                   # Eq. S113
# default for quick checks only; the study uses classical_refs.C_GRID = (0.125, 0.25, 0.5, 1.0)
C_GRID = (0.25, 0.5, 1.0)
M2_LAYERS = 2


# ---------------------------------------------------------------------------------------------
# Statevector simulation (batched over windows)
# ---------------------------------------------------------------------------------------------
def zero_state(N: int, n: int) -> np.ndarray:
    psi = np.zeros((N, 2 ** n), dtype=np.complex128)
    psi[:, 0] = 1.0
    return psi


def apply_ry(psi: np.ndarray, angles: np.ndarray, n: int) -> np.ndarray:
    """R_Y(angles[:, j]) on every qubit j. psi (N, 2^n), angles (N, n)."""
    N = psi.shape[0]
    for j in range(n):
        v = psi.reshape(N, 2 ** j, 2, 2 ** (n - j - 1))
        c = np.cos(angles[:, j] / 2)[:, None, None]
        s = np.sin(angles[:, j] / 2)[:, None, None]
        a0, a1 = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
        v[:, :, 0, :] = c * a0 - s * a1
        v[:, :, 1, :] = s * a0 + c * a1
        psi = v.reshape(N, 2 ** n)
    return psi


def z_signs(n: int) -> np.ndarray:
    """(2^n, n) array of Z eigenvalues (+1 for bit 0, -1 for bit 1); qubit 0 = most significant bit."""
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    return 1.0 - 2.0 * bits


def apply_zz(psi: np.ndarray, theta: np.ndarray, n: int) -> np.ndarray:
    """prod_{j<k} exp(-i/2 theta_jk Z_j Z_k); theta (N, n(n-1)/2) in itertools.combinations order."""
    z = z_signs(n)
    pairs = list(itertools.combinations(range(n), 2))
    zz = np.stack([z[:, j] * z[:, k] for j, k in pairs], axis=0)      # (P, 2^n)
    phase = theta @ zz                                                  # (N, 2^n)
    return psi * np.exp(-0.5j * phase)


def m2_states(X: np.ndarray, c: float, layers: int = M2_LAYERS) -> np.ndarray:
    """M2 feature map (decided 2026-11-12): layers x [R_Y(phi_j) on all qubits; ZZ(phi_j phi_k) all pairs],
    phi = c * X (X = 2 arctan z in (-pi, pi)). Re-uploading R_Y between ZZ layers keeps layers from
    commuting."""
    N, n = X.shape
    phi = c * np.asarray(X, float)
    pairs = list(itertools.combinations(range(n), 2))
    theta = np.stack([phi[:, j] * phi[:, k] for j, k in pairs], axis=1)
    psi = zero_state(N, n)
    for _ in range(layers):
        psi = apply_ry(psi, phi, n)
        psi = apply_zz(psi, theta, n)
    return psi


def pauli_expectations(psi: np.ndarray, n: int) -> np.ndarray:
    """(N, 3n): [<X_0..X_{n-1}>, <Y_0..>, <Z_0..>] from statevectors."""
    N = psi.shape[0]
    ex, ey, ez = (np.zeros((N, n)) for _ in range(3))
    for j in range(n):
        v = psi.reshape(N, 2 ** j, 2, 2 ** (n - j - 1))
        a0, a1 = v[:, :, 0, :], v[:, :, 1, :]
        cross = (np.conj(a0) * a1).sum(axis=(1, 2))
        ex[:, j] = 2 * cross.real
        ey[:, j] = 2 * cross.imag
        ez[:, j] = (np.abs(a0) ** 2 - np.abs(a1) ** 2).sum(axis=(1, 2))
    return np.concatenate([ex, ey, ez], axis=1)


def projected_features(X: np.ndarray, c: float, layers: int = M2_LAYERS) -> np.ndarray:
    return pauli_expectations(m2_states(X, c, layers), X.shape[1])


def fidelity_kernel(psi: np.ndarray) -> np.ndarray:
    G = psi.conj() @ psi.T
    return np.abs(G) ** 2


# ---------------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------------
def sqdist(F: np.ndarray) -> np.ndarray:
    s = (F ** 2).sum(1)
    return np.maximum(s[:, None] + s[None, :] - 2 * F @ F.T, 0.0)


def gamma_grid(F: np.ndarray) -> list[float]:
    """Huang SI Eq. S115: gamma = factor / (d * Var[x_ik]), Var over all coordinates and points."""
    v = float(np.var(F))
    return [g / (F.shape[1] * v) for g in GAMMA_FACTORS] if v > 0 else []


def gaussian_kernel(F: np.ndarray, gamma: float, D2: np.ndarray | None = None) -> np.ndarray:
    return np.exp(-gamma * (sqdist(F) if D2 is None else D2))


def linear_kernel(F: np.ndarray) -> np.ndarray:
    return F @ F.T


def trace_normalise(K: np.ndarray) -> np.ndarray:
    tr = np.trace(K)
    return K * (K.shape[0] / tr) if tr > 0 else K


def classical_kernels(X: np.ndarray, inputs=("X", "z")) -> dict[str, np.ndarray]:
    """Linear and Gaussian kernels (Huang grid), trace-normalised, on the encoded inputs X and on the
    unsquashed standardised inputs z = tan(X/2): the classical side is not restricted to the angle range
    that the quantum encoding needs (decided 2026-11-12). Names: linear, gauss_<f> (on X);
    linear_z, gauss_z_<f> (on z)."""
    out = {}
    for inp in inputs:
        F = np.tan(np.asarray(X, float) / 2) if inp == "z" else np.asarray(X, float)
        sfx = "_z" if inp == "z" else ""
        out[f"linear{sfx}"] = trace_normalise(linear_kernel(F))
        D2 = sqdist(F)
        for f, g in zip(GAMMA_FACTORS, gamma_grid(F)):
            out[f"gauss{sfx}_{f:g}"] = trace_normalise(np.exp(-g * D2))
    return out


def quantum_kernels(X: np.ndarray, c_grid=C_GRID, layers: int = M2_LAYERS) -> dict[str, np.ndarray]:
    """Projected quantum kernels of M2 over (c, gamma); trace-normalised."""
    out = {}
    for c in c_grid:
        F = projected_features(X, c, layers)
        D2 = sqdist(F)
        for f, g in zip(GAMMA_FACTORS, gamma_grid(F)):
            out[f"pq_c{c:g}_{f:g}"] = trace_normalise(np.exp(-g * D2))
    return out


# ---------------------------------------------------------------------------------------------
# Spectra and spectral quantities
# ---------------------------------------------------------------------------------------------
@dataclass
class Spectrum:
    """Eigendecomposition of a trace-normalised Gram matrix and the target projections."""
    eta: np.ndarray       # (N,) eigenvalues of K, descending, clipped at 0
    U: np.ndarray         # (N, N) eigenvectors (columns)
    R2: np.ndarray        # (N,) ||u_k^T Y||^2 summed over the H outputs
    N: int
    H: int

    @classmethod
    def of(cls, K: np.ndarray, Y: np.ndarray) -> "Spectrum":
        w, U = np.linalg.eigh((K + K.T) / 2)
        order = np.argsort(w)[::-1]
        w, U = np.clip(w[order], 0, None), U[:, order]
        R = U.T @ Y
        return cls(eta=w, U=U, R2=(R ** 2).sum(1), N=K.shape[0], H=Y.shape[1])

    def sqrtm(self) -> np.ndarray:
        return (self.U * np.sqrt(self.eta)) @ self.U.T


def huang_bound(sp: Spectrum, lam: float) -> float:
    """B_{K,lambda} = sqrt(lam^2 tr[Y'(K+lam I)^-2 Y]/(NH)) + sqrt(tr[Y'(K+lam I)^-1 K (K+lam I)^-1 Y]/(NH))."""
    d = (sp.eta + lam) ** 2
    train = (lam ** 2 / d * sp.R2).sum()
    s = (sp.eta / d * sp.R2).sum()
    return float(np.sqrt(train / (sp.N * sp.H)) + np.sqrt(s / (sp.N * sp.H)))


def min_huang_bound(sp: Spectrum, lambdas=LAMBDA_GRID) -> tuple[float, float]:
    """min over lambda (Huang SI Sec. 6A: choose lambda minimising training + generalisation term)."""
    vals = [(huang_bound(sp, l), l) for l in lambdas]
    return min(vals)


def geometric_difference(spQ: Spectrum, spC: Spectrum, lambdas=LAMBDA_GRID) -> tuple[float, float]:
    """Regularised g_gen(C||Q) at the largest lambda with g_tra < G_TRA_MAX (Huang SI S112-S113).
    Kept as a tested utility; NOT used in the study (decided 2026-11-16: with labels, the label-aware
    ratio of P1 makes g redundant).
    Returns (g_gen, lambda); (nan, nan) if no lambda satisfies the training-error condition."""
    sQ = spQ.sqrtm()
    A = sQ @ spC.U                                                     # sqrt(KQ) U_C
    best = (np.nan, np.nan)
    for lam in sorted(lambdas):
        d = (spC.eta + lam) ** 2
        g_tra = lam * np.sqrt(max(np.linalg.eigvalsh((A / d) @ A.T)[-1], 0.0))
        if g_tra < G_TRA_MAX:
            Mg = (A * (spC.eta / d)) @ A.T
            best = (float(np.sqrt(max(np.linalg.eigvalsh(Mg)[-1], 0.0))), lam)
    return best


def spectral_bias_error(sp: Spectrum, p: int, lam: float) -> float:
    """Predicted generalisation error of kernel ridge regression with p samples (Canatar et al. 2021):
        kappa = lam + kappa * sum_k eta_k / (p eta_k + kappa)
        gamma = sum_k p eta_k^2 / (p eta_k + kappa)^2
        E_g   = 1/(1 - gamma) * sum_k kappa^2 v_k^2 / (p eta_k + kappa)^2
    with Mercer eigenvalues eta_k = eig(K)/N (sum = 1 for tr K = N) and target power
    v_k^2 = ||u_k^T Y||^2 / (N H) (sum = mean square of the targets). No separate noise term:
    unpredictable components appear as power spread over the tail modes."""
    eta = sp.eta / sp.N
    v2 = sp.R2 / (sp.N * sp.H)

    def F(k):
        return k - lam - k * np.sum(eta / (p * eta + k))
    hi = lam + eta.sum() + 1e-12
    kappa = brentq(F, max(lam, 1e-15), hi * 1.01 + 1e-9) if F(hi * 1.01 + 1e-9) > 0 else hi
    denom = (p * eta + kappa) ** 2
    gamma = np.sum(p * eta ** 2 / denom)
    return float(np.sum(kappa ** 2 * v2 / denom) / max(1.0 - gamma, 1e-12))


def min_spectral_bias_error(sp: Spectrum, p: int, lambdas=LAMBDA_GRID) -> tuple[float, float]:
    return min((spectral_bias_error(sp, p, l), l) for l in lambdas)


def offdiag_variance(K: np.ndarray) -> float:
    """Kernel concentration (Thanasilp et al. 2024): variance of off-diagonal entries (un-normalised K)."""
    iu = np.triu_indices(K.shape[0], 1)
    return float(np.var(K[iu]))


def kernel_target_alignment(K: np.ndarray, Y: np.ndarray) -> float:
    """<K, Y Y'>_F / (||K||_F ||Y Y'||_F) (Cristianini et al. 2002), multi-output via Y Y'."""
    T = Y @ Y.T
    return float((K * T).sum() / (np.linalg.norm(K) * np.linalg.norm(T)))


def effective_rank(sp: Spectrum) -> float:
    """exp(entropy of the normalised eigenvalue distribution) (Roy & Vetterli 2007)."""
    p = sp.eta / sp.eta.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))
