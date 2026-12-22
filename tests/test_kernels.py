"""Checks of qaio.kernels against direct matrix computations. Run: cd src && python -m pytest ../tests -q
(or python ../tests/test_kernels.py)."""
import itertools
import sys
from functools import reduce
from pathlib import Path

import numpy as np
from scipy.linalg import sqrtm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qaio.kernels import (Spectrum, gaussian_kernel, geometric_difference, huang_bound, m2_states,  # noqa: E402
                          pauli_expectations, spectral_bias_error, trace_normalise)

I2, Zm = np.eye(2), np.diag([1.0, -1.0])
Xm, Ym = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])


def _ry(a):
    return np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])


def _kron(*m):
    return reduce(np.kron, m)


def test_statevector_and_paulis():
    rng = np.random.default_rng(0)
    n, X = 3, rng.uniform(-3, 3, (4, 3))
    psi = m2_states(X, 0.7, layers=2)
    for i in range(4):
        phi, v = 0.7 * X[i], np.zeros(8, complex)
        v[0] = 1
        for _ in range(2):
            v = _kron(*[_ry(p) for p in phi]) @ v
            Hd = sum(phi[j] * phi[k] * np.diag(_kron(*[Zm if q in (j, k) else I2 for q in range(n)]))
                     for j, k in itertools.combinations(range(n), 2))
            v = np.exp(-0.5j * Hd) * v
        assert np.allclose(v, psi[i])
        ref = [np.vdot(v, _kron(*[P if q == j else I2 for q in range(n)]) @ v).real
               for P in (Xm, Ym, Zm) for j in range(n)]
        assert np.allclose(ref, pauli_expectations(psi[i:i + 1], n)[0])


def test_huang_bound_and_g():
    rng = np.random.default_rng(1)
    N, H = 80, 3
    F, Y = rng.normal(size=(N, 4)), rng.normal(size=(N, H))
    K = trace_normalise(gaussian_kernel(F, 0.3))
    sp, lam = Spectrum.of(K, Y), 0.01
    A = np.linalg.inv(K + lam * np.eye(N))
    direct = np.sqrt(lam ** 2 * np.trace(Y.T @ A @ A @ Y) / (N * H)) + np.sqrt(np.trace(Y.T @ A @ K @ A @ Y) / (N * H))
    assert np.isclose(direct, huang_bound(sp, lam))
    KQ = trace_normalise(gaussian_kernel(F, 2.0))
    g, l = geometric_difference(Spectrum.of(KQ, Y), sp)
    sQ, sC = np.real(sqrtm(KQ)), np.real(sqrtm(K))
    B = np.linalg.inv(K + l * np.eye(N))
    assert np.isclose(g, np.sqrt(np.linalg.norm(sQ @ sC @ B @ B @ sC @ sQ, 2)), rtol=1e-5)


def test_spectral_bias_limits():
    # a target entirely in the top mode of a kernel with one dominant eigenvalue is learned quickly
    rng = np.random.default_rng(2)
    N = 200
    u = rng.normal(size=N)
    u /= np.linalg.norm(u)
    K = trace_normalise(np.outer(u, u) * N + 1e-6 * np.eye(N))
    Y = (np.sqrt(N) * u)[:, None]
    sp = Spectrum.of(K, Y)
    assert spectral_bias_error(sp, 50, 1e-3) < 0.05 * np.mean(Y ** 2)


if __name__ == "__main__":
    test_statevector_and_paulis()
    test_huang_bound_and_g()
    test_spectral_bias_limits()
    print("all kernel tests passed")
