"""Brute-force checks of qaio.circuits (explicit Kronecker products on small systems)."""
import itertools
import sys
from functools import reduce
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qaio.circuits import (m1_n_params, m1_states, m3_features, m3_reservoir, m4_features, random_su2,  # noqa: E402
                           rx, ry, rz)

I2, Zm = np.eye(2), np.diag([1.0, -1.0])


def _kron(*m):
    return reduce(np.kron, m)


def _op(n, q, U):
    return _kron(*[U if k == q else I2 for k in range(n)])


def _zz(n, pairs, th):
    d = sum(t * np.diag(_kron(*[Zm if k in p else I2 for k in range(n)])) for p, t in zip(pairs, th))
    return np.diag(np.exp(-0.5j * d))


def _zexp(v, n, qs):
    out = [np.vdot(v, _op(n, q, Zm) @ v).real for q in qs]
    out += [np.vdot(v, _op(n, a, Zm) @ _op(n, b, Zm) @ v).real for a, b in itertools.combinations(qs, 2)]
    return np.array(out)


def test_m3():
    from qaio.circuits import coupling_pairs
    rng = np.random.default_rng(0)
    n, X = 4, rng.uniform(-3, 3, (3, 4))
    for conn in ("all", "ring"):
        _check_m3(n, X, conn, coupling_pairs(n, conn))


def _check_m3(n, X, conn, pairs):
    feats = m3_features(X, 0.8, depth=2, seed=5, conn=conn)
    for i in range(len(X)):
        v = np.zeros(2 ** n, complex); v[0] = 1
        v = _kron(*[ry(a) for a in 0.8 * X[i]]) @ v
        for us, th in m3_reservoir(n, 2, 5, conn):
            for q, U in enumerate(us):
                v = _op(n, q, U) @ v
            v = _zz(n, pairs, th) @ v
        v = _kron(*[ry(-np.pi / 2)] * n) @ v                     # X-basis readout
        assert np.allclose(_zexp(v, n, list(range(n))), feats[i])


def test_m4():
    rng = np.random.default_rng(1)
    mem, d, X = 1, 2, rng.uniform(-3, 3, (2, 2))
    feats = m4_features(X, 0.7, memory=mem, depth=1, seed=3)
    n = mem + d
    for i in range(2):
        r = np.random.default_rng(3)
        v = np.zeros(2 ** n, complex); v[0] = 1
        for step, col in enumerate([1, 0]):
            q_in = mem + step
            v = _op(n, q_in, ry(0.7 * X[i, col])) @ v
            block = list(range(mem)) + [q_in]
            for q in block:
                v = _op(n, q, random_su2(r)) @ v
            pairs = list(itertools.combinations(block, 2))
            v = _zz(n, pairs, r.uniform(0, 2 * np.pi, len(pairs))) @ v
        for q in range(mem):
            v = _op(n, q, ry(-np.pi / 2)) @ v                    # X-basis readout on the memory
        assert np.allclose(_zexp(v, n, list(range(mem))), feats[i])


def test_m1():
    rng = np.random.default_rng(2)
    n, X = 2, rng.uniform(-3, 3, (2, 2))
    params = rng.uniform(-1, 1, m1_n_params(n, 1))
    psi = m1_states(X, 0.6, params, "entangling", layers=1)
    for i in range(2):
        w, ang, th = params[:2], params[2:8], params[8:9]
        phi = 0.6 * X[i] * w
        v = np.zeros(4, complex); v[0] = 1
        v = _kron(ry(phi[0]), ry(phi[1])) @ v
        v = _zz(n, [(0, 1)], [phi[0] * phi[1]]) @ v
        v = _kron(*[rz(ang[3 * q + 2]) @ ry(ang[3 * q + 1]) @ rx(ang[3 * q]) for q in range(2)]) @ v
        v = _zz(n, [(0, 1)], th) @ v
        v = _kron(ry(-np.pi / 2), ry(-np.pi / 2)) @ v           # X-basis readout
        assert np.allclose(v, psi[i])


def test_no_wasted_final_layer():
    """X-basis readout (2026-11-21): every lag reaches the features of M1 (L=1), M3 (D=1) and M4, and the
    final coupling layer matters, so L=1 / D=1 are not product-state models."""
    from qaio.circuits import z_zz_expectations
    rng = np.random.default_rng(4)
    n, X = 6, rng.uniform(-2, 2, (64, 6))
    p = rng.uniform(-1, 1, m1_n_params(n, 1))
    p[:n] = 1.0                                                   # encoding frequencies at their initial value
    f_m1 = lambda X_: z_zz_expectations(m1_states(X_, 0.7, p, "per_qubit", layers=1), n)  # noqa: E731
    f_m3 = lambda X_: m3_features(X_, 0.7, depth=1, seed=1, conn="all")                  # noqa: E731
    f_m4 = lambda X_: m4_features(X_, 0.7, seed=1)                                         # noqa: E731
    for f in (f_m1, f_m3, f_m4):
        base = f(X)
        for j in range(n):
            Xj = X.copy(); Xj[:, j] += 0.5
            assert np.abs(f(Xj) - base).max() > 1e-3, f"lag column {j} does not reach the features"
    # changing the last trainable ZZ couplings of M1 (L=1) changes the features
    q = p.copy(); q[-15:] += 0.7
    assert np.abs(z_zz_expectations(m1_states(X, 0.7, q, "per_qubit", layers=1), n) - f_m1(X)).max() > 1e-3
    # M3 (D=1): the coupling scale changes the features (it did not with the Z-basis readout)
    assert np.abs(m3_features(X, 0.7, depth=1, seed=1, s=0.1) - f_m3(X)).max() > 1e-3


if __name__ == "__main__":
    test_m3(); test_m4(); test_m1()
    print("all circuit tests passed")
