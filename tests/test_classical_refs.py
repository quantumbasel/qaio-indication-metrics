"""Checks of qaio.classical_refs: leave-one-out ridge formula and the tensor Fourier kernel."""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qaio.classical_refs import MATCHED_TWINS, MODELS, _loo_mse, fit_tensor_fourier, ridge, sample_trials, to_z  # noqa: E402


def test_loo_matches_brute_force():
    rng = np.random.default_rng(0)
    F, Y, lam = rng.normal(size=(40, 5)), rng.normal(size=(40, 2)), 0.1
    errs = []
    for i in range(40):
        m = np.arange(40) != i
        # brute force with the same centring convention: centre on the full-sample means
        fm, ym = F.mean(0), Y.mean(0)
        Fc, Yc = F - fm, Y - ym
        A = Fc[m].T @ Fc[m] + lam * 40 * np.eye(5)
        W = np.linalg.solve(A, Fc[m].T @ Yc[m])
        errs.append(np.mean((Yc[i] - Fc[i] @ W) ** 2))
    assert np.isclose(_loo_mse(F, Y, lam), np.mean(errs))


def test_tensor_fourier_kernel_equals_explicit_features():
    rng = np.random.default_rng(1)
    X, c, L = rng.uniform(-3, 3, (5, 2)), 0.7, 1
    m = fit_tensor_fourier(X, np.zeros((5, 1)), c, 1.0, L=L)
    K = m.kernel(X, X)
    freqs = list(itertools.product(range(-L, L + 1), repeat=2))
    Phi = np.exp(1j * c * X @ np.array(freqs).T) / (2 * L + 1)
    assert np.allclose(K, (Phi @ Phi.conj().T).real)


def test_all_models_fit_and_predict():
    rng = np.random.default_rng(2)
    X = rng.uniform(-3, 3, (300, 6))
    Y = np.sin(X[:, :1]) * np.cos(X[:, 1:2]) + 0.1 * rng.normal(size=(300, 1))
    Y = np.hstack([Y, Y])
    for name, (fit, grid) in {**MODELS, **MATCHED_TWINS}.items():
        for inp in grid.get("inp", (None,)):
            hp = sample_trials(grid, 1, 0)[0]
            if inp is not None:
                hp["inp"] = inp
            P = fit(X, Y, **hp).predict(X[:10])
            assert P.shape == (10, 2) and np.all(np.isfinite(P)), (name, inp)
    assert all("inp" not in g for _, g in MATCHED_TWINS.values())


def test_input_inversion():
    z = np.array([-50.0, -3.0, 0.0, 0.7, 12.0])
    assert np.allclose(to_z(2 * np.arctan(z)), z)
    # float32 storage (as in the window files) keeps |z| up to ~100 within 0.1%
    zz = np.array([-100.0, 100.0])
    assert np.allclose(to_z((2 * np.arctan(zz)).astype(np.float32)), zz, rtol=1e-3)


if __name__ == "__main__":
    test_loo_matches_brute_force()
    test_tensor_fourier_kernel_equals_explicit_features()
    test_all_models_fit_and_predict()
    test_input_inversion()
    print("all classical-reference tests passed")


def test_rescaled_ridge_is_scale_invariant():
    """Reservoir readouts (M3, M4 and their twins) are fitted after one scalar rescaling, so a concentrated
    feature map (all features x 0.01) gives the same predictions as the unconcentrated one (2026-11-21)."""
    from qaio.classical_refs import _fit_features_rescaled
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(200, 6)), rng.normal(size=(200, 3))
    P = rng.normal(size=(6, 10))
    a = _fit_features_rescaled(lambda Z: np.tanh(Z @ P), X, Y, 0.01).predict(X[:5])
    b = _fit_features_rescaled(lambda Z: 0.01 * np.tanh(Z @ P), X, Y, 0.01).predict(X[:5])
    assert np.allclose(a, b)


def test_penalty_path_equals_separate_fits():
    """Step 3 evaluates all ridge penalties of a trial on one set of features / one kernel (2026-11-21):
    each model of the path must equal the separate fit with that penalty."""
    from qaio.classical_refs import MODELS, RIDGE_GRID
    from qaio.quantum_models import fit_m2, fit_m3, fit_m4
    rng = np.random.default_rng(1)
    X, Y = rng.uniform(-2, 2, (150, 6)), rng.normal(size=(150, 3))
    Xq = X[:20]
    cases = [(MODELS["linear_on_lags"][0], {"inp": "z"}), (MODELS["twin_M2_rbf_krr"][0], {"inp": "X", "gamma_factor": 2.0}),
             (MODELS["twin_M4_echo_state_network"][0], {"inp": "X", "rho": 0.9, "in_scale": 0.5, "seed": 1}),
             (MODELS["integer_grid_tensor_fourier_surrogate"][0], {"c": 0.5, "L": 2}),
             (MODELS["GAM_trained_freq"][0], {"inp": "X", "c": 0.5, "degree": 1}),
             (fit_m2, {"c": 0.5, "gamma_factor": 1.0}), (fit_m3, {"c": 0.5, "seed": 0, "D": 1, "s": 0.3}),
             (fit_m4, {"c": 0.5, "seed": 0, "s": 0.3})]
    for fit, hp in cases:
        path = fit(X, Y, lam=RIDGE_GRID, **hp)
        assert len(path) == len(RIDGE_GRID)
        for m, lam in zip(path, RIDGE_GRID):
            assert np.allclose(m.predict(Xq), fit(X, Y, lam=lam, **hp).predict(Xq), atol=1e-6), (fit, lam)
