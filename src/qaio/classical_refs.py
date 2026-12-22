"""Classical reference models of C_cap (paper Sec. "Classical References"; docs/design_proposal.md §5).

Every model is given X (N, 6) = 2 arctan z (encoded lags, lag 1 first), the quantum models' inputs,
and predicts the standardised targets Y (N, H) directly (multi-output). C_cap models may undo the
squash (hyperparameter inp = "z"); see INPUTS below. The
statistical models (Seasonal Naive, AutoETS, AutoARIMA) are computed separately (qaio.classical).

API: MODELS[name] = (fit, grid); fit(X, Y, **hp) returns an object with .predict(X) -> (N, H).
`grid` lists the hyperparameter values; the Step-3 runner draws the same number of trials for every
model (random search, seeded) and selects on validation MSE.

Status: implemented and tested on synthetic windows; grids decided 2026-11-12 (paper Table tab:grids).
"""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
C_GRID = (0.125, 0.25, 0.5, 1.0)
SEEDS = (0, 1, 2)
DEPTH_GRID = (1, 2, 3)  # M1 layers L, M3 depth D, and the matching classical degrees (decided 2026-11-12)
GAMMA_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
KERNEL_CAP = 2000  # windows for kernel methods (selection.KERNEL_TRAIN_WINDOW_CAP)


# ---------------------------------------------------------------------------------------------
# ridge on features (with unpenalised intercept)
# ---------------------------------------------------------------------------------------------
@dataclass
class LinearOnFeatures:
    feat: callable
    W: np.ndarray
    b: np.ndarray

    def predict(self, X):
        return self.feat(X) @ self.W + self.b


def ridge(F: np.ndarray, Y: np.ndarray, lam: float):
    """Ridge with centred features (intercept not penalised). Returns (W, b)."""
    fm, ym = F.mean(0), np.nanmean(Y, 0)
    Fc, Yc = F - fm, np.nan_to_num(Y - ym)
    A = Fc.T @ Fc + lam * len(F) * np.eye(F.shape[1])
    W = np.linalg.solve(A, Fc.T @ Yc)
    return W, ym - fm @ W


def is_path(lam) -> bool:
    """lam given as a sequence: fit every penalty on the same features/kernel and return a list of models
    in the same order (Step-3 tuning, decided 2026-11-21: the penalty is chosen inside each trial)."""
    return isinstance(lam, (list, tuple, np.ndarray))


def ridge_path(F: np.ndarray, Y: np.ndarray, lams) -> list:
    """ridge() for several penalties from one eigendecomposition of Fc'Fc."""
    fm, ym = F.mean(0), np.nanmean(Y, 0)
    Fc, Yc = F - fm, np.nan_to_num(Y - ym)
    e, V = np.linalg.eigh(Fc.T @ Fc)
    R = V.T @ (Fc.T @ Yc)
    out = []
    for lam in lams:
        W = V @ (R / (e + lam * len(F))[:, None])
        out.append((W, ym - fm @ W))
    return out


def _fit_features(feat, X, Y, lam):
    if is_path(lam):
        F = feat(X)
        return [LinearOnFeatures(feat, W, b) for W, b in ridge_path(F, Y, lam)]
    W, b = ridge(feat(X), Y, lam)
    return LinearOnFeatures(feat, W, b)


def _fit_features_rescaled(feat, X, Y, lam):
    """Ridge after dividing all features by one scalar, their mean standard deviation over the training
    windows, folded back into W (so the model still takes the raw features, e.g. on hardware). For the
    reservoir models and their twins (decided 2026-11-21): concentrated readouts (M4: spread ~0.01) would
    otherwise be over-regularised by the ridge grid for a reason unrelated to their information content in
    exact simulation; one scalar keeps the features' relative scales."""
    F = feat(X)
    sc = float(np.mean(F.std(0)))
    sc = sc if np.isfinite(sc) and sc > 0 else 1.0
    if is_path(lam):
        return [LinearOnFeatures(feat, W / sc, b) for W, b in ridge_path(F / sc, Y, lam)]
    W, b = ridge(F / sc, Y, lam)
    return LinearOnFeatures(feat, W / sc, b)


# ---------------------------------------------------------------------------------------------
# linear, Fourier GAM / GA2M with trained frequency scales, random features
# ---------------------------------------------------------------------------------------------
def fit_linear(X, Y, lam):
    return _fit_features(lambda Z: Z, X, Y, lam)


def fourier_additive(X, scale, degree=2):
    cols = []
    for j in range(X.shape[1]):
        for m in range(1, degree + 1):
            a = m * scale[j] * X[:, j]
            cols += [np.sin(a), np.cos(a)]
    return np.stack(cols, axis=1)


def fourier_pairwise(X, scale, degree=2):
    add = fourier_additive(X, scale, degree)
    per = 2 * degree
    blocks = [add]
    for j, k in itertools.combinations(range(X.shape[1]), 2):
        A, B = add[:, j * per:(j + 1) * per], add[:, k * per:(k + 1) * per]
        blocks.append((A[:, :, None] * B[:, None, :]).reshape(len(X), -1))
    return np.concatenate(blocks, axis=1)


def _loo_mse(F, Y, lam):
    """Leave-one-out MSE of ridge (closed form via the hat-matrix diagonal)."""
    fm, ym = F.mean(0), np.nanmean(Y, 0)
    Fc, Yc = F - fm, np.nan_to_num(Y - ym)
    A = Fc.T @ Fc + lam * len(F) * np.eye(F.shape[1])
    Ainv = np.linalg.inv(A)
    W = Ainv @ Fc.T @ Yc
    h = np.einsum("ij,jk,ik->i", Fc, Ainv, Fc)
    r = (Yc - Fc @ W) / (1 - h)[:, None]
    return float(np.mean(r ** 2))


def trained_scales(X, Y, c, lam, degree=2, max_windows=2000) -> np.ndarray:
    """Per-input frequency scales w_j (init c, bounded to [c/8, 8c]) minimising the leave-one-out MSE
    of the additive Fourier ridge model on (up to max_windows) training windows: trained frequencies
    without touching validation data."""
    Xs, Ys = X[:max_windows], Y[:max_windows]
    obj = lambda logw: _loo_mse(fourier_additive(Xs, np.exp(logw), degree), Ys, lam)
    res = minimize(obj, np.full(X.shape[1], np.log(c)), method="L-BFGS-B",
                   bounds=[(np.log(c / 8), np.log(8 * c))] * X.shape[1], options={"maxiter": 30})
    return np.exp(res.x)


def fit_gam(X, Y, c, lam, degree=2):
    """Additive Fourier model, harmonics 1..degree per input (degree tuned over DEPTH_GRID, matching
    the frequency reach of M1 with L = degree layers)."""
    if is_path(lam):      # the trained scales depend on the penalty: one full fit per value
        return [fit_gam(X, Y, c, l, degree) for l in lam]
    scale = trained_scales(X, Y, c, lam, degree)
    return _fit_features(lambda Z: fourier_additive(Z, scale, degree), X, Y, lam)


def fit_ga2m(X, Y, c, lam, degree=2):
    """Pairwise model on the per-input frequency scales trained for the additive model (training the
    scales through the pairwise features costs ~25 s per fit for no conceptual gain: the scales are
    per-input properties)."""
    if is_path(lam):      # the trained scales depend on the penalty: one full fit per value
        return [fit_ga2m(X, Y, c, l, degree) for l in lam]
    scale = trained_scales(X, Y, c, lam, degree)
    return _fit_features(lambda Z: fourier_pairwise(Z, scale, degree), X, Y, lam)


def fit_rff(X, Y, gamma_factor, lam, seed, D=200):
    rng = np.random.default_rng(seed)
    g = gamma_factor / (X.shape[1] * max(np.var(X), 1e-12))
    Om = rng.normal(0, np.sqrt(2 * g), (X.shape[1], D))
    b = rng.uniform(0, 2 * np.pi, D)
    return _fit_features(lambda Z: np.sqrt(2.0 / D) * np.cos(Z @ Om + b), X, Y, lam)


def fit_random_features21(X, Y, scale, lam, seed, width=21):
    """Twin of M3: fixed random projection + tanh, ridge readout (21 features)."""
    rng = np.random.default_rng(seed)
    Wr = rng.normal(0, scale, (X.shape[1], width))
    b = rng.uniform(-np.pi, np.pi, width) * scale
    return _fit_features_rescaled(lambda Z: np.tanh(Z @ Wr + b), X, Y, lam)


def fit_esn10(X, Y, rho, in_scale, lam, seed, units=10):
    """Twin of M4: echo state network, lags injected oldest first, readout on the final state."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1, (units, units))
    W *= rho / max(np.abs(np.linalg.eigvals(W)).max(), 1e-12)
    w_in = rng.uniform(-in_scale, in_scale, units)

    def feat(Z):
        h = np.zeros((len(Z), units))
        for col in range(Z.shape[1] - 1, -1, -1):  # oldest lag first
            h = np.tanh(h @ W.T + Z[:, [col]] * w_in[None, :])
        return h
    return _fit_features_rescaled(feat, X, Y, lam)


# ---------------------------------------------------------------------------------------------
# kernel ridge regression (RBF twin of M2; integer-grid tensor Fourier surrogate of M1)
# ---------------------------------------------------------------------------------------------
@dataclass
class KRR:
    kernel: callable
    Xtr: np.ndarray
    alpha: np.ndarray
    ym: np.ndarray

    def predict(self, X):
        return self.kernel(X, self.Xtr) @ self.alpha + self.ym


def krr_alphas(K: np.ndarray, Yc: np.ndarray, lams) -> list:
    """Kernel ridge coefficients for several penalties from one eigendecomposition of K."""
    s, U = np.linalg.eigh(K)
    R = U.T @ Yc
    return [U @ (R / (s + lam * len(K))[:, None]) for lam in lams]


def _krr(kernel, X, Y, lam):
    X, Y = X[:KERNEL_CAP], Y[:KERNEL_CAP]
    ym = np.nanmean(Y, 0)
    K = kernel(X, X)
    if is_path(lam):
        return [KRR(kernel, X, a, ym) for a in krr_alphas(K, np.nan_to_num(Y - ym), lam)]
    alpha = np.linalg.solve(K + lam * len(X) * np.eye(len(X)), np.nan_to_num(Y - ym))
    return KRR(kernel, X, alpha, ym)


def fit_rbf_krr(X, Y, gamma_factor, lam):
    g = gamma_factor / (X.shape[1] * max(np.var(X), 1e-12))

    def k(A, B):
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-g * np.maximum(d2, 0))
    return _krr(k, X, Y, lam)


def fit_tensor_fourier(X, Y, c, lam, L=2):
    """Kernel of all products of per-input frequencies -L..L in phi = c X: product of normalised
    Dirichlet kernels; this is the spectrum of M1's per-qubit encoding with L layers and unit
    frequencies (integer grid). L is tuned over DEPTH_GRID, the same range as M1's layers."""
    def k(A, B):
        K = np.ones((len(A), len(B)))
        for j in range(A.shape[1]):
            d = c * (A[:, [j]] - B[None, :, j])
            K *= (1 + 2 * sum(np.cos(m * d) for m in range(1, L + 1))) / (2 * L + 1)
        return K
    return _krr(k, X, Y, lam)


# ---------------------------------------------------------------------------------------------
# LightGBM and MLP twin
# ---------------------------------------------------------------------------------------------
@dataclass
class PerStep:
    models: list

    def predict(self, X):
        return np.stack([m.predict(X) for m in self.models], axis=1)


def fit_lightgbm(X, Y, num_leaves, learning_rate, n_estimators=300, seed=0):
    """One booster per horizon step (native API: independent of the scikit-learn version)."""
    import lightgbm as lgb
    params = {"objective": "regression", "num_leaves": num_leaves, "learning_rate": learning_rate,
              "min_data_in_leaf": 20, "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 1.0,
              "seed": seed, "verbose": -1, "num_threads": int(os.environ.get("QAIO_LGB_THREADS", "2"))}
    models = []
    for h in range(Y.shape[1]):
        ok = np.isfinite(Y[:, h])
        models.append(lgb.train(params, lgb.Dataset(X[ok], Y[ok, h]), num_boost_round=n_estimators))
    return PerStep(models)


def fit_mlp21(X, Y, learning_rate, alpha, hidden=21, seed=0, X_val=None, Y_val=None, epochs=300, patience=30,
              fixed_epochs=None, batch=200):
    """Twin of M1: one hidden layer of tanh units; 21 = M1's readout features. The width is tuned over
    {21, 42} because M1's depth is tuned (decided 2026-11-12), so the twin is not the only fixed-size model.

    Early stopping as for M1 (decided 2026-11-19): on the given early-stopping windows X_val, Y_val (Step 3
    passes the most recent 10% of each series' windows, see qaio.step3.early_stop_split), at most 300
    epochs, patience 30, best weights restored. Without X_val (unit tests), sklearn's internal random 10%.
    fixed_epochs = k: train exactly k epochs on all of X, Y (the refit after early stopping, as for M1).
    Batch 200, as M1 (decided 2026-11-19)."""
    from sklearn.neural_network import MLPRegressor
    kw = dict(hidden_layer_sizes=(hidden,), activation="tanh", solver="adam", learning_rate_init=learning_rate,
              alpha=alpha, random_state=seed, batch_size=batch)
    import warnings
    if fixed_epochs is not None:
        m = MLPRegressor(**kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(fixed_epochs):
                m.partial_fit(X, np.nan_to_num(Y))
        m.train_info = {"epochs_run": fixed_epochs, "best_epoch": fixed_epochs, "n_fit": len(X),
                        "stopped_early": False, "fixed_epochs": fixed_epochs}
        return m
    if X_val is None:
        m = MLPRegressor(max_iter=epochs, early_stopping=True, n_iter_no_change=patience, **kw)
        m.fit(X, np.nan_to_num(Y))
        return m
    m = MLPRegressor(**kw)
    Yt, Yv = np.nan_to_num(Y), np.asarray(Y_val, float)
    mv = np.isfinite(Yv)
    best, state, bad, best_ep, ep = np.inf, None, 0, 0, -1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ep in range(epochs):
            m.partial_fit(X, Yt)
            v = float(np.mean((m.predict(X_val).reshape(Yv.shape) - np.nan_to_num(Yv))[mv] ** 2))
            if v < best - 1e-6:
                best, bad, best_ep = v, 0, ep + 1
                state = ([c.copy() for c in m.coefs_], [b.copy() for b in m.intercepts_])
            else:
                bad += 1
                if bad >= patience:
                    break
    m.coefs_, m.intercepts_ = state
    m.train_info = {"epochs_run": ep + 1, "best_epoch": best_ep, "n_fit": len(X),
                    "stopped_early": ep + 1 < epochs, "fixed_epochs": None}
    return m


# ---------------------------------------------------------------------------------------------
# input representation (decided 2026-11-12)
# ---------------------------------------------------------------------------------------------
# The squash X = 2 arctan z exists because rotation angles are periodic: it is a constraint of the
# quantum encoding. The classical reference C_cap is not restricted to it: every trainable C_cap
# model tunes its input representation, z (standardised lags) or X (squashed), within the same trial
# budget. Exceptions: LightGBM (invariant to monotone transforms, so the choice is void) and the
# integer-grid tensor Fourier surrogate (by construction the classical copy of M1's function class in
# angle space, so it stays on X). The matched-encoding twins (X only) are kept separately for the
# controlled quantum-vs-twin comparison.
INPUTS = ("X", "z")


def to_z(X: np.ndarray) -> np.ndarray:
    """Invert the squash: z = tan(X / 2) (computed in float64)."""
    return np.tan(np.asarray(X, dtype=np.float64) / 2.0)


@dataclass
class OnInput:
    model: object
    inp: str

    def predict(self, X):
        return self.model.predict(to_z(X) if self.inp == "z" else X)


def with_input(fit):
    """Wrap a fit function so that it accepts the hyperparameter inp in {"X", "z"}."""
    def fit_inp(X, Y, inp="X", **hp):
        tf = to_z if inp == "z" else (lambda A: A)
        if hp.get("X_val") is not None:          # early-stopping windows (MLP twin) get the same input
            hp = {**hp, "X_val": tf(hp["X_val"])}
        m = fit(tf(X), Y, **hp)
        if isinstance(m, list):                   # penalty path (closed-form models)
            return [OnInput(mi, inp) for mi in m]
        out = OnInput(m, inp)
        if hasattr(m, "train_info"):
            out.train_info = m.train_info
        return out
    return fit_inp


_BASE = {
    "linear_on_lags": (fit_linear, {"lam": RIDGE_GRID}),
    "GAM_trained_freq": (fit_gam, {"c": C_GRID, "lam": RIDGE_GRID, "degree": DEPTH_GRID}),
    "GA2M_trained_freq": (fit_ga2m, {"c": C_GRID, "lam": RIDGE_GRID, "degree": DEPTH_GRID}),
    "random_fourier_features": (fit_rff, {"gamma_factor": GAMMA_FACTORS, "lam": RIDGE_GRID, "seed": SEEDS}),
    "twin_M1_MLP21": (fit_mlp21, {"learning_rate": (0.003, 0.01, 0.03), "alpha": (1e-4, 1e-3, 1e-2),
                                  "hidden": (21, 42)}),
    "twin_M2_rbf_krr": (fit_rbf_krr, {"gamma_factor": GAMMA_FACTORS, "lam": RIDGE_GRID}),
    "twin_M3_random_features21": (fit_random_features21, {"scale": (0.25, 0.5, 1.0, 2.0), "lam": RIDGE_GRID,
                                                          "seed": SEEDS}),
    "twin_M4_echo_state_network": (fit_esn10, {"rho": (0.5, 0.9, 1.2), "in_scale": (0.25, 0.5, 1.0),
                                               "lam": RIDGE_GRID, "seed": SEEDS}),
}

# C_cap: input representation tuned (except LightGBM and the tensor Fourier surrogate, see above)
MODELS = {name: (with_input(fit), {"inp": INPUTS, **grid}) for name, (fit, grid) in _BASE.items()}
MODELS["integer_grid_tensor_fourier_surrogate"] = (fit_tensor_fourier, {"c": C_GRID, "lam": RIDGE_GRID, "L": DEPTH_GRID})
MODELS["LightGBM"] = (fit_lightgbm, {"num_leaves": (7, 15, 31), "learning_rate": (0.02, 0.05, 0.1)})

# Matched-encoding twins (secondary, controlled comparison): exactly the quantum models' inputs X
MATCHED_TWINS = {f"matched_{name}": (fit, grid) for name, (fit, grid) in _BASE.items() if name.startswith("twin_")}


def sample_trials(grid: dict, n_trials: int, seed: int) -> list[dict]:
    """Full grid if it has <= n_trials points, else a seeded random sample without replacement."""
    keys = list(grid)
    allp = [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])]
    if len(allp) <= n_trials:
        return allp
    idx = np.random.default_rng(seed).choice(len(allp), size=n_trials, replace=False)
    return [allp[i] for i in sorted(idx)]
