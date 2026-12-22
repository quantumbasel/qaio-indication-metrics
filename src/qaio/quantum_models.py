"""Quantum models M1-M4 behind the same fit/predict interface as qaio.classical_refs.

Inputs X (N, 6) = 2 arctan z (encoded lags, lag 1 first), targets Y (N, H) standardised; direct
multi-output forecasting. Circuit structures: qaio.circuits / qaio.kernels (decided 2026-11-12,
docs/design_proposal.md). Simulated exactly (statevector).

  Depth is tuned, not fixed (decided 2026-11-12): M1 layers L and M3 reservoir depth D in DEPTH_GRID;
  the classical models mirroring M1's spectrum (tensor Fourier surrogate, GAM/GA2M harmonics) tune
  the same range, and the share of configurations selecting the cap (3) is reported.

  M1  re-uploading circuit, trained with Adam (PyTorch statevector simulation; identical circuit to
      circuits.m1_states, checked in tests); readout <X>, <XX> (R_Y(-pi/2) before measuring, decided
      2026-11-21) -> linear layer to H outputs.
  M2  projected quantum kernel ridge regression (closed form).
  M3  QELM: fixed random reservoir, ridge readout on <X>, <XX> (X-basis readout).
  M4  recurrent QRC: fixed random reservoir with sequential injection, ridge readout.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from qaio.circuits import COUPLING_SCALES, CONNECTIVITY, READOUT_RY, coupling_pairs, m3_features, m4_features
from qaio.classical_refs import (C_GRID, DEPTH_GRID, GAMMA_FACTORS, KERNEL_CAP, RIDGE_GRID, SEEDS, _fit_features_rescaled,
                                 is_path, krr_alphas)
from qaio.kernels import projected_features, sqdist


# ---------------------------------------------------------------------------------------------
# M2, M3, M4 (no trained circuit parameters)
# ---------------------------------------------------------------------------------------------
@dataclass
class ProjectedKRR:
    c: float
    g: float
    Ftr: np.ndarray
    alpha: np.ndarray
    ym: np.ndarray

    def predict(self, X):
        F = projected_features(X, self.c)
        d2 = (F ** 2).sum(1)[:, None] + (self.Ftr ** 2).sum(1)[None, :] - 2 * F @ self.Ftr.T
        return np.exp(-self.g * np.maximum(d2, 0)) @ self.alpha + self.ym


def fit_m2(X, Y, c, gamma_factor, lam):
    X, Y = X[:KERNEL_CAP], Y[:KERNEL_CAP]
    F = projected_features(X, c)
    g = gamma_factor / (F.shape[1] * max(np.var(F), 1e-12))
    K = np.exp(-g * sqdist(F))
    ym = np.nanmean(Y, 0)
    if is_path(lam):
        return [ProjectedKRR(c, g, F, a, ym) for a in krr_alphas(K, np.nan_to_num(Y - ym), lam)]
    alpha = np.linalg.solve(K + lam * len(X) * np.eye(len(X)), np.nan_to_num(Y - ym))
    return ProjectedKRR(c, g, F, alpha, ym)


def fit_m3(X, Y, c, lam, seed, D=2, conn="all", s=1.0):
    """D = number of random reservoir layers, conn = coupling graph (both tuned; decided 2026-11-12),
    s = coupling scale (tuned; decided 2026-11-21)."""
    return _fit_features_rescaled(lambda Z: m3_features(Z, c, depth=D, seed=seed, conn=conn, s=s), X, Y, lam)


def fit_m4(X, Y, c, lam, seed, s=1.0):
    return _fit_features_rescaled(lambda Z: m4_features(Z, c, seed=seed, s=s), X, Y, lam)


# ---------------------------------------------------------------------------------------------
# M1 in PyTorch (trainable circuit)
# ---------------------------------------------------------------------------------------------
def _torch_m1_features(X, params, c, n, layers, variant, conn="all"):
    """Statevector simulation in torch; returns <X_j>, <X_j X_k> (N, n + n(n-1)/2), via R_Y(-pi/2) and Z."""
    import torch
    N = X.shape[0]
    dim = 2 ** n
    idx = torch.arange(dim)
    bits = ((idx[:, None] >> (n - 1 - torch.arange(n))[None, :]) & 1).double()
    z = 1 - 2 * bits                                                  # (dim, n)
    pairs = list(itertools.combinations(range(n), 2))
    zz = torch.stack([z[:, a] * z[:, b] for a, b in pairs], 0)         # (all pairs, dim): readout + data ZZ
    cp = coupling_pairs(n, conn)
    zzc = torch.stack([z[:, a] * z[:, b] for a, b in cp], 0)           # trainable couplings
    psi = torch.zeros(N, dim, dtype=torch.complex128)
    psi[:, 0] = 1

    def one_qubit(psi, q, U):  # U: (2,2) or (N,2,2)
        v = psi.reshape(N, 2 ** q, 2, 2 ** (n - q - 1))
        if U.dim() == 2:
            v = torch.einsum("ab,ixbj->ixaj", U, v)
        else:
            v = torch.einsum("iab,ixbj->ixaj", U, v)
        return v.reshape(N, dim)

    def ry_b(a):  # batched R_Y, a: (N,)
        c_, s_ = torch.cos(a / 2), torch.sin(a / 2)
        return torch.stack([torch.stack([c_, -s_], -1), torch.stack([s_, c_], -1)], -2).to(torch.complex128)

    def rot(ax, ay, az):  # R_Z R_Y R_X, fixed over windows
        cx, sx = torch.cos(ax / 2), torch.sin(ax / 2)
        RX = torch.stack([torch.stack([cx + 0j, -1j * sx]), torch.stack([-1j * sx, cx + 0j])])
        cy, sy = torch.cos(ay / 2), torch.sin(ay / 2)
        RY = torch.stack([torch.stack([cy, -sy]), torch.stack([sy, cy])]).to(torch.complex128)
        RZ = torch.diag(torch.stack([torch.exp(-0.5j * az), torch.exp(0.5j * az)]))
        return RZ @ RY @ RX

    k = 0
    P = len(cp)
    for _ in range(layers):
        w = params[k:k + n]; k += n
        phi = c * X * w[None, :]
        for q in range(n):
            psi = one_qubit(psi, q, ry_b(phi[:, q]))
        if variant == "entangling":
            th = torch.stack([phi[:, a] * phi[:, b] for a, b in pairs], 1)
            psi = psi * torch.exp(-0.5j * (th @ zz))
        for q in range(n):
            psi = one_qubit(psi, q, rot(params[k], params[k + 1], params[k + 2])); k += 3
        psi = psi * torch.exp(-0.5j * (params[k:k + P] @ zzc))[None, :]; k += P
    ro = ry_b(torch.full((N,), READOUT_RY, dtype=torch.float64))      # X-basis readout (circuits.READOUT_RY)
    for q in range(n):
        psi = one_qubit(psi, q, ro)
    prob = psi.abs() ** 2
    return torch.cat([prob @ z, prob @ zz.T], 1)


@dataclass
class M1Model:
    params: np.ndarray
    W: np.ndarray
    b: np.ndarray
    c: float
    variant: str
    L: int = 2
    conn: str = "all"

    def features(self, X):
        import torch
        with torch.no_grad():
            return _torch_m1_features(torch.as_tensor(X, dtype=torch.float64), torch.as_tensor(self.params),
                                      self.c, X.shape[1], self.L, self.variant, self.conn).numpy()

    def predict(self, X):
        return self.features(X) @ self.W + self.b


TORCH_THREADS = 1  # one thread per worker process; parallelism comes from running configurations in parallel


def fit_m1(X, Y, c, learning_rate, L=2, conn="all", seed=0, variant="per_qubit", epochs=300, patience=30, batch=200,
           val_frac=0.1, X_val=None, Y_val=None, fixed_epochs=None):
    """Adam on the MSE of a linear readout of <X>, <XX> (X-basis readout); at most 300 epochs, early stopping (patience 30,
    best weights restored) on the given early-stopping windows X_val, Y_val. Step 3 passes the most recent
    10% of each series' windows, with a gap of H (qaio.step3.early_stop_split, decided 2026-11-19), so that
    overlapping neighbouring windows do not make the stopping set a copy of the training set. Without
    X_val (unit tests only) a random 10% of the windows is held out. Frequencies initialised at 1,
    rotations and couplings at small random values.

    fixed_epochs = k (decided 2026-11-19, third review): no early stopping; train exactly k epochs on all
    of X, Y and keep the final weights. Step 3 uses it to refit on all windows for the number of epochs
    that early stopping found (qaio.step3._fit), so M1 is not trained on 10% fewer windows (plus the gap)
    than the other models. Batch 200 (decided 2026-11-19), as the MLP twin."""
    import torch
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, H = X.shape[1], Y.shape[1]
    P = len(coupling_pairs(n, conn))
    n_read = n + n * (n - 1) // 2
    init = []
    for _ in range(L):
        init += [np.ones(n), rng.normal(0, 0.1, 3 * n), rng.normal(0, 0.1, P)]
    params = torch.tensor(np.concatenate(init), requires_grad=True)
    lin = torch.nn.Linear(n_read, H).double()
    if fixed_epochs is not None:
        X_val, Y_val = X[:1], Y[:1]                 # unused for stopping
    elif X_val is None:
        perm = rng.permutation(len(X))
        nv = max(1, int(val_frac * len(X)))
        X_val, Y_val, X, Y = X[perm[:nv]], Y[perm[:nv]], X[perm[nv:]], Y[perm[nv:]]
    Xt, Yt = torch.as_tensor(X, dtype=torch.float64), torch.as_tensor(np.nan_to_num(Y), dtype=torch.float64)
    Xv, Yv = torch.as_tensor(X_val, dtype=torch.float64), torch.as_tensor(Y_val, dtype=torch.float64)
    mv = torch.isfinite(Yv)
    opt = torch.optim.Adam([params, *lin.parameters()], lr=learning_rate)
    best, best_state, bad, best_ep, ep = np.inf, None, 0, 0, -1
    for ep in range(fixed_epochs if fixed_epochs is not None else epochs):
        order = torch.as_tensor(rng.permutation(len(Xt)))
        for s in range(0, len(Xt), batch):
            i = order[s:s + batch]
            opt.zero_grad()
            out = lin(_torch_m1_features(Xt[i], params, c, n, L, variant, conn))
            loss = ((out - Yt[i]) ** 2).mean()
            loss.backward()
            opt.step()
        if fixed_epochs is not None:
            continue
        with torch.no_grad():
            pv = lin(_torch_m1_features(Xv, params, c, n, L, variant, conn))
            v = float(((pv - torch.nan_to_num(Yv))[mv] ** 2).mean())
        if v < best - 1e-6:
            best, bad, best_ep = v, 0, ep + 1
            best_state = (params.detach().clone(), lin.weight.detach().clone(), lin.bias.detach().clone())
        else:
            bad += 1
            if bad >= patience:
                break
    if fixed_epochs is not None:
        best_state = (params.detach().clone(), lin.weight.detach().clone(), lin.bias.detach().clone())
        best_ep = fixed_epochs
    p, Wt, bt = best_state
    m = M1Model(p.numpy(), Wt.numpy().T, bt.numpy(), c, variant, L, conn)
    m.train_info = {"epochs_run": ep + 1, "best_epoch": best_ep, "n_fit": len(X),
                    "stopped_early": fixed_epochs is None and ep + 1 < epochs, "fixed_epochs": fixed_epochs}
    return m


MODELS = {
    "M1_reupload_per_qubit": (lambda X, Y, **hp: fit_m1(X, Y, variant="per_qubit", **hp),
                              {"c": C_GRID, "learning_rate": (0.01, 0.03), "L": DEPTH_GRID,
                               "conn": CONNECTIVITY}),
    "M1_reupload_entangling": (lambda X, Y, **hp: fit_m1(X, Y, variant="entangling", **hp),
                               {"c": C_GRID, "learning_rate": (0.01, 0.03), "L": DEPTH_GRID,
                               "conn": CONNECTIVITY}),
    "M2_projected_kernel": (fit_m2, {"c": C_GRID, "gamma_factor": GAMMA_FACTORS, "lam": RIDGE_GRID}),
    "M3_qelm": (fit_m3, {"c": C_GRID, "lam": RIDGE_GRID, "seed": SEEDS, "D": DEPTH_GRID, "conn": CONNECTIVITY,
                         "s": COUPLING_SCALES}),
    "M4_recurrent_qrc": (fit_m4, {"c": C_GRID, "lam": RIDGE_GRID, "seed": SEEDS, "s": COUPLING_SCALES}),
}


# ---------------------------------------------------------------------------------------------
# hardware rule (decided 2026-11-12)
# ---------------------------------------------------------------------------------------------
HARDWARE_MODELS = ("M1_reupload_per_qubit", "M3_qelm")
HARDWARE_MAX_2Q = 30


def two_qubit_gates(model: str, hp: dict, n: int = 6) -> int:
    """Two-qubit gate count of one circuit (per measurement setting) for a model and setting."""
    if model.startswith("M1"):
        L, cp = hp.get("L", 2), len(coupling_pairs(n, hp.get("conn", "all")))
        data_zz = n * (n - 1) // 2 if model.endswith("entangling") else 0
        return L * (cp + data_zz)
    if model == "M2_projected_kernel":
        return 2 * n * (n - 1) // 2
    if model == "M3_qelm":
        return hp.get("D", 2) * len(coupling_pairs(n, hp.get("conn", "all")))
    if model == "M4_recurrent_qrc":
        return n * (4 + 1) * 4 // 2          # one coupling step on memory (4) + input per lag: C(5,2) = 10
    raise ValueError(model)


def hardware_setting(model: str, trials: list[dict], max_2q: int = HARDWARE_MAX_2Q) -> dict:
    """Best tuning trial (lowest score) whose circuit has at most max_2q two-qubit gates. Chosen from the
    trials already run in simulation, so no new tuning; equals the overall best when that is within budget."""
    ok = [t for t in trials if np.isfinite(t["score"]) and two_qubit_gates(model, t["hp"]) <= max_2q]
    if not ok:
        raise ValueError(f"no {model} trial within {max_2q} two-qubit gates")
    return {k: v for k, v in min(ok, key=lambda t: t["score"])["hp"].items() if not k.startswith("_")}

