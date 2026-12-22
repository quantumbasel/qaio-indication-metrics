"""Controlled synthetic stochastic processes for the QAIO indication-metrics study.

Each *setting* (process family + parameters) is one benchmark configuration.
For every setting we draw several independent, seeded realisations and compute
the oracle (Bayes-optimal under squared loss) point forecast, i.e. the
conditional mean E[x_{t+h} | x_{<=t}] under the TRUE generating model, at every
test-window origin.

Protocol (mirrors GIFT-Eval's rolling evaluation):
    series length  T = TRAIN_LEN + N_WINDOWS * HORIZON
    test windows   N_WINDOWS non-overlapping windows of length HORIZON at the end
    window origin  t_k = TRAIN_LEN + k * HORIZON  (forecast uses x[:t_k])

All choices here are part of Step 1 and are frozen before any quantum model
is run (see paper Sec. "Study Design").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Global protocol constants
# ---------------------------------------------------------------------------
TRAIN_LEN = 960
HORIZON = 24
N_WINDOWS = 10
SERIES_LEN = TRAIN_LEN + N_WINDOWS * HORIZON  # 1200
N_REALISATIONS = 5
BURN_IN = 500
BASE_SEED = 20261028
FREQ = "H"            # nominal frequency (used for MASE seasonality m=24)
START = "2000-01-01 00:00:00"
N_MC = 2000           # Monte Carlo paths for nonlinear oracles


@dataclass
class Setting:
    name: str
    family: str
    params: dict = field(default_factory=dict)
    probes: str = ""


SETTINGS: list[Setting] = [
    Setting("white_noise", "white_noise", {}, "unpredictable floor"),
    Setting("random_walk", "random_walk", {}, "unit root"),
    *[Setting(f"ar1_phi{p}", "ar1", {"phi": p}, "persistence") for p in (0.3, 0.6, 0.9, 0.99)],
    *[Setting(f"ar2_P{P}", "ar2", {"r": 0.95, "period": P}, "quasi-periodicity") for P in (12, 50)],
    *[Setting(f"sines_K{K}_snr{snr}", "sines", {"K": K, "snr": snr,
              "periods": [24.0, 50.0, 7.5][:K]}, "spectral content")
      for K in (1, 3) for snr in (10.0, 1.0)],
    *[Setting(f"msar_p{p}", "msar", {"phi": [0.9, -0.5], "sigma": [1.0, 1.5], "stay": p},
              "regime changes") for p in (0.95, 0.99)],
    Setting("setar_a", "setar", {"phi_low": 0.9, "phi_high": -0.5, "threshold": 0.0}, "nonlinear mean"),
    Setting("setar_b", "setar", {"phi_low": 0.3, "phi_high": 0.95, "threshold": 0.0}, "nonlinear mean"),
    Setting("garch_a", "garch", {"omega": 0.05, "alpha": 0.10, "beta": 0.85}, "heteroscedasticity"),
    Setting("garch_b", "garch", {"omega": 0.01, "alpha": 0.05, "beta": 0.94}, "heteroscedasticity"),
    *[Setting(f"arfima_d{d}", "arfima", {"d": d}, "long memory") for d in (0.2, 0.4)],
]
assert len(SETTINGS) == 20


def window_origins() -> list[int]:
    return [TRAIN_LEN + k * HORIZON for k in range(N_WINDOWS)]


# ---------------------------------------------------------------------------
# Generators. Each returns (x, aux) where x has length SERIES_LEN (burn-in
# already removed) and aux holds latent quantities needed by the oracle.
# ---------------------------------------------------------------------------
def _gen(s: Setting, rng: np.random.Generator):
    n = SERIES_LEN + BURN_IN
    p = s.params
    e = rng.standard_normal(n)
    aux: dict = {}
    if s.family == "white_noise":
        x = e
    elif s.family == "random_walk":
        x = np.cumsum(e)
    elif s.family == "ar1":
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = p["phi"] * x[t - 1] + e[t]
    elif s.family == "ar2":
        a1, a2 = _ar2_coefs(p)
        x = np.zeros(n)
        for t in range(2, n):
            x[t] = a1 * x[t - 1] + a2 * x[t - 2] + e[t]
    elif s.family == "sines":
        t = np.arange(n)
        phases = rng.uniform(0, 2 * np.pi, p["K"])
        sig = sum(np.sin(2 * np.pi * t / P + ph) for P, ph in zip(p["periods"], phases))
        sig = sig / np.std(sig) * np.sqrt(p["snr"])  # signal variance = snr, noise variance = 1
        x = sig + e
        aux["signal"] = sig[BURN_IN:]
    elif s.family == "msar":
        stay = p["stay"]
        reg = np.zeros(n, dtype=int)
        x = np.zeros(n)
        for t in range(1, n):
            reg[t] = reg[t - 1] if rng.uniform() < stay else 1 - reg[t - 1]
            x[t] = p["phi"][reg[t]] * x[t - 1] + p["sigma"][reg[t]] * e[t]
        aux["regime"] = reg[BURN_IN:]
    elif s.family == "setar":
        x = np.zeros(n)
        for t in range(1, n):
            phi = p["phi_low"] if x[t - 1] <= p["threshold"] else p["phi_high"]
            x[t] = phi * x[t - 1] + e[t]
    elif s.family == "garch":
        x = np.zeros(n)
        h = np.full(n, p["omega"] / (1 - p["alpha"] - p["beta"]))
        for t in range(1, n):
            h[t] = p["omega"] + p["alpha"] * x[t - 1] ** 2 + p["beta"] * h[t - 1]
            x[t] = np.sqrt(h[t]) * e[t]
        aux["cond_var"] = h[BURN_IN:]
    elif s.family == "arfima":
        psi = _arfima_ma_weights(p["d"], n)
        x = np.convolve(e, psi)[:n]
    else:
        raise ValueError(s.family)
    return x[BURN_IN:], aux


def _ar2_coefs(p):
    r, P = p["r"], p["period"]
    return 2 * r * np.cos(2 * np.pi / P), -r ** 2


def _arfima_ma_weights(d, n):
    psi = np.empty(n)
    psi[0] = 1.0
    for j in range(1, n):
        psi[j] = psi[j - 1] * (j - 1 + d) / j
    return psi


def _arfima_ar_weights(d, n):
    # (1-L)^d x = e  ->  x_t = sum_{j>=1} pi_j x_{t-j} + e_t
    pi = np.empty(n + 1)
    pi[0] = 1.0
    for j in range(1, n + 1):
        pi[j] = pi[j - 1] * (j - 1 - d) / j
    return -pi[1:]


# ---------------------------------------------------------------------------
# Oracle conditional-mean forecasts
# ---------------------------------------------------------------------------
def oracle_forecast(s: Setting, x: np.ndarray, aux: dict, t0: int, rng: np.random.Generator) -> np.ndarray:
    """E[x_{t0+h} | x_{<t0}], h = 0..HORIZON-1 (index t0 is the first forecast step)."""
    p, H = s.params, HORIZON
    last = x[t0 - 1]
    if s.family == "white_noise":
        return np.zeros(H)
    if s.family == "random_walk":
        return np.full(H, last)
    if s.family == "ar1":
        return last * p["phi"] ** np.arange(1, H + 1)
    if s.family == "ar2":
        a1, a2 = _ar2_coefs(p)
        hist = [x[t0 - 2], x[t0 - 1]]
        out = []
        for _ in range(H):
            nxt = a1 * hist[-1] + a2 * hist[-2]
            out.append(nxt)
            hist.append(nxt)
        return np.array(out)
    if s.family == "sines":
        # Oracle knows the deterministic signal (periods, phases, amplitude).
        return aux["signal"][t0:t0 + H].copy()
    if s.family == "garch":
        return np.zeros(H)
    if s.family == "arfima":
        pi = _arfima_ar_weights(p["d"], t0 + H)
        hist = list(x[:t0])
        out = []
        for _ in range(H):
            past = np.array(hist[::-1])
            nxt = float(pi[: len(past)] @ past)
            out.append(nxt)
            hist.append(nxt)
        return np.array(out)
    if s.family == "setar":
        paths = np.full(N_MC, last)
        out = []
        for _ in range(H):
            phi = np.where(paths <= p["threshold"], p["phi_low"], p["phi_high"])
            paths = phi * paths + rng.standard_normal(N_MC)
            out.append(paths.mean())
        return np.array(out)
    if s.family == "msar":
        prob = _hamilton_filter(s, x[:t0])  # P(s_{t0-1} = k | x_{<t0})
        stay = p["stay"]
        regs = (rng.uniform(size=N_MC) > prob[0]).astype(int)
        paths = np.full(N_MC, last)
        phi, sig = np.array(p["phi"]), np.array(p["sigma"])
        out = []
        for _ in range(H):
            switch = rng.uniform(size=N_MC) >= stay
            regs = np.where(switch, 1 - regs, regs)
            paths = phi[regs] * paths + sig[regs] * rng.standard_normal(N_MC)
            out.append(paths.mean())
        return np.array(out)
    raise ValueError(s.family)


def _hamilton_filter(s: Setting, x: np.ndarray) -> np.ndarray:
    p = s.params
    phi, sig, stay = np.array(p["phi"]), np.array(p["sigma"]), p["stay"]
    Pm = np.array([[stay, 1 - stay], [1 - stay, stay]])
    prob = np.array([0.5, 0.5])
    for t in range(1, len(x)):
        pred = Pm.T @ prob
        resid = x[t] - phi * x[t - 1]
        lik = np.exp(-0.5 * (resid / sig) ** 2) / sig
        post = pred * lik
        prob = post / post.sum()
    return prob


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def generate_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    origins = window_origins()
    manifest = {
        "protocol": {
            "train_len": TRAIN_LEN, "horizon": HORIZON, "n_windows": N_WINDOWS,
            "series_len": SERIES_LEN, "n_realisations": N_REALISATIONS,
            "burn_in": BURN_IN, "base_seed": BASE_SEED, "freq": FREQ, "start": START,
            "n_mc": N_MC, "window_origins": origins,
        },
        "settings": [],
    }
    for i, s in enumerate(SETTINGS):
        targets, oracles, seeds = [], [], []
        for r in range(N_REALISATIONS):
            seed = BASE_SEED + 1000 * i + r
            rng = np.random.default_rng(seed)
            x, aux = _gen(s, rng)
            orc = np.stack([oracle_forecast(s, x, aux, t0, rng) for t0 in origins])
            targets.append(x)
            oracles.append(orc)
            seeds.append(seed)
        targets = np.stack(targets)            # (R, T)
        oracles = np.stack(oracles)            # (R, N_WINDOWS, H)
        np.savez_compressed(out_dir / f"{s.name}.npz", target=targets, oracle=oracles,
                            seeds=np.array(seeds), window_origins=np.array(origins))
        manifest["settings"].append({**asdict(s), "file": f"{s.name}.npz", "seeds": seeds})
        print(f"{s.name:22s} done  std={targets.std():.3f}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    import sys
    generate_all(Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/synthetic"))
