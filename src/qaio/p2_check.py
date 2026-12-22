"""Validation of the P2 settings (spectral-bias predicted error) on classical kernels, training data only.

Decided 2026-11-18 (B1, option c): P2 averages the predicted log error ratio over p in
{M/32, M/16, M/8}, with the spectrum from M = min(N_train, 2000) training windows. Before freezing that
rule, this script checks on a handful of configurations whether the theory's predicted error matches the
measured error of kernel ridge regression trained on p windows, at those p, and whether the predicted
ranking of two kernel groups (stand-ins for the "quantum" and "classical" sides) agrees with the measured
one. Only classical kernels and training windows are used, so the check is allowed before the freeze.

Measured error, for each kernel, p and the lambda that the theory selects (min predicted error):
  within  - train on p windows drawn from the M-window subsample, test on the other M - p (R repeats);
  outside - same training draws, test on training windows outside the subsample (only when N > M).
Errors are mean squared errors per output on window-standardised targets.

Run from src/:  python -m qaio.p2_check [config ...]   -> data/indicators/p2_check.csv (+ _summary.csv)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from qaio.kernels import GAMMA_FACTORS, Spectrum, gamma_grid, spectral_bias_error, sqdist
from qaio.windows import OUT as WINDOWS, ROOT

M_CAP = 2000
P_FRACTIONS = (1 / 32, 1 / 16, 1 / 8)
P_REFERENCE = (1 / 4,)                     # beyond the rule, to show where the theory breaks down
LAMBDAS = (1e-5, 1e-4, 1e-3, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
REPEATS = 20
N_OUTSIDE = 1000
GAUSS_SUBSET = (0.25, 1.0, 4.0, 16.0, 64.0)
DEFAULT_CONFIGS = ["m4_hourly/H/short", "solar/H/short", "kdd_cup_2018/H/short", "saugeen/D/short",
                   "electricity/H/short", "sines_K3_snr10.0", "white_noise",
                   "Lorenz/ppp15/clean", "Lorenz/ppp15/noisy"]


def _kernels(F_all: np.ndarray, M: int, tag: str):
    """Kernel functions fixed on the M-window subsample (Huang gamma grid, trace normalised on M)."""
    FM = F_all[:M]
    out = {}
    lin_scale = M / float((FM ** 2).sum())
    out[f"linear{tag}"] = lambda A, B, s=lin_scale: s * (A @ B.T)
    gammas = dict(zip(GAMMA_FACTORS, gamma_grid(FM)))
    for f in GAUSS_SUBSET:
        g = gammas[f]
        out[f"gauss{tag}_{f:g}"] = (lambda A, B, g=g: np.exp(-g * np.maximum(
            (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)))
    return out


def _krr_mse(k, Ftr, Ytr, Fte, Yte, lam):
    K = k(Ftr, Ftr)
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), Ytr)
    return float(np.mean((k(Fte, Ftr) @ alpha - Yte) ** 2))


def check_config(cfg: str, seed: int = 0) -> list[dict]:
    d = np.load(WINDOWS / (cfg.replace("/", "__") + ".npz"))
    X, Y = d["X"].astype(float), d["Y"].astype(float)
    N = len(X)
    M = min(N, M_CAP)
    feats = {"X": X, "z": np.tan(X / 2)}
    kerns = {}
    for inp, F in feats.items():
        kerns.update({name: (k, inp) for name, k in _kernels(F, M, "" if inp == "X" else "_z").items()})
    rng = np.random.default_rng(seed)
    rows = []
    for name, (k, inp) in kerns.items():
        F = feats[inp]
        sp = Spectrum.of(k(F[:M], F[:M]), Y[:M])
        for frac in P_FRACTIONS + P_REFERENCE:
            p = max(2, int(round(M * frac)))
            preds = {lam: spectral_bias_error(sp, p, lam) for lam in LAMBDAS}
            lam_star = min(preds, key=preds.get)
            within, outside = [], []
            for _ in range(REPEATS):
                idx = rng.permutation(M)
                tr, te = idx[:p], idx[p:]
                within.append(_krr_mse(k, F[tr], Y[tr], F[te], Y[te], lam_star))
                if N > M:
                    out = M + rng.choice(N - M, size=min(N_OUTSIDE, N - M), replace=False)
                    outside.append(_krr_mse(k, F[tr], Y[tr], F[out], Y[out], lam_star))
            rows.append({"config": cfg, "N": N, "M": M, "kernel": name, "input": inp, "frac": frac, "p": p,
                         "lambda": lam_star, "predicted": preds[lam_star],
                         "measured_within": float(np.mean(within)),
                         "measured_outside": float(np.mean(outside)) if outside else np.nan,
                         "target_ms": float(np.mean(Y[:M] ** 2))})
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per configuration and p: median relative error of the prediction; agreement of the predicted and
    measured log ratio between the best X-input kernel and the best z-input kernel (two 'sides'); and the
    same for the rule's average over p (option c)."""
    out = []
    for cfg, g in df.groupby("config", sort=False):
        ref = "measured_outside" if g["measured_outside"].notna().all() else "measured_within"
        side = {}
        for frac, h in g.groupby("frac"):
            rel = (h["predicted"] / h[ref] - 1).abs()
            bx, bz = h[h.input == "X"], h[h.input == "z"]
            pr = np.log(bz["predicted"].min() / bx["predicted"].min())
            ms = np.log(bz[ref].min() / bx[ref].min())
            side[frac] = (pr, ms)
            out.append({"config": cfg, "frac": frac, "p": int(h["p"].iloc[0]), "reference": ref,
                        "median_rel_err": float(rel.median()), "max_rel_err": float(rel.max()),
                        "rank_corr_kernels": float(h["predicted"].rank().corr(h[ref].rank())),
                        "pred_log_ratio_z_vs_X": float(pr), "meas_log_ratio_z_vs_X": float(ms),
                        "sign_agrees": bool(np.sign(pr) == np.sign(ms))})
        rule = [side[f] for f in P_FRACTIONS]
        pr, ms = np.mean([a for a, _ in rule]), np.mean([b for _, b in rule])
        out.append({"config": cfg, "frac": "rule(c)", "p": None, "reference": ref,
                    "pred_log_ratio_z_vs_X": float(pr), "meas_log_ratio_z_vs_X": float(ms),
                    "sign_agrees": bool(np.sign(pr) == np.sign(ms))})
    return pd.DataFrame(out)


def main(argv=None):
    cfgs = (argv if argv else sys.argv[1:]) or DEFAULT_CONFIGS
    rows = []
    for cfg in cfgs:
        print("...", cfg, flush=True)
        rows += check_config(cfg)
    df = pd.DataFrame(rows)
    out = ROOT / "data" / "indicators"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "p2_check.csv", index=False)
    s = summarise(df)
    s.to_csv(out / "p2_check_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    return df, s


if __name__ == "__main__":
    main()
