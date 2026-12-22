"""Rescore the published dysts classical forecasts on the full horizon, with MASE.

Background (checked 2026-10-28): in the released benchmark results, each model stores a
forecast of H = 2 periods (30 points at 15 points/period, 200 at 100), but the stored
ground truth ("values") and therefore the published scores cover only the first H-1
points (test trajectory indices [fit, fit+H-1)). The full ground truth is available in the
released test trajectories, so we rescore every stored forecast on all H points.

Protocol (Gilpin 2021, supplement Sec. VII): models are fitted on the first 10 periods of
the test trajectory (fit = 150 or 1000 points) and forecast the last 2 periods.

MASE follows the GluonTS/GIFT-Eval definition: mean absolute error divided by the
in-sample mean absolute seasonal difference of the fitting window, with seasonality m.
Primary m = points per period (one dominant period); m = 1 is stored as well.

Noisy variant: the published noisy results were NOT computed on the released *_noise
trajectories (weak Langevin forcing) but on the noise-free test trajectory plus additive
noise of ~20% of the signal std, with an unreleased realisation. They are kept as published
(29-point sMAPE) but not rescored.

Output: data/baselines/dysts_classical_rescored.csv
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DYSTS = ROOT / "data" / "raw" / "dysts_data" / "dysts_data"
OUT = ROOT / "data" / "baselines" / "dysts_classical_rescored.csv"


def _load(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return json.load(f)


def _find(stem: str) -> Path:
    for p in (Path(str(stem)), Path(str(stem) + ".gz")):
        if p.exists():
            return p
    raise FileNotFoundError(stem)


def smape(y, f):  # darts definition, in percent
    y, f = np.asarray(y, float), np.asarray(f, float)
    return 100.0 * np.mean(2.0 * np.abs(y - f) / (np.abs(y) + np.abs(f)))


def mase(y, f, past, m):
    past = np.asarray(past, float)
    scale = np.mean(np.abs(past[m:] - past[:-m]))
    return np.mean(np.abs(np.asarray(y) - np.asarray(f))) / scale


def main() -> None:
    rows = []
    for ppp in (15, 100):
        fit, H = 10 * ppp, 2 * ppp
        for noise in ("clean", "noisy"):
            sfx = "_noise" if noise == "noisy" else ""
            traj = _load(_find(DYSTS / "data" / f"test_univariate__pts_per_period_{ppp}__periods_12{sfx}.json"))
            res = _load(_find(DYSTS / "benchmarks" / "results" /
                              f"results_test_univariate__pts_per_period_{ppp}__periods_12{sfx}.json"))
            for system, models in res.items():
                x = np.asarray(traj[system]["values"], float)
                past, y = x[:fit], x[fit:fit + H]
                stored_truth = np.asarray(models.get("values", []), float)
                truth_ok = len(stored_truth) > 0 and np.allclose(stored_truth, x[fit:fit + len(stored_truth)])
                for model, d in models.items():
                    if not isinstance(d, dict) or "prediction" not in d:
                        continue
                    f = np.asarray(d["prediction"], float)
                    # Rescoring is only valid when the stored ground truth comes from the released
                    # trajectory. This holds for the noise-free files. The published *noisy* results were
                    # computed on the noise-free test trajectory plus ~20% additive noise whose realisation
                    # was not released (checked 2026-10-28), so they cannot be rescored.
                    ok = truth_ok and f.shape == y.shape and np.all(np.isfinite(f))
                    n_pub = len(stored_truth)
                    rows.append({
                        "system": system, "granularity": ppp, "noise": noise, "model": model,
                        "horizon": H, "fit_len": fit, "stored_truth_len": n_pub,
                        "stored_truth_matches_traj": truth_ok,
                        "smape_published": d.get("smape"),
                        "smape_recomputed_published_window": smape(stored_truth, f[:n_pub]) if n_pub and np.all(np.isfinite(f)) else np.nan,
                        "smape": smape(y, f) if ok else np.nan,
                        "mae": float(np.mean(np.abs(y - f))) if ok else np.nan,
                        "mse": float(np.mean((y - f) ** 2)) if ok else np.nan,
                        f"mase_m{ppp}": mase(y, f, past, ppp) if ok else np.nan,
                        "mase_m1": mase(y, f, past, 1) if ok else np.nan,
                    })
    df = pd.DataFrame(rows)
    # unify the seasonal MASE column name
    df["mase"] = df["mase_m15"].fillna(df.get("mase_m100"))
    df.to_csv(OUT, index=False)

    chk = df.dropna(subset=["smape_published", "smape_recomputed_published_window"])
    rel = np.abs(chk.smape_published - chk.smape_recomputed_published_window) / chk.smape_published.abs().clip(lower=1e-12)
    print(f"rows: {len(df)}; forecasts with valid shape: {df.smape.notna().sum()}")
    print(f"stored truth matches trajectory: {df.drop_duplicates(['system','granularity','noise']).stored_truth_matches_traj.mean():.3f}")
    print(f"published sMAPE reproduced (rel. err < 1e-6): {(rel < 1e-6).mean():.3f} of {len(chk)}")
    s = df[df.granularity == 15].groupby(["noise"]).apply(
        lambda g: pd.Series({"median_smape_29": g.smape_published.median(), "median_smape_30": g.smape.median(),
                             "median_mase": g.mase.median()}))
    print(s)


if __name__ == "__main__":
    main()
