"""Noisy dysts variant (option b) and statistical baselines on clean and noisy dysts.

Why: the published dysts *noisy* benchmark results were computed on the noise-free test
trajectory plus additive noise of ~20% of the signal scale, with a realisation that was not
released (checked 2026-10-28). We therefore recreate that setting with a fixed seed:

    noisy = clean_test + N(0, (0.2 * sd_ref)^2),  i.i.d. per time step,

where sd_ref is the standard deviation of the system's noise-free TRAINING trajectory
(a different initial condition), i.e. the "scale of the dynamical variable" measured on a
reference trajectory without noise, as in Gilpin (2021, supplement Sec. VII.A). Noise is added to
the whole series (fitting window and forecast targets), matching the published noisy setting.

Protocol (granularity 15 points/period): fit on the first 150 points, forecast 30.

Outputs
    data/processed/dysts_noisy/test_univariate_ppp15_obsnoise20.json.gz  (canonical, committed)
    data/baselines/dysts_statistical.csv  (our statistical baselines, clean + noisy)

Run from src/:  python -m qaio.dysts_noisy generate | baselines
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DYSTS_DATA = ROOT / "data" / "raw" / "dysts_data" / "dysts_data" / "data"
OUT_DIR = ROOT / "data" / "processed" / "dysts_noisy"
OUT_FILE = OUT_DIR / "test_univariate_ppp15_obsnoise20.json.gz"
NOISE_FRAC = 0.20
BASE_SEED = 20261028
PPP, FIT, H = 15, 150, 30


def _load(name: str) -> dict:
    with gzip.open(DYSTS_DATA / name, "rt") as f:
        return json.load(f)


def generate() -> None:
    train = _load("train_univariate__pts_per_period_15__periods_12.json.gz")
    test = _load("test_univariate__pts_per_period_15__periods_12.json.gz")
    out = {}
    for i, system in enumerate(sorted(test)):
        clean = np.asarray(test[system]["values"], float)
        tr = np.asarray(train[system]["values"], float)
        if np.all(np.isfinite(tr)):
            sd_ref, ref = float(np.std(tr)), "train"
        else:  # e.g. PiecewiseCircuit: training trajectory failed to integrate (NaNs)
            sd_ref, ref = float(np.std(clean[:FIT])), "test_fit_window"
        seed = BASE_SEED + i
        noise = np.random.default_rng(seed).normal(0.0, NOISE_FRAC * sd_ref, size=clean.shape)
        out[system] = {"values": (clean + noise).tolist(), "clean": clean.tolist(),
                       "noise_sd": NOISE_FRAC * sd_ref, "sd_ref": sd_ref, "sd_ref_source": ref, "seed": seed,
                       "dt": test[system].get("dt")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT_FILE, "wt") as f:
        json.dump({"protocol": {"noise_frac": NOISE_FRAC, "base_seed": BASE_SEED, "ppp": PPP,
                                "fit": FIT, "horizon": H, "seed_rule": "BASE_SEED + index in sorted(system names)",
                                "sd_ref": "std of noise-free training trajectory (fallback: noise-free test fitting window if the training trajectory contains NaNs)"},
                   "systems": out}, f)
    print(f"wrote {len(out)} systems -> {OUT_FILE}")


def baselines(only: str | None = None) -> pd.DataFrame:
    from gluonts.dataset.common import ListDataset
    from gluonts.dataset.split import split
    from qaio.classical import MODELS, evaluate

    clean = _load("test_univariate__pts_per_period_15__periods_12.json.gz")
    with gzip.open(OUT_FILE, "rt") as f:
        noisy = json.load(f)["systems"]
    start = pd.Period("2000-01-01 00:00", freq="h")
    rows = []
    for variant, series in (("clean", {k: v["values"] for k, v in clean.items()}),
                            ("noisy", {k: v["values"] for k, v in noisy.items()})):
        if only and variant != only:
            continue
        names = sorted(series)
        for name in names:  # per-system scores (single window each)
            ds = ListDataset([{"item_id": name, "start": start, "target": np.asarray(series[name][:FIT + H])}],
                             freq="h")
            _, tmpl = split(ds, offset=-H)
            test_data = tmpl.generate_instances(prediction_length=H, windows=1, distance=H)
            for model, make in MODELS.items():
                t0 = time.time()
                try:
                    r = evaluate(make(H, PPP), test_data, PPP)
                except Exception as e:  # noqa: BLE001
                    r = {"MASE": np.nan, "CRPS": np.nan, "sMAPE": np.nan, "MSE": np.nan, "MAE": np.nan}
                    print("fail", variant, name, model, str(e)[:80])
                rows.append({"system": name, "noise": variant, "model": model, **r,
                             "secs": round(time.time() - t0, 2)})
        print(variant, "done", flush=True)
    df = pd.DataFrame(rows)
    name = "dysts_statistical.csv" if not only else f"dysts_statistical_{only}.csv"
    df.to_csv(ROOT / "data" / "baselines" / name, index=False)
    return df


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "generate") == "generate":
        generate()
    else:
        baselines(sys.argv[2] if len(sys.argv) > 2 else None)
