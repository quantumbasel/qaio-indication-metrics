"""Re-run the 16 published dysts forecasting models (Darts) on the recreated noisy series.

Protocol, following the published univariate benchmark code (dysts_data/benchmarks/
"univariate benchmarks"/compute_benchmarks_noise_coarse.py) as closely as a current Darts allows:
  * hyperparameters: the published per-system values tuned on the noise-free TRAINING trajectory
    (hyperparameters_train_univariate__pts_per_period_15__periods_12.json); not re-tuned;
  * fit on the first 150 points (10 periods) of the (noisy) test series, forecast 30 points;
  * other hyperparameters at library defaults; fixed random seeds where the model accepts one.

Deviations from the original (documented in the paper): Darts 0.32 / PyTorch 2.5 instead of
Darts 0.10.1 / PyTorch 1.8.1; scored on all 30 forecast points; MASE added.

As a pipeline check, the same code is run on the noise-free series for comparison with the
published noise-free results (`--variant clean`).

Output: one JSON line per (system, model) in data/baselines/dysts_darts_<variant>.jsonl (resumable).

Usage (from src/):
    python -m qaio.dysts_darts --variant noisy --workers 8
    python -m qaio.dysts_darts --variant clean --systems Lorenz Rossler --workers 2
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DYSTS = ROOT / "data" / "raw" / "dysts_data" / "dysts_data"
HP_FILE = DYSTS / "benchmarks" / "hyperparameters" / "hyperparameters_train_univariate__pts_per_period_15__periods_12.json"
CLEAN_FILE = DYSTS / "data" / "test_univariate__pts_per_period_15__periods_12.json.gz"
NOISY_FILE = ROOT / "data" / "processed" / "dysts_noisy" / "test_univariate_ppp15_obsnoise20.json.gz"
OUT_DIR = ROOT / "data" / "baselines"
FIT, H, M = 150, 30, 15
SEED = 0
TORCH_MODELS = {"NBEATSModel", "TCNModel", "TransformerModel", "RNNModel"}


def _series(variant: str) -> dict[str, np.ndarray]:
    if variant == "clean":
        with gzip.open(CLEAN_FILE, "rt") as f:
            return {k: np.asarray(v["values"], float) for k, v in json.load(f).items()}
    with gzip.open(NOISY_FILE, "rt") as f:
        return {k: np.asarray(v["values"], float) for k, v in json.load(f)["systems"].items()}


def _make_model(name: str, hp: dict):
    import darts.models as dm
    from darts.utils.utils import ModelMode, SeasonalityMode

    hp = dict(hp)
    for k, v in list(hp.items()):
        if "season" in k and isinstance(v, str):
            hp[k] = getattr(SeasonalityMode, v)
        if k == "trend" and isinstance(v, str):
            hp[k] = getattr(ModelMode, v)
    hp.pop("lags_exog", None)  # removed from Darts; was None in all published runs
    if name in TORCH_MODELS:
        hp.setdefault("random_state", SEED)
        hp["pl_trainer_kwargs"] = {"accelerator": "cpu", "enable_progress_bar": False,
                                   "enable_model_summary": False, "logger": False}
    if name == "RandomForest":
        hp.setdefault("random_state", SEED)
        cls = getattr(dm, "RandomForest", None) or getattr(dm, "RandomForestModel")
        return cls(**hp)
    return getattr(dm, name)(**hp)


def _metrics(y, f, past):
    y, f, past = np.asarray(y), np.asarray(f), np.asarray(past)
    scale = np.mean(np.abs(past[M:] - past[:-M]))
    return {
        "smape": float(100 * np.mean(2 * np.abs(y - f) / (np.abs(y) + np.abs(f)))),
        "mae": float(np.mean(np.abs(y - f))),
        "mse": float(np.mean((y - f) ** 2)),
        "mase": float(np.mean(np.abs(y - f)) / scale),
    }


def run_system(args):
    system, variant, hps, x = args
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from darts import TimeSeries

    import pandas as pd

    past, y = x[:FIT], x[FIT:FIT + H]
    ts = TimeSeries.from_values(past)  # integer (range) time index, as in the published code
    # Prophet requires a datetime index; we use a daily index (Prophet's weekly/yearly seasonality
    # terms are then available but, with 150 points, only the weekly one can be active).
    ts_dt = TimeSeries.from_times_and_values(pd.date_range("2000-01-01", periods=FIT, freq="D"), past)
    rows = []
    for name, hp in hps.items():
        t0 = time.time()
        row = {"system": system, "noise": variant, "model": name, "hyperparameters": hp}
        try:
            model = _make_model(name, hp)
            model.fit(ts_dt if name == "Prophet" else ts)
            f = np.squeeze(model.predict(H).values()).astype(float)
            row.update({"prediction": f.tolist(), **_metrics(y, f, past), "ok": True})
        except Exception as e:  # noqa: BLE001
            row.update({"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        row["secs"] = round(time.time() - t0, 2)
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["noisy", "clean"], default="noisy")
    ap.add_argument("--systems", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    hps_all = json.load(open(HP_FILE))
    series = _series(a.variant)
    systems = [s for s in sorted(hps_all) if s in series and (not a.systems or s in a.systems)]
    out = OUT_DIR / f"dysts_darts_{a.variant}.jsonl"
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            if r.get("ok"):
                done.add((r["system"], r["model"]))
    jobs = []
    for s in systems:
        hps = {m: hp for m, hp in hps_all[s].items()
               if (not a.models or m in a.models) and (s, m) not in done}
        if hps:
            jobs.append((s, a.variant, hps, series[s]))
    print(f"{len(jobs)} systems to run on {a.workers} workers -> {out}", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool, open(out, "a") as fout:
        for i, rows in enumerate(pool.imap_unordered(run_system, jobs), 1):
            for r in rows:
                fout.write(json.dumps(r) + "\n")
            fout.flush()
            bad = [r["model"] for r in rows if not r["ok"]]
            print(f"[{i}/{len(jobs)}] {rows[0]['system']} {time.time() - t0:.0f}s"
                  + (f" failed: {bad}" if bad else ""), flush=True)


if __name__ == "__main__":
    main()
