"""Classical baselines evaluated with exactly the GIFT-Eval evaluation code path.

* `evaluate`            : gluonts.evaluate_model with GIFT-Eval's metric set and arguments.
* `gift_eval_check`     : reproduce published leaderboard numbers (pipeline-fidelity check).
* `synthetic_baselines` : run the same classical models (+ oracle) on the synthetic processes.

Run from src/:  python -m qaio.classical check     |   python -m qaio.classical synthetic
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("GIFT_EVAL", str(ROOT / "data" / "raw" / "gift_eval"))

from gluonts.dataset.common import ListDataset  # noqa: E402
from gluonts.dataset.split import split  # noqa: E402
from gluonts.ev.metrics import MAE, MASE, MSE, SMAPE, MeanWeightedSumQuantileLoss  # noqa: E402
from gluonts.ext.statsforecast import (  # noqa: E402
    AutoARIMAPredictor, AutoETSPredictor, AutoThetaPredictor, NaivePredictor, SeasonalNaivePredictor,
)
from gluonts.model import evaluate_model  # noqa: E402
from gluonts.model.forecast import SampleForecast  # noqa: E402
from gluonts.time_feature import get_seasonality  # noqa: E402

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
METRICS = [MSE(forecast_type="mean"), MAE(), MASE(), SMAPE(),
           MeanWeightedSumQuantileLoss(quantile_levels=QUANTILES)]
COLS = {"MASE[0.5]": "MASE", "mean_weighted_sum_quantile_loss": "CRPS", "sMAPE[0.5]": "sMAPE",
        "MSE[mean]": "MSE", "MAE[0.5]": "MAE"}

MODELS = {
    "Naive": lambda H, m: NaivePredictor(prediction_length=H, quantile_levels=QUANTILES),
    "Seasonal_Naive": lambda H, m: SeasonalNaivePredictor(prediction_length=H, season_length=m,
                                                           quantile_levels=QUANTILES),
    "Auto_ETS": lambda H, m: AutoETSPredictor(prediction_length=H, season_length=m, quantile_levels=QUANTILES),
    "Auto_ARIMA": lambda H, m: AutoARIMAPredictor(prediction_length=H, season_length=m,
                                                   quantile_levels=QUANTILES),
    "Auto_Theta": lambda H, m: AutoThetaPredictor(prediction_length=H, season_length=m,
                                                   quantile_levels=QUANTILES),
}


def evaluate(predictor, test_data, season_length: int) -> dict:
    """Same call as in GIFT-Eval's notebooks."""
    res = evaluate_model(predictor, test_data=test_data, metrics=METRICS, batch_size=512, axis=None,
                         mask_invalid_label=True, allow_nan_forecast=False, seasonality=season_length)
    return {COLS[k]: float(res[k].iloc[0]) for k in COLS}


# ---------------------------------------------------------------------------
# 1) Pipeline-fidelity check against the published leaderboard
# ---------------------------------------------------------------------------
CHECK = [  # (raw name, term, models) -- small, diverse short-term configurations.
    # AutoETS on hourly data (season length 24) is slow on a laptop; checked on lower frequencies only.
    ("hospital", "short", ["Seasonal_Naive", "Auto_ETS"]),
    ("us_births/D", "short", ["Seasonal_Naive", "Auto_ETS"]),
    ("saugeenday/D", "short", ["Seasonal_Naive", "Auto_ETS"]),
    ("covid_deaths", "short", ["Seasonal_Naive", "Auto_ETS"]),
    ("ett1/H", "short", ["Seasonal_Naive"]),
    ("m4_hourly", "short", ["Seasonal_Naive"]),
]


def gift_eval_check() -> pd.DataFrame:
    from gift_eval.data import Dataset
    from qaio.manifest import gift_eval_configs

    cfg_name = {(raw, term): cfg for raw, term, cfg in gift_eval_configs()}
    pub = pd.read_csv(ROOT / "data" / "baselines" / "gift_eval_classical.csv")
    rows = []
    for raw, term, models in CHECK:
        probe = Dataset(name=raw, term=term, to_univariate=False)
        ds = Dataset(name=raw, term=term, to_univariate=probe.target_dim > 1)
        m = get_seasonality(ds.freq)
        for model in models:
            t0 = time.time()
            # No truncation: the published Seasonal Naive numbers are reproduced exactly only on the full history.
            ours = evaluate(MODELS[model](ds.prediction_length, m), ds.test_data, m)
            p = pub[(pub.config == cfg_name[(raw, term)]) & (pub.model_folder == model)].iloc[0]
            rows.append({"config": cfg_name[(raw, term)], "model": model, "secs": round(time.time() - t0, 1),
                         "MASE_ours": ours["MASE"], "MASE_pub": p["MASE"],
                         "CRPS_ours": ours["CRPS"], "CRPS_pub": p["CRPS"]})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["MASE_relerr"] = (df.MASE_ours - df.MASE_pub).abs() / df.MASE_pub
    df["CRPS_relerr"] = (df.CRPS_ours - df.CRPS_pub).abs() / df.CRPS_pub
    df.to_csv(ROOT / "data" / "baselines" / "gift_eval_reproduction_check.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 2) Synthetic processes
# ---------------------------------------------------------------------------
# Aksu et al. (2024, App. A) state that statistical baselines were truncated to the last 1000 points.
# On synthetic data (series of 960-1176 points) we apply this limit; it is (nearly) non-binding.
SYNTH_CONTEXT = 1000


def truncated(predictor, max_len: int):
    """Limit the history passed to a statsforecast model (AutoARIMA with m=24 is otherwise very slow)."""
    orig = predictor.predict_item

    def predict_item(entry):
        e = dict(entry)
        e["target"] = np.asarray(entry["target"])[-max_len:]
        e["start"] = entry["start"] + (len(entry["target"]) - len(e["target"]))
        return orig(e)

    predictor.predict_item = predict_item
    return predictor


class OraclePredictor:
    """Returns the stored Bayes-optimal conditional mean as a point forecast."""

    def __init__(self, oracle: dict[tuple[str, int], np.ndarray], prediction_length: int):
        self.oracle, self.prediction_length = oracle, prediction_length

    def predict(self, dataset, **kwargs):
        for entry in dataset:
            t0 = len(entry["target"])
            f = self.oracle[(entry["item_id"], t0)]
            yield SampleForecast(samples=f[None, :], start_date=entry["start"] + t0, item_id=entry["item_id"])


def synthetic_baselines(shard: int = 0, n_shards: int = 1) -> pd.DataFrame:
    sdir = ROOT / "data" / "processed" / "synthetic"
    man = json.load(open(sdir / "manifest.json"))
    p = man["protocol"]
    H, W, m = p["horizon"], p["n_windows"], 24
    start = pd.Period(p["start"], freq=p["freq"])
    rows = []
    for i, s in enumerate(man["settings"]):
        if i % n_shards != shard:
            continue
        d = np.load(sdir / s["file"])
        items = [{"item_id": f"{s['name']}_{r}", "start": start, "target": d["target"][r]}
                 for r in range(d["target"].shape[0])]
        ds = ListDataset(items, freq=p["freq"])
        _, test_tmpl = split(ds, offset=-H * W)
        test_data = test_tmpl.generate_instances(prediction_length=H, windows=W, distance=H)
        oracle = {(f"{s['name']}_{r}", int(t0)): d["oracle"][r, k]
                  for r in range(d["target"].shape[0]) for k, t0 in enumerate(d["window_origins"])}
        # AutoARIMA uses a non-seasonal search (m=1) on synthetic data: the seasonal search with m=24 takes
        # minutes per series, and 18/20 processes have no period-24 structure. Seasonal structure is still
        # covered by Seasonal Naive, AutoETS and AutoTheta with m=24, and by the oracle.
        preds = {name: truncated(f(H, 1 if name == "Auto_ARIMA" else m), SYNTH_CONTEXT)
                 for name, f in MODELS.items()}
        preds["Oracle"] = OraclePredictor(oracle, H)
        for name, pr in preds.items():
            t0 = time.time()
            r = evaluate(pr, test_data, m)
            if name == "Oracle":
                r["CRPS"] = np.nan  # point forecast only
            rows.append({"config": s["name"], "model": name, **r, "secs": round(time.time() - t0, 2)})
        print(s["name"], {x["model"]: round(x["MASE"], 3) for x in rows if x["config"] == s["name"]}, flush=True)
    df = pd.DataFrame(rows)
    name = "synthetic_classical.csv" if n_shards == 1 else f"synthetic_classical_shard{shard}of{n_shards}.csv"
    df.to_csv(ROOT / "data" / "baselines" / name, index=False)
    return df


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    if what == "check":
        out = gift_eval_check()
    else:
        shard, n = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
        out = synthetic_baselines(shard, n)
    print(out.to_string())
