"""Build the candidate benchmark pool (Step 1) and extract published classical baselines.

Outputs (small, tracked in git):
    data/manifest/candidate_pool.csv       one row per benchmark configuration
    data/baselines/gift_eval_classical.csv long table: config x classical model x metrics
    data/baselines/gift_eval_all_models.csv same, all 158 leaderboard models (context only)
    data/baselines/dysts_classical.csv      long table: system x granularity x noise x model x metrics

Usage (from repo root, with GIFT_EVAL pointing at data/raw/gift_eval):
    python -m qaio.manifest
"""
from __future__ import annotations

import glob
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
GE_REPO = RAW / "gift-eval-repo"
DYSTS = RAW / "dysts_data" / "dysts_data"
OUT_MANIFEST = ROOT / "data" / "manifest"
OUT_BASE = ROOT / "data" / "baselines"

CLASSICAL_TYPES = {"statistical", "deep-learning"}

# ---------------------------------------------------------------------------
# GIFT-Eval
# ---------------------------------------------------------------------------
SHORT = ("m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly electricity/15T electricity/H "
         "electricity/D electricity/W solar/10T solar/H solar/D solar/W hospital covid_deaths us_births/D "
         "us_births/M us_births/W saugeenday/D saugeenday/M saugeenday/W temperature_rain_with_missing "
         "kdd_cup_2018_with_missing/H kdd_cup_2018_with_missing/D car_parts_with_missing restaurant "
         "hierarchical_sales/D hierarchical_sales/W LOOP_SEATTLE/5T LOOP_SEATTLE/H LOOP_SEATTLE/D SZ_TAXI/15T "
         "SZ_TAXI/H M_DENSE/H M_DENSE/D ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D ett2/W "
         "jena_weather/10T jena_weather/H jena_weather/D bitbrains_fast_storage/5T bitbrains_fast_storage/H "
         "bitbrains_rnd/5T bitbrains_rnd/H bizitobs_application bizitobs_service bizitobs_l2c/5T "
         "bizitobs_l2c/H").split()
MED_LONG = ("electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H LOOP_SEATTLE/5T "
            "LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T ett2/H jena_weather/10T "
            "jena_weather/H bitbrains_fast_storage/5T bitbrains_rnd/5T bizitobs_application bizitobs_service "
            "bizitobs_l2c/5T bizitobs_l2c/H").split()
PRETTY = {"saugeenday": "saugeen", "temperature_rain_with_missing": "temperature_rain",
          "kdd_cup_2018_with_missing": "kdd_cup_2018", "car_parts_with_missing": "car_parts"}


def gift_eval_configs() -> list[tuple[str, str, str]]:
    """(raw ds_name, term, leaderboard config string) exactly as in GIFT-Eval's notebooks."""
    props = json.load(open(GE_REPO / "notebooks" / "dataset_properties.json"))
    out = []
    for ds_name in SHORT:
        for term in ("short", "medium", "long"):
            if term != "short" and ds_name not in MED_LONG:
                continue
            if "/" in ds_name:
                key, freq = ds_name.split("/")
                key = PRETTY.get(key.lower(), key.lower())
            else:
                key = PRETTY.get(ds_name.lower(), ds_name.lower())
                freq = props[key]["frequency"]
            out.append((ds_name, term, f"{key}/{freq}/{term}"))
    return out


def gift_eval_pool() -> pd.DataFrame:
    os.environ.setdefault("GIFT_EVAL", str(RAW / "gift_eval"))
    from gift_eval.data import Dataset  # noqa: WPS433 (import after env var)
    from gluonts.time_feature import get_seasonality

    rows = []
    for ds_name, term, cfg in gift_eval_configs():
        mv = Dataset(name=ds_name, term=term, to_univariate=False)
        target_dim = mv.target_dim
        ds = Dataset(name=ds_name, term=term, to_univariate=target_dim > 1)
        lengths = np.array([len(np.asarray(e["target"])) for e in ds.gluonts_dataset])
        rows.append({
            "family": "gift_eval", "config": cfg, "source_name": ds_name, "term": term,
            "freq": ds.freq, "season_length": get_seasonality(ds.freq),
            "prediction_length": ds.prediction_length, "test_windows": ds.windows,
            "num_variates": target_dim, "n_series_univariate": len(lengths),
            "len_min": int(lengths.min()), "len_median": float(np.median(lengths)),
            "len_max": int(lengths.max()),
        })
        print(f"{cfg:40s} H={ds.prediction_length:4d} w={ds.windows:2d} n={len(lengths)}")
    return pd.DataFrame(rows)


def gift_eval_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for folder in sorted(glob.glob(str(GE_REPO / "results" / "*"))):
        res, cfgf = Path(folder) / "all_results.csv", Path(folder) / "config.json"
        if not res.exists() or not cfgf.exists():
            continue
        meta = json.load(open(cfgf))
        df = pd.read_csv(res)
        df["model_folder"] = Path(folder).name
        df["model_type"] = meta.get("model_type")
        df["testdata_leakage"] = meta.get("testdata_leakage")
        frames.append(df)
    allm = pd.concat(frames, ignore_index=True).rename(columns={
        "dataset": "config",
        "eval_metrics/MASE[0.5]": "MASE",
        "eval_metrics/mean_weighted_sum_quantile_loss": "CRPS",
        "eval_metrics/sMAPE[0.5]": "sMAPE",
        "eval_metrics/MSE[mean]": "MSE",
    })
    keep = ["config", "model", "model_folder", "model_type", "testdata_leakage", "MASE", "CRPS", "sMAPE", "MSE"]
    allm = allm[keep]
    classical = allm[allm["model_type"].isin(CLASSICAL_TYPES)].reset_index(drop=True)
    return classical, allm


# ---------------------------------------------------------------------------
# dysts
# ---------------------------------------------------------------------------
def _load(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return json.load(f)


def dysts_results() -> pd.DataFrame:
    rows = []
    for gran in (15, 100):
        for noise in ("clean", "noisy"):
            suffix = "_noise" if noise == "noisy" else ""
            stem = f"results_test_univariate__pts_per_period_{gran}__periods_12{suffix}.json"
            cands = [DYSTS / "benchmarks" / "results" / stem, DYSTS / "benchmarks" / "results" / (stem + ".gz")]
            path = next((p for p in cands if p.exists()), None)
            if path is None:
                print("missing", stem)
                continue
            res = _load(path)
            for system, models in res.items():
                for model, d in models.items():
                    if not isinstance(d, dict):
                        continue
                    rows.append({
                        "system": system, "granularity": gran, "noise": noise, "model": model,
                        "horizon": len(d.get("prediction", [])),
                        **{k: d.get(k) for k in ("smape", "mse", "mae", "r2_score")},
                    })
    return pd.DataFrame(rows)


def dysts_pool(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (system, gran, noise), g in res.groupby(["system", "granularity", "noise"]):
        g = g.dropna(subset=["smape"])
        best = g.loc[g["smape"].idxmin()] if len(g) else None
        rows.append({
            "family": "dysts", "config": f"{system}/ppp{gran}/{noise}", "source_name": system,
            "granularity": gran, "noise": noise, "prediction_length": int(g["horizon"].max()) if len(g) else None,
            "n_classical_models": len(g),
            "best_classical_model": None if best is None else best["model"],
            "best_classical_sMAPE": None if best is None else best["smape"],
            # Published noisy results were computed on an unreleased noise realisation and cannot be
            # matched to model inputs. The noisy variant used in the study is our seeded recreation
            # (data/processed/dysts_noisy, 20% additive noise); its classical references are our own.
            "published_baselines_usable": noise == "clean",
            "data_source": ("dysts_data released test trajectory" if noise == "clean"
                            else "recreated: clean test trajectory + 20% additive noise (qaio.dysts_noisy)"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------
def synthetic_pool() -> pd.DataFrame:
    man = json.load(open(ROOT / "data" / "processed" / "synthetic" / "manifest.json"))
    p = man["protocol"]
    return pd.DataFrame([{
        "family": "synthetic", "config": s["name"], "source_name": s["family"],
        "params": json.dumps(s["params"]), "probes": s["probes"], "freq": p["freq"], "season_length": 24,
        "prediction_length": p["horizon"], "test_windows": p["n_windows"],
        "n_series_univariate": p["n_realisations"], "len_min": p["series_len"],
        "len_median": p["series_len"], "len_max": p["series_len"],
    } for s in man["settings"]])


def main() -> None:
    OUT_MANIFEST.mkdir(parents=True, exist_ok=True)
    OUT_BASE.mkdir(parents=True, exist_ok=True)

    ge_classical, ge_all = gift_eval_results()
    ge_classical.to_csv(OUT_BASE / "gift_eval_classical.csv", index=False)
    ge_all.to_csv(OUT_BASE / "gift_eval_all_models.csv", index=False)

    ge = gift_eval_pool()
    best = (ge_classical.dropna(subset=["MASE"]).sort_values("MASE").groupby("config").first()
            [["model", "MASE"]].rename(columns={"model": "best_classical_model", "MASE": "best_classical_MASE"}))
    snaive = (ge_classical[ge_classical["model_folder"].str.lower() == "seasonal_naive"]
              .set_index("config")["MASE"].rename("seasonal_naive_MASE"))
    nmod = ge_classical.groupby("config")["model"].nunique().rename("n_classical_models")
    ge = ge.join(best, on="config").join(snaive, on="config").join(nmod, on="config")

    dres = dysts_results()
    dres.to_csv(OUT_BASE / "dysts_classical.csv", index=False)
    dy = dysts_pool(dres)

    syn = synthetic_pool()
    syn["n_classical_models"] = 0  # computed by us in a later step (same implementations as GIFT-Eval)

    pool = pd.concat([ge, dy, syn], ignore_index=True)
    # Primary pool (decided in Step 1, see paper Sec. "Benchmark Selection"):
    #   GIFT-Eval short-term only; dysts 15 points per period only (clean + noisy); all synthetic.
    pool["in_primary_pool"] = (
        ((pool["family"] == "gift_eval") & (pool["term"] == "short"))
        | ((pool["family"] == "dysts") & (pool["granularity"] == 15))
        | (pool["family"] == "synthetic")
    )
    pool.to_csv(OUT_MANIFEST / "candidate_pool.csv", index=False)
    print(pool.groupby(["family", "in_primary_pool"]).size())


if __name__ == "__main__":
    main()
