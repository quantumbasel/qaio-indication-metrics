"""Input pipeline shared by the quantum and the capacity-matched classical models (Step 1 decisions).

Order of operations for one forecast (per series, per window):
  1. Missing values in the history: last observation carried forward (leading gaps: first
     observed value carried backward). Missing values in forecast targets are excluded from the
     metrics (GIFT-Eval's ``mask_invalid_label``).
  2. log1p for count/sales datasets (LOG1P_DATASETS); forecasts are back-transformed with expm1
     and scored on the original scale.
  3. Lag inputs: D_IN values = domain seasonal lags (SEASONAL_LAGS) + most recent lags 1, 2, ...
     A seasonal lag is kept only if the median fitting history in the configuration is at least
     2x the lag (enough training examples); dropped lags are replaced by further recent lags.
     For individual series shorter than the largest lag, unavailable inputs are left-padded with
     the earliest observed value (standard practice for short contexts).
  4. Window normalisation (decided 2026-11-12, qaio.windows): inputs and targets are standardised with
     the mean and standard deviation of the last max(max_lag, NORM_SPAN_H_MULT * H) points of history
     before the origin; sigma is floored at max(C_FLOOR x the series' training std, SIGMA_FLOOR);
     forecasts are de-standardised.
  5. Bounded encoding range: z -> 2*arctan(z), in (-pi, pi), for angle encodings. The quantum models and
     the matched twins get exactly these inputs; the other C_cap models tune their input, z or
     2 arctan z (qaio.classical_refs, decided 2026-11-12).
  6. Multi-step strategy: direct (multi-output) for every model (decided 2026-11-18).
  7. Validation (for tuning only): GIFT-Eval -> last horizon-length window of the training part;
     dysts -> the separate training trajectory (fit 150, validate 30), as in Gilpin (2021);
     synthetic -> the horizon-length window immediately before the first test window.

Running this module writes data/manifest/input_pipeline.csv (lags, log1p flag per configuration).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D_IN = 6            # number of lag inputs per forecast (decided; tied to the qubit budget)
MIN_HISTORY_FACTOR = 2
SIGMA_FLOOR = 1e-6
# Series-eligibility rule for the series subsampling stage (decided 2026-10-29): a series whose
# values are more than half missing is not eligible. Affects KDD Cup 2018 (10/270 hourly,
# 8/270 daily series) and car parts (165/2,674 series); no other dataset in the primary pool.
MAX_MISSING_FRAC = 0.5


def series_eligible(target) -> bool:
    x = np.asarray(target, dtype=float)
    return bool(np.isnan(x).mean() <= MAX_MISSING_FRAC)

# Count / sales targets (non-negative integers): units sold, visitors, patients, deaths, births.
LOG1P_DATASETS = {"car_parts", "restaurant", "hierarchical_sales", "hospital", "covid_deaths", "us_births"}

# (dataset key, frequency) -> (seasonal lags in priority order, use case, rationale)
# Frequencies follow GIFT-Eval's configuration names.
SEASONAL_LAGS: dict[tuple[str, str], tuple[list[int], str, str]] = {
    # --- Energy -----------------------------------------------------------------------------
    ("electricity", "15T"): ([96, 672], "electricity consumption of individual clients",
                             "same quarter-hour yesterday and last week (daily and weekly load cycles)"),
    ("electricity", "H"): ([24, 168], "electricity consumption of individual clients",
                           "same hour yesterday and last week (daily and weekly load cycles)"),
    ("electricity", "D"): ([7, 364], "electricity consumption of individual clients",
                           "same weekday last week and last year (weekly and annual cycles)"),
    ("electricity", "W"): ([52], "electricity consumption of individual clients", "same week last year"),
    ("solar", "10T"): ([144], "photovoltaic plant output", "same time yesterday (diurnal cycle; no weekly human cycle)"),
    ("solar", "H"): ([24], "photovoltaic plant output", "same hour yesterday (diurnal cycle)"),
    ("solar", "D"): ([], "photovoltaic plant output", "no weekly cycle; one year of history only, so recent days"),
    ("solar", "W"): ([], "photovoltaic plant output", "one year of history only, so recent weeks"),
    ("ett1", "15T"): ([96, 672], "transformer oil temperature (follows load and ambient temperature)",
                      "same time yesterday and last week"),
    ("ett1", "H"): ([24, 168], "transformer oil temperature", "same hour yesterday and last week"),
    ("ett1", "D"): ([7], "transformer oil temperature", "same weekday last week"),
    ("ett1", "W"): ([52], "transformer oil temperature", "same week last year (if history allows)"),
    # --- Econ/Fin (M4: micro, macro, industry, finance, demographic, other) -----------------
    ("m4_yearly", "A"): ([], "M4 yearly business/economic indicators", "no seasonality; recent years"),
    ("m4_quarterly", "Q"): ([4], "M4 quarterly indicators", "same quarter last year"),
    ("m4_monthly", "M"): ([12], "M4 monthly indicators", "same month last year"),
    ("m4_weekly", "W"): ([52], "M4 weekly indicators", "same week last year (if history allows)"),
    ("m4_daily", "D"): ([7], "M4 daily indicators", "same weekday last week"),
    ("m4_hourly", "H"): ([24, 168], "M4 hourly indicators", "same hour yesterday and last week"),
    # --- Healthcare ----------------------------------------------------------------------------
    ("hospital", "M"): ([12], "monthly patient counts for medical products", "same month last year"),
    ("covid_deaths", "D"): ([7], "daily (cumulative) COVID-19 deaths per region", "weekly reporting cycle"),
    ("us_births", "D"): ([7, 364], "daily US births", "weekday effect (scheduled deliveries) and annual cycle"),
    ("us_births", "W"): ([52], "weekly US births", "same week last year"),
    ("us_births", "M"): ([12], "monthly US births", "same month last year"),
    # --- Nature --------------------------------------------------------------------------------
    ("jena_weather", "10T"): ([144], "meteorological measurements", "same time yesterday (diurnal cycle)"),
    ("jena_weather", "H"): ([24], "meteorological measurements", "same hour yesterday (diurnal cycle)"),
    ("jena_weather", "D"): ([], "meteorological measurements", "one year of history only, so recent days"),
    ("saugeen", "D"): ([365], "daily river flow", "same day last year (annual hydrological cycle); no weekday effect"),
    ("saugeen", "W"): ([52], "weekly river flow", "same week last year"),
    ("saugeen", "M"): ([12], "monthly river flow", "same month last year"),
    ("temperature_rain", "D"): ([], "daily temperature and rainfall observations",
                                "no weekly cycle; under three years of history, so recent days"),
    ("kdd_cup_2018", "H"): ([24, 168], "hourly air-quality (pollutant) concentrations",
                            "same hour yesterday and last week (diurnal and traffic-driven weekly cycles)"),
    ("kdd_cup_2018", "D"): ([7], "daily air-quality concentrations", "same weekday last week"),
    # --- Sales ---------------------------------------------------------------------------------
    ("restaurant", "D"): ([7, 14], "daily restaurant visitors", "same weekday one and two weeks ago"),
    ("hierarchical_sales", "D"): ([7, 364], "daily product sales", "same weekday last week and last year"),
    ("hierarchical_sales", "W"): ([52], "weekly product sales", "same week last year"),
    ("car_parts", "M"): ([12], "monthly car-part demand (intermittent)", "same month last year"),
    # --- Transport -----------------------------------------------------------------------------
    ("loop_seattle", "5T"): ([288, 2016], "freeway loop-detector speeds", "same time yesterday and last week"),
    ("loop_seattle", "H"): ([24, 168], "freeway loop-detector speeds", "same hour yesterday and last week"),
    ("loop_seattle", "D"): ([7], "freeway loop-detector speeds", "same weekday last week"),
    ("sz_taxi", "15T"): ([96, 672], "taxi speeds on urban roads", "same time yesterday and last week"),
    ("sz_taxi", "H"): ([24, 168], "taxi speeds on urban roads", "same hour yesterday and last week"),
    ("m_dense", "H"): ([24, 168], "urban traffic density", "same hour yesterday and last week"),
    ("m_dense", "D"): ([7], "urban traffic density", "same weekday last week"),
    # --- Web/CloudOps --------------------------------------------------------------------------
    ("bitbrains_fast_storage", "5T"): ([288, 2016], "VM resource utilisation", "same time yesterday and last week"),
    ("bitbrains_fast_storage", "H"): ([24, 168], "VM resource utilisation", "same hour yesterday and last week"),
    ("bitbrains_rnd", "5T"): ([288, 2016], "VM resource utilisation", "same time yesterday and last week"),
    ("bitbrains_rnd", "H"): ([24, 168], "VM resource utilisation", "same hour yesterday and last week"),
    ("bizitobs_application", "10S"): ([6, 360], "application KPIs and IT metrics (about one day of data)",
                                      "one minute and one hour ago (no full day of history)"),
    ("bizitobs_service", "10S"): ([6, 360], "service KPIs and IT metrics (about one day of data)",
                                  "one minute and one hour ago (no full day of history)"),
    ("bizitobs_l2c", "5T"): ([288, 2016], "lead-to-cash process KPIs and IT metrics", "same time yesterday and last week"),
    ("bizitobs_l2c", "H"): ([24, 168], "lead-to-cash process KPIs and IT metrics", "same hour yesterday and last week"),
}

DYSTS_SEASONAL = ([15], "chaotic dynamical system (15 points per dominant period)", "one dominant period")
SYNTH_SEASONAL = ([24], "synthetic process (nominal hourly)", "nominal daily period")


def _freq_key(freq: str) -> str:
    f = freq.split("-")[0]
    return {"A": "A", "Y": "A", "Q": "Q", "M": "M", "W": "W", "D": "D", "H": "H", "h": "H"}.get(f, f)


def seasonal_spec(family: str, config: str):
    if family == "dysts":
        return DYSTS_SEASONAL
    if family == "synthetic":
        return SYNTH_SEASONAL
    key, freq = config.split("/")[0], _freq_key(config.split("/")[1])
    key = {"ett2": "ett1"}.get(key, key)  # same use case and lag structure
    return SEASONAL_LAGS[(key, freq)]


def choose_lags(seasonal: list[int], min_fit_len: int, d_in: int = D_IN) -> tuple[list[int], list[int]]:
    """Return (lags, dropped seasonal lags)."""
    kept = [s for s in seasonal if MIN_HISTORY_FACTOR * s <= min_fit_len][: d_in - 1]
    dropped = [s for s in seasonal if s not in kept]
    recent, k = [], 1
    while len(recent) + len(kept) < d_in:
        if k not in kept:
            recent.append(k)
        k += 1
    return sorted(recent + kept), dropped


def build_table() -> pd.DataFrame:
    pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv")
    pool = pool[pool["in_primary_pool"]].copy()
    rows = []
    for _, r in pool.iterrows():
        seasonal, use_case, why = seasonal_spec(r["family"], r["config"])
        if r["family"] == "dysts":
            min_fit = 150
        else:
            # median history before the first test window, minus the validation window
            min_fit = int(r["len_median"] - r["prediction_length"] * (r["test_windows"] + 1))
        lags, dropped = choose_lags(seasonal, min_fit)
        key = r["config"].split("/")[0]
        rows.append({"family": r["family"], "config": r["config"], "use_case": use_case,
                     "seasonal_lags": seasonal, "rationale": why, "median_fit_len": min_fit,
                     "dropped_seasonal": dropped, "lags": lags,
                     "log1p": r["family"] == "gift_eval" and key in LOG1P_DATASETS})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "manifest" / "input_pipeline.csv", index=False)
    return out


if __name__ == "__main__":
    t = build_table()
    print(t[t.family == "gift_eval"][["config", "median_fit_len", "lags", "dropped_seasonal", "log1p"]].to_string())
