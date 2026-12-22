"""Step-3 sample (decided 2026-11-19): all eligible configurations, dysts filtered for learnable signal.

  * GIFT-Eval: configurations with >= 20 test windows (data/manifest/step3_eligibility.csv), 50 of 55.
  * synthetic: all 20 settings (unlearnable ones are deliberate negative controls).
  * dysts: a system enters in both variants if the best of the four indicator models (GAM, GA2M, tensor
    surrogate, LightGBM; cross-validated errors from qaio.indicators) improves on the window-mean forecast
    (zero in standardised units) by more than DYSTS_SIGNAL_MARGIN in blocked CV, in its clean AND its noisy
    configuration. Uses training windows only.

Run from src/ after qaio.indicators:  python -m qaio.step3_sample
-> data/indicators/cv_signal_check.csv (per configuration) and data/manifest/step3_sample.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qaio.design import DYSTS_SIGNAL_MARGIN, KERNEL_INDICATOR_WINDOWS
from qaio.windows import OUT as WINDOWS, ROOT

FITTED = ["mse_GAM", "mse_GA2M", "mse_tensor", "mse_LightGBM"]


def family(cfg: str) -> str:
    if "/ppp" in cfg:
        return "chaotic"
    return "real_world" if cfg.count("/") == 2 else "synthetic"


def signal_check() -> pd.DataFrame:
    from qaio.step3 import blocked_folds, masked_mse
    ind = pd.read_csv(ROOT / "data" / "indicators" / "indicators.csv").set_index("config")
    rows = []
    for cfg in ind.index:
        d = np.load(WINDOWS / (cfg.replace("/", "__") + ".npz"))
        M = min(len(d["X"]), KERNEL_INDICATOR_WINDOWS)
        Y = d["Y"][:M].astype(float)
        folds = blocked_folds(d["series"][:M], d["origin"][:M], Y.shape[1])
        base = float(np.mean([masked_mse(np.zeros_like(Y[te]), Y[te]) for _, te in folds]))
        rows.append({"config": cfg, "family": family(cfg), "cv_mse_window_mean": base})
    df = pd.DataFrame(rows).set_index("config").join(ind[FITTED])
    df["cv_mse_best_model"] = df[FITTED].min(axis=1)
    df["cv_gain"] = 1 - df["cv_mse_best_model"] / df["cv_mse_window_mean"]
    return df


def main() -> pd.DataFrame:
    df = signal_check()
    df.to_csv(ROOT / "data" / "indicators" / "cv_signal_check.csv")
    elig = pd.read_csv(ROOT / "data" / "manifest" / "step3_eligibility.csv").set_index("config")["eligible_step3"]
    df["eligible"] = elig.reindex(df.index).fillna(False).astype(bool)
    ch = df[df.family == "chaotic"].copy()
    ch["system"] = ch.index.str.split("/").str[0]
    ok = ch.groupby("system")["cv_gain"].min() > DYSTS_SIGNAL_MARGIN       # both variants above the margin
    keep = (df.family != "chaotic") & df.eligible
    keep |= df.index.isin(ch.index[ch.system.map(ok)])
    out = df[keep].reset_index()[["config", "family", "cv_gain"]]
    out.to_csv(ROOT / "data" / "manifest" / "step3_sample.csv", index=False)
    print(out.groupby("family").size().to_string(), "\ntotal", len(out),
          f"\nchaotic systems: {int(ok.sum())} of {len(ok)} (margin {DYSTS_SIGNAL_MARGIN:.0%})")
    return out


if __name__ == "__main__":
    main()
