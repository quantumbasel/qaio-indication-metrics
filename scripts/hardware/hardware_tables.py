"""Hardware arm tables (secondary, descriptive): QPU vs exact and noisy simulation on the same windows.

Input: the hardware.csv written by `python -m qaio.analysis --hardware-runs runs/study<s>_qpu runs/study<s>_sim_noisy ...`
(one row per run, configuration and model; Delta_run = log(MASE_run / MASE_C), Delta_sim from the exact simulation).
Output (next to hardware.csv):
  hardware_table.csv  per stage, configuration and model: MASE_C, MASE exact / noisy sim / QPU and the three Deltas
  hardware_combined.csv  per configuration and model, stages combined (stages 1-2 are disjoint windows of the same
                         real-world configurations, 10 + 20 = 30; stage 3 is synthetic), MASEs weighted by windows
  hardware_agreement.csv  per stage, per family (stages combined) and over all configurations: Spearman of Delta_QPU vs Delta_exact and vs Delta_noisy,
                          Spearman of Delta_noisy vs Delta_exact, median |Delta_QPU - Delta_noisy|
With --stand-in, the noisy-simulation runs are also used in place of the QPU runs (dry run of the code path).
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


def build(hw: pd.DataFrame, stand_in: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    hw = hw.copy()
    hw["stage"] = hw["run"].str.extract(r"^(study\d)")[0]
    hw["kind"] = hw["run"].str.replace(r"^study\d_", "", regex=True)   # qpu | sim_noisy
    if stand_in:
        hw = pd.concat([hw, hw[hw["kind"] == "sim_noisy"].assign(kind="qpu")])
    key = ["stage", "config", "model"]
    base = hw.drop_duplicates(key)[key + ["n_windows", "MASE_C", "MASE_exact", "Delta_sim"]].rename(
        columns={"Delta_sim": "Delta_exact"})
    wide = hw.pivot_table(index=key, columns="kind", values=["MASE_run", "Delta_run"]).reset_index()
    wide.columns = ["_".join(c).strip("_") for c in wide.columns]
    t = base.merge(wide, on=key).rename(columns={"MASE_run_qpu": "MASE_qpu", "MASE_run_sim_noisy": "MASE_noisy",
                                                  "Delta_run_qpu": "Delta_qpu", "Delta_run_sim_noisy": "Delta_noisy"})
    # combine stages per configuration and model (disjoint windows): window-weighted MASEs, Deltas recomputed
    import numpy as np
    t["family"] = np.where(t["stage"] == "study3", "synthetic", "real_world")
    mcols = [c for c in ("MASE_C", "MASE_exact", "MASE_qpu", "MASE_noisy") if c in t]
    # with real QPU data, combine only the stages that ran on the QPU (a stage without QPU data would mix windows)
    tq = t[t["MASE_qpu"].notna()] if ("MASE_qpu" in t and not stand_in) else t
    c = tq.groupby(["family", "config", "model"]).apply(
        lambda g: pd.Series({"n_windows": g.n_windows.sum(),
                             **{m: np.average(g[m], weights=g.n_windows) for m in mcols}})).reset_index()
    for src, d in (("MASE_exact", "Delta_exact"), ("MASE_qpu", "Delta_qpu"), ("MASE_noisy", "Delta_noisy")):
        if src in c:
            c[d] = np.log(c[src] / c["MASE_C"])
    t.attrs["combined"] = c
    rows = []
    for stage, g in list(t.groupby("stage")) + [(f, g) for f, g in c.groupby("family")] + [("all (combined)", c)]:
        r = {"stage": stage, "n_pairs": len(g)}
        if {"Delta_qpu", "Delta_noisy"} <= set(g):
            r |= {"rho_qpu_vs_exact": spearmanr(g.Delta_qpu, g.Delta_exact)[0],
                  "rho_qpu_vs_noisy": spearmanr(g.Delta_qpu, g.Delta_noisy)[0],
                  "median_abs_qpu_minus_noisy": (g.Delta_qpu - g.Delta_noisy).abs().median()}
        if "Delta_noisy" in g:
            r["rho_noisy_vs_exact"] = spearmanr(g.Delta_noisy, g.Delta_exact)[0]
        rows.append(r)
    return t, pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("hardware_csv")
    ap.add_argument("--stand-in", action="store_true")
    a = ap.parse_args()
    t, agr = build(pd.read_csv(a.hardware_csv), a.stand_in)
    out = Path(a.hardware_csv).parent
    t.to_csv(out / "hardware_table.csv", index=False)
    t.attrs["combined"].to_csv(out / "hardware_combined.csv", index=False)
    agr.to_csv(out / "hardware_agreement.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(t.attrs["combined"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(agr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
