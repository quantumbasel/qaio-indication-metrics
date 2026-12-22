"""Series selection within configurations and Step-3 eligibility (decided 2026-11-01).

Rules (paper Sec. "Benchmark Selection", paragraphs "Series selection" .. "Minimum evaluation size"):
  * eligible series: at most half of the values missing (qaio.pipeline.series_eligible);
  * S_c = min(N_c, max(SERIES_MIN, ceil(TARGET_TEST_WINDOWS / W_c))) series, seeded uniform sample,
    seed derived from the configuration name;
  * training windows per configuration capped at TRAIN_WINDOW_CAP (KERNEL_TRAIN_WINDOW_CAP for
    kernel methods), equal share per series (applied when windows are built, not here);
  * configurations with fewer than MIN_TEST_WINDOWS test windows in total are not eligible for the
    Step-3 selection (indicators are still computed for them).

Outputs (from repo root, run as `cd src && python -m qaio.selection`):
  data/manifest/series_selection.json   config -> list of selected series indices (univariate view)
  data/manifest/step3_eligibility.csv   one row per primary-pool configuration
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qaio.pipeline import series_eligible

ROOT = Path(__file__).resolve().parents[2]
TARGET_TEST_WINDOWS = 300
SERIES_MIN = 50
TRAIN_WINDOW_CAP = 5000
KERNEL_TRAIN_WINDOW_CAP = 2000
MIN_TEST_WINDOWS = 20


def config_seed(config: str) -> int:
    return int(hashlib.sha256(config.encode()).hexdigest()[:8], 16)


def n_select(n_eligible: int, windows_per_series: int) -> int:
    return int(min(n_eligible, max(SERIES_MIN, math.ceil(TARGET_TEST_WINDOWS / windows_per_series))))


def select(eligible_idx: list[int], windows_per_series: int, config: str) -> list[int]:
    s = n_select(len(eligible_idx), windows_per_series)
    if s >= len(eligible_idx):
        return sorted(eligible_idx)
    rng = np.random.default_rng(config_seed(config))
    return sorted(rng.choice(eligible_idx, size=s, replace=False).tolist())


def main(only: list[str] | None = None) -> None:
    os.environ.setdefault("GIFT_EVAL", str(ROOT / "data" / "raw" / "gift_eval"))
    from gift_eval.data import Dataset

    pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv")
    pool = pool[pool["in_primary_pool"]]
    sel_path = ROOT / "data" / "manifest" / "series_selection.json"
    selection = json.load(open(sel_path)) if sel_path.exists() else {}
    rows = []
    for _, r in pool.iterrows():
        cfg = r["config"]
        if r["family"] == "gift_eval":
            if only and cfg not in only and cfg not in selection:
                continue
            if cfg not in selection:
                probe = Dataset(name=r["source_name"], term=r["term"], to_univariate=False)
                ds = Dataset(name=r["source_name"], term=r["term"], to_univariate=probe.target_dim > 1)
                elig = [i for i, e in enumerate(ds.gluonts_dataset) if series_eligible(e["target"])]
                selection[cfg] = {"n_series": int(r["n_series_univariate"]), "n_eligible": len(elig),
                                  "windows_per_series": int(r["test_windows"]),
                                  "selected": select(elig, int(r["test_windows"]), cfg),
                                  "seed": config_seed(cfg)}
                print(f"{cfg:40s} eligible={len(elig):6d} selected={len(selection[cfg]['selected'])}", flush=True)
            s = selection[cfg]
            n_sel, w = len(s["selected"]), s["windows_per_series"]
        elif r["family"] == "dysts":
            n_sel, w = 1, 1
        else:  # synthetic: all realisations, 10 windows each
            n_sel, w = int(r["n_series_univariate"]), int(r["test_windows"])
        rows.append({"family": r["family"], "config": cfg, "n_selected_series": n_sel,
                     "test_windows_total": n_sel * w,
                     "eligible_step3": (r["family"] == "dysts") or n_sel * w >= MIN_TEST_WINDOWS})
    json.dump(selection, open(sel_path, "w"))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "manifest" / "step3_eligibility.csv", index=False)
    g = out[out.family == "gift_eval"]
    print(f"GIFT-Eval: {len(g)} configs, {int(g.n_selected_series.sum())} series, "
          f"{int(g.test_windows_total.sum())} test windows, not eligible: "
          f"{g.loc[~g.eligible_step3, 'config'].tolist()}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
