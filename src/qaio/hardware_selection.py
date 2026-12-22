"""Hardware configurations (D1, decided 2026-11-19), computed from the Step-2 indicators only, before the
freeze, and frozen with the tag.

Within families. Real-world: configurations ranked by their mean rank over P1-P4 (rank 1 = lowest value
of an indicator; average ranks for ties; ties in the mean broken by configuration name); the two highest
and the two lowest are taken, at most one configuration per GIFT-Eval source dataset (going down the list,
a configuration whose dataset is already chosen is skipped). Synthetic: the highest and the lowest.
Chaotic: none (one test window per configuration).

Run from src/:  python -m qaio.hardware_selection   -> data/manifest/hardware_configs.csv
"""
from __future__ import annotations

import pandas as pd

from qaio.windows import ROOT

OUT = ROOT / "data" / "manifest" / "hardware_configs.csv"
N_PER_END = {"real_world": 2, "synthetic": 1}


def select(indicators: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    df = sample.merge(indicators[["config", "P1", "P2", "P3", "P4"]], on="config")
    rows = []
    for fam, k in N_PER_END.items():
        g = df[df["family"] == fam].copy()
        g["mean_rank"] = g[["P1", "P2", "P3", "P4"]].rank(method="average").mean(axis=1)
        g["dataset"] = g["config"] if fam == "synthetic" else g["config"].str.split("/").str[0]
        for end, asc in (("highest", False), ("lowest", True)):
            used = {r["dataset"] for r in rows}
            picked = 0
            for _, r in g.sort_values(["mean_rank", "config"], ascending=[asc, True]).iterrows():
                if r["dataset"] in used:
                    continue
                rows.append({"family": fam, "end": end, "config": r["config"], "dataset": r["dataset"],
                             "mean_rank": r["mean_rank"], "n_in_family": len(g),
                             **{p: r[p] for p in ("P1", "P2", "P3", "P4")}})
                used.add(r["dataset"])
                picked += 1
                if picked == k:
                    break
    return pd.DataFrame(rows)


def main() -> pd.DataFrame:
    ind = pd.read_csv(ROOT / "data" / "indicators" / "indicators.csv")
    sample = pd.read_csv(ROOT / "data" / "manifest" / "step3_sample.csv")
    out = select(ind, sample)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
