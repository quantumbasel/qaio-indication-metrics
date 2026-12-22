"""Status figures (training data and Step-1/2 outputs only; nothing from Step 3).

Run from src/:  python -m qaio.status_figures   -> docs/figures/*.png
"""
from __future__ import annotations

import ast
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qaio.windows import ROOT, load, source_gift  # noqa: E402

OUT = ROOT / "docs" / "figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
FAM = {"gift_eval": ("GIFT-Eval", "#2a78d6", "o"), "dysts": ("dysts", "#eb6834", "s"),
       "synthetic": ("synthetic", "#1baf7a", "^")}

plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False})


def family_of(cfg: str) -> str:
    return "dysts" if "/ppp15/" in cfg else ("gift_eval" if cfg.endswith("/short") else "synthetic")


def fig_pool():
    pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv")
    pool = pool[pool.in_primary_pool]
    rows = [{"config": c, "family": f, "N": len(np.load(ROOT / "data" / "processed" / "windows" /
                                                      (c.replace('/', '__') + ".npz"))["series"]),
             "H": int(h)} for c, f, h in zip(pool.config, pool.family, pool.prediction_length)]
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    rng = np.random.default_rng(0)
    for fam, (lab, col, mk) in FAM.items():
        s = d[d.family == fam]
        ax.scatter(s.N * np.exp(rng.normal(0, 0.04, len(s))), s.H, s=28, c=col, alpha=0.85,
                   marker=mk, edgecolors=SURFACE, linewidths=1.0, label=f"{lab} ({len(s)} configurations)", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("training windows per configuration (log scale)")
    ax.set_ylabel("forecast horizon H (steps)")
    ax.set_title("The benchmark pool: 337 configurations")
    ax.annotate("dysts: one 150-point\nfitting window each", (106, 30), (160, 40), color=INK2, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("capped at 5,000", (5000, 48), (1800, 56), color=INK2, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "1_pool.png", dpi=160)


def fig_pipeline():
    pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv").set_index("config")
    pipe = pd.read_csv(ROOT / "data" / "manifest" / "input_pipeline.csv").set_index("config")
    sel = json.load(open(ROOT / "data" / "manifest" / "series_selection.json"))
    cfg = "ett1/H/short"
    r = pool.loc[cfg].copy(); r["config"] = cfg
    lags = ast.literal_eval(pipe.loc[cfg, "lags"])
    src, H = source_gift(r, sel)
    sid, x, fit_len, _ = next(iter(src()))
    t = fit_len - 10 * 24          # an origin inside the training part
    S = max(max(lags), 2 * H)
    span = x[t - S:t]
    mu, sd = span.mean(), max(span.std(), 0.3 * np.std(x[:fit_len]))
    z = np.array([(x[t - l] - mu) / sd for l in lags])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.6), gridspec_kw={"height_ratios": [2.2, 1]})
    lo = t - 200
    tt = np.arange(lo, t + H)
    a1.plot(tt - t, x[lo:t + H], color=INK2, lw=1.2, zorder=2)
    a1.axvspan(-S, 0, color="#cde2fb", alpha=0.6, lw=0, zorder=1)
    a1.text(-S + 3, a1.get_ylim()[1], f"span for mean/std: last {S} points", va="top", color=INK2, fontsize=9)
    a1.axvspan(0, H, color="#fbd9c9", alpha=0.7, lw=0, zorder=1)
    a1.text(2, a1.get_ylim()[1], f"target: next {H} steps", va="top", color=INK2, fontsize=9)
    a1.scatter([-l for l in lags], [x[t - l] for l in lags], s=46, c="#2a78d6", edgecolors=SURFACE, lw=1.2,
               zorder=4, label="lag inputs")
    recent = [l for l in lags if l < 10]
    for l in [l for l in lags if l >= 10]:
        a1.annotate(f"lag {l}", (-l, x[t - l]), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color=INK)
    a1.annotate(f"lags {recent[0]}–{recent[-1]}", (-recent[-1], x[t - recent[-1]]), textcoords="offset points",
                xytext=(-28, -22), ha="center", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    a1.set_xlabel("hours relative to the forecast origin")
    a1.set_ylabel("value (ETT1, variable 1 of series 1)")
    a1.set_title("One training window (ETT1 hourly, electricity transformer): what a model sees")
    a1.legend(loc="lower left", fontsize=9)
    X = 2 * np.arctan(z)
    a2.bar(range(len(lags)), X, color="#2a78d6", width=0.55, zorder=3)
    a2.axhline(0, color=INK2, lw=0.8)
    a2.set_xticks(range(len(lags)), [f"qubit {j}\nlag {l}" for j, l in enumerate(lags)], fontsize=8)
    a2.set_ylim(-np.pi, np.pi)
    a2.set_yticks([-np.pi, 0, np.pi], ["-π", "0", "π"])
    a2.set_ylabel("encoded angle")
    a2.set_title("…standardised and squashed: X = 2·arctan(z), one angle per qubit", fontweight="normal")
    fig.tight_layout()
    fig.savefig(OUT / "2_pipeline.png", dpi=160)


def fig_normalisation():
    t = pd.read_csv(ROOT / "data" / "manifest" / "normalisation_rule.csv")
    t["family"] = t.config.map(family_of)
    g = t[t.family == "gift_eval"].groupby(["dataset", "c"])[["n_extreme", "n"]].sum()
    g["pct"] = 100 * g.n_extreme / g.n
    w = g.pct.unstack()
    w = w[w.max(1) > 0.3].sort_values(0.1)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(w) + 1.6))
    y = np.arange(len(w))
    for c, col, mk, lab in ((0.1, "#86b6ef", "o", "floor c = 0.1"), (0.3, "#1c5cab", "D", "floor c = 0.3 (chosen)")):
        ax.scatter(w[c], y, c=col, marker=mk, s=40, zorder=3, edgecolors=SURFACE, lw=1, label=lab)
    for yi, (a, b) in enumerate(zip(w[0.1], w[0.3])):
        ax.plot([a, b], [yi, yi], color=GRID, lw=2, zorder=2)
    ax.axvline(1, color=INK2, lw=0.8, ls="--")
    ax.text(1.05, len(w) - 0.6, "1% rule", color=INK2, fontsize=9)
    ax.set_yticks(y, w.index, fontsize=9)
    ax.set_xlabel("% of training windows with an extreme standardised target (|z| > 10)")
    ax.set_title("Normalisation floor: extreme windows per GIFT-Eval dataset")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "3_normalisation.png", dpi=160)


def fig_controls():
    # P5 (input dependence) panel removed 2026-11-18 with the indicator; controls only.
    d = pd.read_csv(ROOT / "data" / "indicators" / "controls.csv")
    feats = [k for k in d.columns if k in ("trend", "seasonal_strength", "entropy", "hurst", "lumpiness",
                                           "stability") or k.startswith("c22_")]
    F = d[feats].astype(float)
    F = (F - F.mean()) / F.std().replace(0, 1)
    F = F.fillna(0.0).values
    U, s, Vt = np.linalg.svd(F - F.mean(0), full_matrices=False)
    pc = U[:, :2] * s[:2]
    ev = s ** 2 / (s ** 2).sum()
    fig, a1 = plt.subplots(figsize=(6.2, 4.4))
    for fam, (lab, col, mk) in FAM.items():
        m = d.family == fam
        a1.scatter(pc[m, 0], pc[m, 1], s=24, c=col, marker=mk, edgecolors=SURFACE, lw=0.8, label=lab, zorder=3)
    a1.set_xlabel(f"control PC1 ({100 * ev[0]:.0f}% of variance)")
    a1.set_ylabel(f"control PC2 ({100 * ev[1]:.0f}%)")
    a1.set_title("Forecastability controls (GIFT-Eval features + catch22)")
    a1.legend(fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "4_controls.png", dpi=160)


def fig_power_curves():
    from qaio.kernels import Spectrum, classical_kernels, quantum_kernels
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (cfg, title) in zip(axes, (("sines_K3_snr10.0", "Three sines (predictable)"),
                                      ("white_noise", "White noise (unpredictable)"))):
        d = load(cfg)
        X, Y = d["X"][:500].astype(float), d["Y"][:500].astype(float)
        ks = {"linear kernel": classical_kernels(X)["linear"],
              "Gaussian kernel": classical_kernels(X)["gauss_2"],
              "projected quantum kernel (M2, provisional)": quantum_kernels(X, c_grid=(0.5,))["pq_c0.5_2"]}
        for (name, K), col, ls in zip(ks.items(), ("#2a78d6", "#eb6834", "#1baf7a"), ("-", "-", "-")):
            sp = Spectrum.of(K, Y)
            cum = np.cumsum(sp.R2) / sp.R2.sum()
            k = np.arange(1, len(cum) + 1)
            rank = int((sp.eta > 1e-9 * sp.eta[0]).sum())  # modes with zero eigenvalue cannot be learned at all
            ax.plot(k[:rank], cum[:rank], color=col, lw=2, ls=ls, label=name + (f" ({rank} modes)" if rank < 50 else ""))
            if rank < 50:
                ax.scatter([rank], [cum[rank - 1]], s=30, c=col, zorder=4, edgecolors=SURFACE)
        k = np.arange(1, len(Y) + 1)
        ax.plot(k, k / len(k), color=INK2, lw=1, ls="--", label="no alignment (flat)")
        ax.set_xscale("log")
        ax.set_xlabel("number of top kernel modes k (log scale)")
        ax.set_title(title)
    axes[0].set_ylabel("fraction of the target's power in the top k modes")
    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Task–kernel alignment on 500 training windows (steeper = easier to learn; quantum kernel at one untuned setting)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "5_power_curves.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_pool, fig_pipeline, fig_normalisation, fig_controls, fig_power_curves):
        f()
        print("done", f.__name__, flush=True)
