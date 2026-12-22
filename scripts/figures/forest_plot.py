"""Figure 2: forest plot of the confirmatory tests (Spearman rho of P1-P4 with Delta_c per family,
95% cluster-bootstrap intervals; 186 configurations, deviation D1), with the point estimates at the
normalisation floors c = 0.1 and 0.5 (registered robustness check). Shaded band: the pre-registered
null region |rho| < 0.3.

Run from the repo root:  python scripts/figures/forest_plot.py   -> paper/fig_forest.pdf"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data" / "results"
FAMILIES = [("synthetic", "Synthetic", 20), ("chaotic", "Chaotic", 59), ("real_world", "Real-world", 26)]
INDICATORS = ["P1", "P2", "P3", "P4"]
INK, MUTED, BAND = "#0b0b0b", "#52514e", "#e9e8e4"
C01, C05 = "#2a78d6", "#eb6834"   # reference palette, categorical slots 1-2

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0,
                     "pdf.fonttype": 42, "mathtext.fontset": "stix"})


def load(d):
    t = pd.read_csv(RES / d / "primary.csv")
    return t[t["indicator"].isin(INDICATORS)].set_index(["family", "indicator"])


prim, f01, f05 = load("analysis"), load("analysis_floor_c0.1"), load("analysis_floor_c0.5")

fig, ax = plt.subplots(figsize=(213.4 / 72, 3.15))
ax.axvspan(-0.3, 0.3, color=BAND, zorder=0, lw=0)
ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
y, yt, yl, heads = 0, [], [], []
for fam, name, ncl in FAMILIES:
    n = int(prim.loc[(fam, "P1"), "n"])
    heads.append((y, f"{name} ($n$={n}, {ncl} clusters)"))
    y -= 1
    for ind in INDICATORS:
        r = prim.loc[(fam, ind)]
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=INK, lw=1.1, solid_capstyle="round", zorder=3)
        ax.plot(r.rho, y, "o", ms=4.2, color=INK, mec="white", mew=0.6, zorder=4)
        ax.plot(f01.loc[(fam, ind), "rho"], y + 0.28, "v", ms=3.2, color=C01, mec="white", mew=0.4, zorder=5)
        ax.plot(f05.loc[(fam, ind), "rho"], y + 0.28, "D", ms=2.7, color=C05, mec="white", mew=0.4, zorder=5)
        yt.append(y); yl.append(ind)
        y -= 1
    y -= 0.4
for yy, txt in heads:
    ax.text(-0.86, yy, txt, va="center", ha="left", fontsize=7, fontweight="bold", color=INK)
ax.set_yticks(yt, yl)
ax.tick_params(axis="y", length=0, pad=2)
ax.set_xlim(-0.88, 0.88)
ax.set_ylim(y - 0.3, 0.7)
ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6])
ax.set_xlabel(r"Spearman $\rho$ (indicator, $\Delta_c$) with 95% CI", labelpad=2)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ya = y + 0.15
ax.annotate("", xy=(-0.62, ya), xytext=(-0.05, ya), arrowprops=dict(arrowstyle="->", lw=0.6, color=MUTED))
ax.text(-0.64, ya, "expected sign", ha="right", va="center", fontsize=6.3, color=MUTED)
h = [plt.Line2D([], [], color=INK, marker="o", lw=1.1, ms=4, label="primary ($c$=0.3)"),
     plt.Line2D([], [], color=C01, marker="v", lw=0, ms=3.5, label="$c$=0.1"),
     plt.Line2D([], [], color=C05, marker="D", lw=0, ms=3, label="$c$=0.5"),
     plt.Rectangle((0, 0), 1, 1, color=BAND, label=r"null region $|\rho|<0.3$")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.2, handlelength=1.3,
           columnspacing=0.8, handletextpad=0.4, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(left=0.08, right=0.99, top=0.99, bottom=0.17)
out = ROOT / "paper" / "fig_forest.pdf"
fig.savefig(out)
print("wrote", out)
