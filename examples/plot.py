"""Rebuild the performance figure from raw CSV. Optional matplotlib only."""

from pathlib import Path
from statistics import median
import csv
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1]
colors = ["#183856", "#cd6139", "#008075", "#8970ac"]
methods = [0, 16, 64, 256]
names = ["Full episode", "Every 16", "Every 64", "Every 256"]
lengths = [8, 63, 255, 1023, 4095]
fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), dpi=155)
fig.subplots_adjust(
    left=0.082, right=0.967, bottom=0.14, top=0.78, wspace=0.22, hspace=0.46
)
fig.patch.set_facecolor("#f7f9f8")
fig.text(
    0.044,
    0.932,
    "ReplayCheck 4   /   Restart cost",
    fontsize=23,
    weight="bold",
    color=colors[0],
)
fig.text(
    0.045,
    0.881,
    "Swimmer-v5    •    one native SyncVectorEnv lane    •    9 measured trials per point    •    CPU",
    fontsize=11,
    color="#435968",
)
fig.legend(
    [Line2D([0], [0], color=c, lw=3) for c in colors],
    names,
    ncol=4,
    loc="upper right",
    bbox_to_anchor=(0.97, 0.87),
    frameon=False,
)
for row, stack in enumerate("AB"):
    with (root / "evidence" / stack / "timing.csv").open() as fp:
        raw = list(csv.DictReader(fp))
    for col, (metric, label) in enumerate(
        [("restore_us", "Median restart (ms)"), ("bytes", "Checkpoint size (kB)")]
    ):
        ax = axes[row, col]
        ax.set_title(
            stack + "   /   " + label,
            loc="left",
            pad=9,
            fontsize=12,
            color=colors[0],
            weight="bold",
        )
        ax.set_yscale("log")
        ax.set_yticks(
            [3, 10, 30, 100, 300] if col == 0 else [6, 10, 30, 100, 300, 1000, 2000]
        )
        ax.set_ylim((2.4, 430) if col == 0 else (5, 2500))
        ax.yaxis.set_major_formatter("{x:g}")
        ax.minorticks_off()
        ax.grid(axis="y", color="#d9e3e5", lw=0.7)
        ax.set_xticks(range(5), ["8", "63", "255", "1,023", "4,095"])
        ax.tick_params(length=0, pad=6, colors="#425968")
        for spine in ax.spines.values():
            spine.set_visible(False)
        for period, color in zip(methods, colors):
            y = [
                median(
                    float(r[metric])
                    for r in raw
                    if int(r["length"]) == n and int(r["period"]) == period
                )
                / 1000
                for n in lengths
            ]
            ax.plot(range(5), y, color=color, lw=2.2, marker="o", ms=5)
        if row == 1:
            ax.set_xlabel("Steps since reset", labelpad=8, color=colors[0])
fig.text(
    0.045,
    0.035,
    "Logarithmic y-axes.  A: Gymnasium 1.2.2 / MuJoCo 3.3.7     B: Gymnasium 1.4.0 / MuJoCo 4.2.0.    Restart includes file read and vector creation.",
    fontsize=9,
    color="#435968",
)
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "ReplayCheck-v4-performance.png")
print(matplotlib.__version__)
