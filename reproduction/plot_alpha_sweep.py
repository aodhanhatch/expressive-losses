# Plot the CC-IBP alpha sweep in the style of the paper's Figure 1(a), plus the unstable-ReLU counts.
# CIFAR-10, eps = 2/255, first 1000 test images, one training run per alpha.
#
# Numbers come from reproduction/summarize_ver.py (accuracies) and reproduction/unstable_relus.py
# (unstable ReLUs per image). Run from the repo folder: python reproduction/plot_alpha_sweep.py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHAS = [3e-3, 1e-2, 1e-1]

ACCURACY = {  # series name: (values per alpha, colour)
    "Standard": ([82.30, 81.00, 75.90], "#257de0"),
    "Verified, BaB": ([60.30, 63.70, 64.40], "#f47230"),
    "Verified, CROWN/IBP": ([45.90, 53.50, 59.50], "#00b894"),
    "Verified, IBP": ([0.00, 0.00, 26.70], "#f2a600"),
}
UNSTABLE = {
    "IBP bounds": ([15182.7, 10295.1, 5680.6], "#6a4ce2"),
    "CROWN bounds": ([9954.1, 8136.0, 5376.6], "#ec4647"),
}

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def style(ax, title, ylabel):
    ax.set_xscale("log")
    ax.set_xticks(ALPHAS)
    ax.set_xticklabels(["3e-3", "1e-2", "1e-1"])
    ax.minorticks_off()
    ax.set_xlim(2e-3, 6e-1)   # room on the right for the line labels
    ax.set_xlabel("alpha (CC-IBP coefficient)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)


def draw(ax, series, fmt, nudge=None):
    nudge = nudge or {}
    for name, (values, colour) in series.items():
        ax.plot(ALPHAS, values, color=colour, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
        # name and last value at the end of each line, in text ink
        ax.annotate(f"{name}  {fmt(values[-1])}", (ALPHAS[-1], values[-1]),
                    xytext=(10, nudge.get(name, 0)), textcoords="offset points",
                    va="center", fontsize=9, color=INK)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="white")

style(ax1, "Accuracy against alpha", "accuracy on first 1000 test images (%)")
draw(ax1, ACCURACY, lambda v: f"{v:.1f}%", nudge={"Verified, BaB": 5, "Verified, CROWN/IBP": -5})
ax1.set_ylim(-2, 90)

style(ax2, "Unstable ReLUs against alpha", "unstable ReLUs per image (of 229,888)")
draw(ax2, UNSTABLE, lambda v: f"{v:,.0f}", nudge={"IBP bounds": 6, "CROWN bounds": -6})
ax2.set_ylim(0, 17000)
ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

fig.suptitle("CC-IBP alpha sweep, CIFAR-10, eps = 2/255 (one training run per alpha)",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=3)
fig.savefig("reproduction/alpha_sweep.png", dpi=160)
print("saved reproduction/alpha_sweep.png")
