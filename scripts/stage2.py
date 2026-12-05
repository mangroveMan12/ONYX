"""Stage 2 plots: Mach and temperature along the Onyx contour.

    python scripts/stage2.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablasim.flow import load_contour, flow_profile  # noqa: E402

BLUE, INK, INK2, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e1"

x, r = load_contour("data/contour.csv")
prof = flow_profile(x, r)
xmm = x * 1e3
i_t = prof["i_t"]

fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
panels = [
    (r * 1e3, "Wall radius (mm)", "{:.1f} mm"),
    (prof["M"], "Mach number", "M = {:.2f}"),
    (prof["T"], "Static temperature (K)", "{:.0f} K"),
]
for ax, (y, title, fmt) in zip(axes, panels):
    ax.plot(xmm, y, color=BLUE, lw=2)
    ax.axvline(xmm[i_t], color=GRID, lw=1, ls="--")
    for i in (0, i_t, len(y) - 1):
        ax.plot(xmm[i], y[i], "o", ms=7, color=BLUE, mec="white", mew=1.5)
        off = (6, -16) if i == 0 else (8, -14) if i == i_t else (-6, 8)
        ax.annotate(fmt.format(y[i]), (xmm[i], y[i]), xytext=off,
                    ha="right" if i == len(y) - 1 else "left",
                    textcoords="offset points", fontsize=9, color=INK)
    ax.margins(y=0.15)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
axes[-1].set_xlabel("x from injector face (mm)", color=INK2)
axes[0].text(xmm[i_t] + 4, axes[0].get_ylim()[1] * 0.92, "throat", color=INK2, fontsize=9)
fig.suptitle("Onyx quasi-1D flow, constant gamma = 1.217", x=0.06, ha="left", fontsize=10, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.97))
Path("results").mkdir(exist_ok=True)
fig.savefig("results/stage2_flow.png", dpi=160, facecolor="white")
print("saved results/stage2_flow.png")
