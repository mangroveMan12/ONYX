"""Stage 2 heat flux plot: Bartz h_g and q along the Onyx contour.

    python scripts/stage2_heat.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablasim.flow import load_contour, heat_flux_profile  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
CASES = [(300.0, "Cold wall 300 K (ignition)", "#2a78d6"),
         (1980.0, "Melting silica 1980 K", "#e0712d")]

x, r = load_contour("data/contour.csv")
xmm = x * 1e3

fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
for T_wall, label, color in CASES:
    p = heat_flux_profile(x, r, T_wall)
    i = p["i_t"]
    axes[0].plot(xmm, p["h_g"] / 1e3, color=color, lw=2, label=label)
    axes[1].plot(xmm, p["q"] / 1e6, color=color, lw=2, label=label)
    axes[0].annotate(f"{p['h_g'][i]/1e3:.1f}", (xmm[i], p["h_g"][i] / 1e3), xytext=(8, 0),
                     textcoords="offset points", va="center", fontsize=9, color=INK)
    axes[1].annotate(f"{p['q'][i]/1e6:.1f}", (xmm[i], p["q"][i] / 1e6), xytext=(8, 0),
                     textcoords="offset points", va="center", fontsize=9, color=INK)

for ax, title in zip(axes, ["Bartz h_g (kW/m²·K)", "Heat flux q (MW/m²)"]):
    ax.axvline(xmm[i], color=GRID, lw=1, ls="--")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
axes[1].set_xlabel("x from injector face (mm)", color=INK2)
fig.suptitle("Onyx hot-gas heating, Bartz with Eucken Pr, r_c = 34.3 mm, gamma = 1.217",
             x=0.06, ha="left", fontsize=10, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.97))
Path("results").mkdir(exist_ok=True)
fig.savefig("results/stage2_heat_flux.png", dpi=160, facecolor="white")
print("saved results/stage2_heat_flux.png")
