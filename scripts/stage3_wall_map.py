"""Stage 3 color map: Onyx wall cross-section colored by temperature at several times.

    python scripts/stage3_wall_map.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablasim import flow  # noqa: E402
from ablasim.wall import build_grid, run_station  # noqa: E402

LAYERS = [
    {"name": "silica", "thickness": 0.0127,   "k": 0.55, "rho": 1700, "cp": 1100},
    {"name": "CF",     "thickness": 0.001143, "k": 0.60, "rho": 1550, "cp": 1000},
]
T_BURN, T_END, DT = 20.0, 120.0, 0.05
SNAPS = [1.0, 5.0, 20.0, 120.0]
N_STATIONS = 120

x, r = flow.load_contour("data/contour.csv")
prof = flow.flow_profile(x, r)
i_t = prof["i_t"]
Dt = 2.0 * r[i_t]
mu, cp, Pr = flow.transport(flow.T0, flow.MW, flow.GAMMA_THROAT, flow.R_GAS)
T_gas = flow.gas_recovery_temp(prof["T"], prof["M"], flow.GAMMA_THROAT, Pr)
grid = build_grid(LAYERS, n_per_layer=40)

idx = np.unique(np.append(np.linspace(0, len(x) - 1, N_STATIONS).astype(int), i_t))
T_map = {ts: np.zeros((len(idx), len(grid["y"]))) for ts in SNAPS}

for j, i in enumerate(idx):
    def h_func(Tw, i=i):
        return flow.bartz_h(Dt, flow.R_C_THROAT, flow.P0, flow.CSTAR * flow.ETA_CSTAR, flow.T0,
                            mu, cp, Pr, flow.GAMMA_THROAT, prof["eps"][i], prof["M"][i], Tw)
    res = run_station(grid, h_func, T_gas[i], T_BURN, T_END, DT, snap_times=SNAPS)
    for ts in SNAPS:
        T_map[ts][j] = res["snaps"][ts]

# physical coordinates: axial position X, radius R = inner radius + depth into the wall
xs = x[idx] * 1e3
X = np.repeat(xs[:, None], len(grid["y"]), axis=1)
R = r[idx][:, None] * 1e3 + grid["y"][None, :] * 1e3
r_bond = r[idx] * 1e3 + grid["y"][grid["i_bond"]] * 1e3
r_out = r[idx] * 1e3 + grid["y"][-1] * 1e3

fig, axes = plt.subplots(len(SNAPS), 1, figsize=(9, 2.6 * len(SNAPS)), sharex=True)
for ax, ts in zip(axes, SNAPS):
    pc = ax.pcolormesh(X, R, T_map[ts], cmap="inferno", vmin=300, vmax=2900, shading="gouraud")
    ax.plot(xs, r[idx] * 1e3, color="#2a78d6", lw=1)            # hot gas surface
    ax.plot(xs, r_bond, color="white", lw=0.6, ls="--")         # bondline
    ax.plot(xs, r_out, color="#888780", lw=0.8)                 # outer CF surface
    label = f"t = {ts:g} s (burn)" if ts <= T_BURN else f"t = {ts:g} s ({ts - T_BURN:g} s after shutdown)"
    ax.set_title(label, loc="left", fontsize=10)
    ax.set_aspect("equal")
    ax.set_ylim(0, r_out.max() + 5)
    ax.set_ylabel("radius (mm)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[-1].set_xlabel("x from injector face (mm)")
cb = fig.colorbar(pc, ax=axes, shrink=0.6, pad=0.02)
cb.set_label("wall temperature (K)")
fig.suptitle("Onyx wall temperature: silica liner + CF overwrap (no ablation yet)\n"
             "blue = gas side, white dashed = bondline, gray = outer CF",
             x=0.02, ha="left", fontsize=10)
Path("results").mkdir(exist_ok=True)
fig.savefig("results/stage3_wall_map.png", dpi=160, facecolor="white", bbox_inches="tight")
print("saved results/stage3_wall_map.png")

# second figure: the wall "unrolled", depth on the vertical axis so the thin hot layer is visible
fig2, axes2 = plt.subplots(len(SNAPS), 1, figsize=(9, 2.3 * len(SNAPS)), sharex=True)
Y = np.repeat(grid["y"][None, :] * 1e3, len(idx), axis=0)
for ax, ts in zip(axes2, SNAPS):
    pc2 = ax.pcolormesh(X, Y, T_map[ts], cmap="inferno", vmin=300, vmax=2900, shading="gouraud")
    ax.axhline(grid["y"][grid["i_bond"]] * 1e3, color="white", lw=0.6, ls="--")
    ax.axvline(x[i_t] * 1e3, color="#2a78d6", lw=0.8, ls=":")
    ax.invert_yaxis()
    label = f"t = {ts:g} s (burn)" if ts <= T_BURN else f"t = {ts:g} s ({ts - T_BURN:g} s after shutdown)"
    ax.set_title(label, loc="left", fontsize=10)
    ax.set_ylabel("depth (mm)")
axes2[0].text(x[i_t] * 1e3 + 3, 3, "throat", color="white", fontsize=9)
axes2[0].text(3, grid["y"][grid["i_bond"]] * 1e3 - 0.4, "bondline", color="white", fontsize=9)
axes2[-1].set_xlabel("x from injector face (mm)")
cb2 = fig2.colorbar(pc2, ax=axes2, shrink=0.6, pad=0.02)
cb2.set_label("wall temperature (K)")
fig2.suptitle("Onyx wall unrolled: depth 0 = hot gas surface, 12.7 mm = bondline, 13.8 mm = outer CF",
              x=0.02, ha="left", fontsize=10)
fig2.savefig("results/stage3_wall_depth_map.png", dpi=160, facecolor="white", bbox_inches="tight")
print("saved results/stage3_wall_depth_map.png")
