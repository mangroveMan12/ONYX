"""Animate the Onyx wall temperature over the burn and cooldown.

    python scripts/stage3_animate.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablasim import flow
from ablasim.wall import build_grid, run_station

LAYERS = [
    {"name": "silica", "thickness": 0.0127,   "k": 0.55, "rho": 1700, "cp": 1100},
    {"name": "CF",     "thickness": 0.001143, "k": 0.60, "rho": 1550, "cp": 1000},
]
T_BURN, T_END, DT = 20.0, 120.0, 0.05
N_STATIONS = 120

# frames of the animation, one for each snapshot time
SNAPS = np.arange(0.5, T_END + 0.5, 0.5)

x, r = flow.load_contour("data/contour.csv")
prof = flow.flow_profile(x, r)
i_t = prof["i_t"] # index of the throat location in the contour array
Dt = 2.0 * r[i_t] # throat diameter
mu, cp, Pr = flow.transport(flow.T0, flow.MW, flow.GAMMA_THROAT, flow.R_GAS)
T_gas = flow.gas_recovery_temp(prof["T"], prof["M"], flow.GAMMA_THROAT, Pr) # gas that interacts with the wall
grid = build_grid(LAYERS, n_per_layer=40)

idx = np.unique(np.append(np.linspace(0, len(x) - 1, N_STATIONS).astype(int), i_t))

T_all = np.zeros((len(SNAPS), len(idx), len(grid["y"])))

for j, i in enumerate(idx):
    def h_func(Tw, i=i):
        return flow.bartz_h(Dt, flow.R_C_THROAT, flow.P0, flow.CSTAR * flow.ETA_CSTAR, flow.T0,
                            mu, cp, Pr, flow.GAMMA_THROAT, prof["eps"][i], prof["M"][i], Tw)
    res = run_station(grid, h_func, T_gas[i], T_BURN, T_END, DT, snap_times=SNAPS)

    for f, t in enumerate(SNAPS): # record each snapshot into T_all
        T_all[f,j] = res["snaps"][t]

xs = x[idx] * 1e3                                          # station positions, mm
X = np.repeat(xs[:, None], len(grid["y"]), axis=1)         # x for every (station, depth) point
Y = np.repeat(grid["y"][None, :] * 1e3, len(idx), axis=0)  # depth for every point, mm

fig, ax = plt.subplots(figsize=(9, 3.6))

mesh = ax.pcolormesh(X, Y, T_all[0], cmap="inferno", vmin=300, vmax=2900, shading="gouraud")

ax.axhline(grid["y"][grid["i_bond"]] * 1e3, color="white", lw=0.6, ls="--")   # bondline
ax.axvline(x[i_t] * 1e3, color="#2a78d6", lw=0.8, ls=":")                     # throat
ax.invert_yaxis()                                         # depth 0 (hot surface) at the top
ax.set_xlabel("x from injector face (mm)")
ax.set_ylabel("depth into wall (mm)")
fig.colorbar(mesh, ax=ax, label="wall temperature (K)")
title = ax.set_title("Temperature of engine material during burn", loc="left")

def update(f):
    """Change the plot to show frame f."""
    
    mesh.set_array(T_all[f].ravel())

    t = SNAPS[f]
  
    if t <= T_BURN:
        title.set_text(f"t = {t:5.1f} s  (burning)")
    else:
        title.set_text(f"t = {t:5.1f} s  (engine off)")

    return mesh, title


anim = FuncAnimation(fig, update, frames=len(SNAPS), interval=50)   # 50 ms per frame = 20 fps

Path("results").mkdir(exist_ok=True)
anim.save("results/stage3_wall_animation.gif", writer=PillowWriter(fps=20))
print("saved results/stage3_wall_animation.gif")