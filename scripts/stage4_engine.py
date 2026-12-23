"""Stage 4: liner recession and peak bondline temperature along the whole Onyx engine.

    python scripts/stage4_engine.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find ablasim/

import matplotlib.pyplot as plt
from ablasim import flow, wall

x, r = flow.load_contour("data/contour.csv")
layers = [{"name": "silica", "thickness": 0.0127,   "k": 0.55, "rho": 1700, "cp": 1100},
          {"name": "CF",     "thickness": 0.001143, "k": 0.60, "rho": 1550, "cp": 1000}]

out = wall.run_engine_ablate(x, r, layers, t_burn=20.0, t_end=30.0, H_abl=5.0e6)

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(8, 9))

# engine shape, for reference
ax1.plot(x * 1e3, r * 1e3, "k")
ax1.plot(x * 1e3, -r * 1e3, "k")
ax1.set_ylabel("radius [mm]")
ax1.set_title("Onyx: 20 s burn, H_abl = 5 MJ/kg, with blowing")

# how much liner is lost
ax2.plot(out["x"] * 1e3, out["recession"] * 1e3, "o-")
ax2.axhline(12.7, ls="--", color="r", label="liner thickness (12.7 mm)")
ax2.set_ylabel("recession [mm]")
ax2.legend()

# hottest the bondline gets (including after shutdown)
ax3.plot(out["x"] * 1e3, out["T_bond_max"], "o-", color="tab:orange")
ax3.axhline(453.15, ls="--", color="r", label="epoxy limit (180 °C)")
ax3.set_ylabel("peak bondline T [K]")
ax3.set_xlabel("x [mm]")
ax3.legend()

plt.tight_layout()
plt.show()