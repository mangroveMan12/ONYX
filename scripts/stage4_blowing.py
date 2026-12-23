"""Stage 4: throat recession with and without blowing."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find ablasim/
import matplotlib.pyplot as plt
from ablasim import flow, wall

# 1. throat gas conditions (same as run_engine)
x, r = flow.load_contour("data/contour.csv")
prof = flow.flow_profile(x, r)
i = prof["i_t"]
Dt = 2.0 * r[i]
mu, cp, Pr = flow.transport(flow.T0, flow.MW, flow.GAMMA_THROAT, flow.R_GAS)
T_gas = flow.gas_recovery_temp(prof["T"], prof["M"], flow.GAMMA_THROAT, Pr)[i]

h_func = lambda Tw: flow.bartz_h(Dt, flow.R_C_THROAT, flow.P0, flow.CSTAR * flow.ETA_CSTAR,
                                 flow.T0, mu, cp, Pr, flow.GAMMA_THROAT,
                                 prof["eps"][i], prof["M"][i], Tw)
layers = [{"name": "silica", "thickness": 0.0127,   "k": 0.55, "rho": 1700, "cp": 1100},
          {"name": "CF",     "thickness": 0.001143, "k": 0.60, "rho": 1550, "cp": 1000}]

# 2. run twice
for blowing in (False, True):
    res = wall.run_station_ablate([d.copy() for d in layers], h_func=h_func, T_gas=T_gas,
                                  t_burn=20, t_end=30.0, dt=0.05, H_abl=5e6, blowing=blowing, cp_gas=cp)
    plt.plot(res["t"], res["recession"] * 1e3, label="blowing" if blowing else "no blowing")

plt.xlabel("time [s]"); plt.ylabel("recession [mm]"); plt.legend(); plt.show()