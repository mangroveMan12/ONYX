import numpy as np
import pytest
from ablasim.wall import semi_infinite_flux
from ablasim.wall import blowing_factor

# silica-phenolic (virgin) properties from engine.yaml
K, RHO, CP = 0.55, 1700.0, 1100.0


def test_surface_matches_closed_form():
    # at y = 0 the solution reduces to T_i + 2 q sqrt(t / (pi k rho cp))
    q, t = 1.0e6, 1.0
    expected = 300.0 + 2 * q * np.sqrt(t / (np.pi * K * RHO * CP))
    assert semi_infinite_flux(q, K, RHO, CP, t, 0.0) == pytest.approx(expected, rel=1e-9)
    assert expected == pytest.approx(1412.6, abs=0.5)


def test_heat_barely_reaches_2mm_in_1s():
    T = semi_infinite_flux(1.0e6, K, RHO, CP, 1.0, 0.002)
    assert 300.0 < T < 310.0


def test_temperature_falls_with_depth():
    y = np.linspace(0, 0.005, 20)
    T = semi_infinite_flux(1.0e6, K, RHO, CP, 1.0, y)
    assert np.all(np.diff(T) <= 0)


from ablasim.wall import build_grid

ONYX_LAYERS = [
    {"name": "silica", "thickness": 0.0127,   "k": 0.55, "rho": 1700, "cp": 1100},
    {"name": "CF",     "thickness": 0.001143, "k": 0.60, "rho": 1550, "cp": 1000},
]


def test_build_grid_onyx():
    g = build_grid(ONYX_LAYERS, n_per_layer=40)
    assert len(g["y"]) == 81                                   # 41 silica + 40 CF
    assert g["i_bond"] == 40
    assert g["y"][g["i_bond"]] == pytest.approx(0.0127)        # bondline depth
    assert g["y"][-1] == pytest.approx(0.0127 + 0.001143)      # outer surface
    assert np.all(np.diff(g["y"]) > 0)                         # no duplicate nodes
    assert g["k"][g["i_bond"] + 1] == 0.60                     # CF starts after bondline


# ---- step_implicit: the solver, checked against the analytic answer ----

from ablasim.wall import step_implicit


def test_step_implicit_matches_semi_infinite():
    # thick silica slab (30 mm) so heat never reaches the back in 1 s
    g = build_grid([{"thickness": 0.03, "k": K, "rho": RHO, "cp": CP}], n_per_layer=300)
    T = np.full(len(g["y"]), 300.0)
    for _ in range(100):                       # 100 steps of 0.01 s = 1 s
        T = step_implicit(T, 0.01, g, q_surface=1.0e6, k_of_T=None)   # constant k, like the textbook
    for depth in (0.0, 0.0005, 0.001):
        i = np.argmin(abs(g["y"] - depth))
        exact = semi_infinite_flux(1.0e6, K, RHO, CP, 1.0, g["y"][i])
        assert T[i] == pytest.approx(exact, rel=0.01)


def test_energy_conserved():
    # heat put in must equal heat stored (insulated back)
    g = build_grid(ONYX_LAYERS, n_per_layer=40)
    T = np.full(len(g["y"]), 300.0)
    for _ in range(200):
        T = step_implicit(T, 0.01, g, q_surface=1.0e5)
    rhocp, y = g["rho"] * g["cp"], g["y"]
    dy = np.diff(y)
    C = np.zeros_like(y)
    C[:-1] += rhocp[1:] * dy / 2
    C[1:] += rhocp[1:] * dy / 2
    stored = np.sum(C * (T - 300.0))
    assert stored == pytest.approx(1.0e5 * 2.0, rel=1e-6)   # q * time


# ---- run_station: one column through burn + cooldown ----

from ablasim.wall import run_station


def test_run_station_constant_h_heats_then_soaks():
    g = build_grid(ONYX_LAYERS, n_per_layer=40)
    res = run_station(g, h_func=lambda Tw: 5000.0, T_gas=2800.0,
                      t_burn=5.0, t_end=30.0, dt=0.01)
    i_end = np.argmin(abs(res["t"] - 5.0))
    assert res["T_surf"][i_end] > 2000.0                 # surface gets very hot during the burn
    assert res["T_surf"][-1] < res["T_surf"][i_end]      # cools after shutdown
    assert res["T_bond"][-1] > res["T_bond"][i_end]      # bondline keeps rising after shutdown


# ---- Stage 4: ablation ----

from ablasim.wall import run_station_ablate


def test_surface_never_above_melt_and_recession_grows():
    res = run_station_ablate(ONYX_LAYERS, h_func=lambda Tw: 6000.0, T_gas=2880.0,
                             t_burn=5.0, t_end=10.0, dt=0.05, H_abl=5.0e6)
    assert np.nanmax(res["T_surf"]) <= 1980.0 + 1e-6      # melt cap holds
    assert np.all(np.diff(res["recession"]) >= 0)          # liner only gets thinner
    assert res["recession"][-1] > 0                        # some silica melted


def test_burn_through_is_reported():
    res = run_station_ablate(ONYX_LAYERS, h_func=lambda Tw: 6000.0, T_gas=2880.0,
                             t_burn=20.0, t_end=20.0, dt=0.05, H_abl=0.5e6)
    assert res["t_burnthrough"] is not None

from ablasim.wall import k_silica


def test_k_silica_matches_paper_table():
    assert k_silica(300.0) == pytest.approx(0.39)
    assert k_silica(1070.0) == pytest.approx(1.14)
    assert k_silica(970.0) == pytest.approx((1.03 + 1.14) / 2)   # halfway between table points
    assert k_silica(3000.0) == pytest.approx(1.58)               # holds the last value

def test_blowing_factor():
    assert blowing_factor(0.0, 1950.0, 8000.0) == 1.0              # no gas, no change
    B = 0.1
    m = B * 8000.0 / 1950.0                                        # gas flow that gives B = 0.1
    assert blowing_factor(m, 1950.0, 8000.0) == pytest.approx(0.962, abs=0.001)
    assert blowing_factor(10 * m, 1950.0, 8000.0) < blowing_factor(m, 1950.0, 8000.0)   # more gas, more cut