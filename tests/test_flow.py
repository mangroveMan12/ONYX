import pytest
from ablasim.flow import (mach_from_area, isentropic_state, transport, bartz_h,
                          load_contour, heat_flux_profile)


# root finder tests for mach_from_area
def test_subsonic_root():
    assert mach_from_area(2.0, 1.4, supersonic=False) == pytest.approx(0.306, abs=1e-3)


def test_supersonic_root():
    assert mach_from_area(2.0, 1.4, supersonic=True) == pytest.approx(2.197, abs=1e-3)


def test_throat():
    assert mach_from_area(1.0, 1.4, supersonic=True) == 1.0


# static properties for isentropic_state
def test_isentropic_M2():
    T, p, rho, a, u = isentropic_state(2.0, T0=1000.0, p0=1.0e6, rho0=1.0, gamma=1.4, R_gas=287.0)
    assert T   == pytest.approx(555.6,  rel=1e-3)   # T/T0     = 0.5556
    assert p   == pytest.approx(1.278e5, rel=1e-3)  # p/p0     = 0.1278
    assert rho == pytest.approx(0.2300, rel=1e-3)   # rho/rho0 = 0.2300
    assert a   == pytest.approx(472.5,  rel=1e-3)   # sqrt(1.4*287*555.6)
    assert u   == pytest.approx(945.0,  rel=1e-3)   # M * a = 2 * 472.5


# transport properties
def test_viscosity_e3final():
    # e3final chamber: MW 23.14, T 3325 K -> 7.39e-5 Pa·s (RPA prints 0.0001, rounded)
    mu, cp, Pr = transport(3325.0, 23.14, 1.2, 8314.46 / 23.14)
    assert mu == pytest.approx(7.39e-5, rel=1e-2)


def test_eucken_air():
    # gamma 1.4 -> Pr = 5.6/7.6 = 0.737 (real air is ~0.71)
    mu, cp, Pr = transport(300.0, 28.97, 1.4, 287.0)
    assert Pr == pytest.approx(0.737, rel=1e-3)
    assert cp == pytest.approx(1004.5, rel=1e-3)


# Bartz
def test_bartz_onyx_throat_hand_calc():
    mu, cp, Pr = transport(2900.0, 23.94, 1.217, 8314.46 / 23.94)
    h = bartz_h(Dt=0.0729, r_c=0.0343, p0=2.413e6, cstar=1466.0, T0=2900.0,
                mu=mu, cp=cp, Pr=Pr, gamma=1.217, eps=1.0, M=1.0, T_wall=300.0)
    assert h == pytest.approx(8430, rel=1e-2)


# full heat flux profile along Onyx
def test_heat_flux_peaks_at_throat():
    x, r = load_contour("data/contour.csv")
    p = heat_flux_profile(x, r, T_wall=300.0)
    i_t = p["i_t"]
    assert p["q"][i_t] == pytest.approx(21.75e6, rel=1e-2)   # hand calc
    assert abs(p["q"].argmax() - i_t) <= 3                   # peak at the throat
    assert p["q"][i_t] > 3 * p["q"][0]                       # throat >> chamber
