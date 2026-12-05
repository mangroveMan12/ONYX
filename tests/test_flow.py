import pytest
from ablasim.flow import mach_from_area, isentropic_state, bartz_h, transport, T0, P0, RHO0, R_GAS

# root finder tests for mach_from_area function
def test_subsonic_root():
    assert mach_from_area(2.0, 1.4, supersonic=False) == pytest.approx(0.306, abs=1e-3)

def test_supersonic_root():
    assert mach_from_area(2.0, 1.4, supersonic=True) == pytest.approx(2.197, abs=1e-3)

def test_throat():
    assert mach_from_area(1.0, 1.4, supersonic=True) == 1.0

# Static properties tests for isentropic_state function

def test_isentropic_M2():
    T, p, rho, a, u = isentropic_state(2.0, T0=1000.0, p0=1.0e6, rho0=1.0, gamma=1.4, R_gas=287.0)
    assert T   == pytest.approx(555.6,  rel=1e-3)   # T/T0   = 0.5556
    assert p   == pytest.approx(1.278e5, rel=1e-3)  # p/p0   = 0.1278
    assert rho == pytest.approx(0.2300, rel=1e-3)   # rho/rho0 = 0.2300
    assert a == pytest.approx(472.5, rel=1e-3)      # sqrt(1.4*287*555.6)
    assert u   == pytest.approx(945.0,  rel=1e-3)   # M * a = 2 * 472.5

def test_bartz_onyx_throat_hand_calc():
    mu, cp, Pr = transport(2900.0, 23.94, 1.217, 8314.46 / 23.94)
    h = bartz_h(Dt=0.0729, r_c=0.0343, p0=2.413e6, cstar=1466.0, T0=2900.0,
                mu=mu, cp=cp, Pr=Pr, gamma=1.217, eps=1.0, M=1.0, T_wall=300.0)
    print(f"\nmu = {mu:.3e} Pa·s, cp = {cp:.0f} J/kgK, Pr = {Pr:.3f}, h_g = {h:.0f} W/m²K")
    assert h == pytest.approx(8430, rel=1e-2)   