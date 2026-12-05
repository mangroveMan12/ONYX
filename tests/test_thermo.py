"""Stage 1 gate: match the e3final RPA run (IPA/LOX, O/F 1.9, Pc 2.0684 MPa, eps 6.4309) within 1%."""
import pytest

from ablasim.thermo import Engine

RPA_E3 = dict(Tc=3325.13, cstar=1725.45, p_t=1.1993e6, T_t=3171.30, p_e=0.0552e6,
              T_e=2351.52, isp_amb=247.04, isp_vac=302.47, gamma_c=1.1261, MW_c=23.1402)


@pytest.fixture(scope="module")
def e3():
    return Engine("IPA", "O2", 1.9, 2.0684e6, T_fuel=298.15, T_ox=90.17).performance(eps=6.4309)


@pytest.mark.parametrize("key", RPA_E3)
def test_matches_rpa_within_1pct(e3, key):
    assert getattr(e3, key) == pytest.approx(RPA_E3[key], rel=0.01)


def test_optimum_expansion_isp():
    e = Engine("IPA", "O2", 1.9, 2.0684e6, T_fuel=298.15, T_ox=90.17)
    assert e.performance(pe=0.0552e6, pa=0.0552e6).isp_amb == pytest.approx(272.30, rel=0.01)


def test_n2o_runs_and_is_cooler_than_lox():
    lox = Engine("IPA", "O2", 1.9, 2.413e6, T_ox=90.17)
    n2o = Engine("IPA", "N2O", 3.5, 2.413e6, T_ox=293.15)
    assert 2000 < n2o.Tc < lox.Tc
