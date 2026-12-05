"""Stage 1: chamber equilibrium and shifting-equilibrium nozzle expansion with Cantera.

Same physics as NASA CEA / RPA "shifting equilibrium" mode:
  1. Reactants (with liquid-phase enthalpies) -> adiabatic equilibrium at Pc  (HP problem)
  2. Isentropic expansion, re-equilibrating at every pressure                    (SP problem)
  3. Throat = maximum mass flux; exit from area ratio or from pe = pa

Product species: every neutral C/H/O/N gas species in Cantera's NASA database
(the same Glenn thermo data CEA and RPA use).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache

import cantera as ct
import numpy as np
from scipy.optimize import brentq, minimize_scalar

G0 = 9.80665
R_U = ct.gas_constant  # J/(kmol K)

# Liquid propellants: gas-phase NASA species + enthalpy correction to the liquid at
# injection temperature. h_liq(T) = h_gas(T) - dh_vap(T)   [J/kmol]
#   IPA:  dHf(gas,298) = -272.6, dHf(liq,298) = -318.0 kJ/mol  -> dh_vap ~ 45.4 kJ/mol
#   LOX:  CEA reference O2(L) at 90.17 K: h = -12.979 kJ/mol (absolute, used directly)
#   N2O:  saturated liquid; dh_vap from ESDU 91022 correlation (Tc = 309.57 K)
PROPELLANTS = {
    "IPA": dict(species="C3H8O,2propanol", phase="liquid", dh_vap=45.4e6),
    "C2H5OH": dict(species="C2H5OH", phase="liquid", dh_vap=42.3e6),
    "O2": dict(species="O2", phase="liquid", h_abs=-12.979e6, T_ref=90.17),
    "N2O": dict(species="N2O", phase="liquid", dh_vap="esdu_n2o"),
}


def n2o_dh_vap(T: float) -> float:
    """Heat of vaporization of saturated N2O [J/kmol], ESDU 91022 correlation."""
    Tc = 309.57
    if T >= Tc:
        return 0.0
    x = 1 - T / Tc
    hl = -200 + 116.043 * x ** (1 / 3) - 917.225 * x ** (2 / 3) + 794.779 * x - 589.587 * x ** (4 / 3)
    hv = -200 + 440.055 * x ** (1 / 3) - 459.701 * x ** (2 / 3) + 434.081 * x - 485.338 * x ** (4 / 3)
    return (hv - hl) * 1e3 * 44.013  # kJ/kg -> J/kmol


@lru_cache(maxsize=1)
def product_gas() -> ct.Solution:
    sp = ct.Species.list_from_file("nasa_gas.yaml")
    keep = [s for s in sp
            if set(s.composition) <= {"C", "H", "O", "N"}
            and s.charge == 0]
    return ct.Solution(thermo="ideal-gas", species=keep)


def reactant_enthalpy(name: str, T: float) -> tuple[str, float]:
    """Return (cantera species name, molar enthalpy J/kmol) for a propellant at T."""
    p = PROPELLANTS[name]
    gas = product_gas()
    sp = p["species"]
    if "h_abs" in p:
        return sp, p["h_abs"]
    gas.TPX = T, ct.one_atm, {sp: 1}
    h = gas.enthalpy_mole
    if p["phase"] == "liquid":
        dh = n2o_dh_vap(T) if p["dh_vap"] == "esdu_n2o" else p["dh_vap"]
        h -= dh
    return sp, h


@dataclass
class Result:
    of: float
    pc: float
    Tc: float
    MW_c: float
    gamma_c: float          # equilibrium isentropic exponent at chamber (dlnp/dlnrho)_s
    cstar: float
    p_t: float
    T_t: float
    p_e: float
    T_e: float
    eps: float
    isp_amb: float          # at given ambient pressure [s]
    isp_vac: float          # [s]
    cf_amb: float
    cp_frozen_c: float      # [J/kg K]

    def as_dict(self):
        return asdict(self)


class Engine:
    """Equilibrium engine performance for one propellant pair at one O/F and Pc."""

    def __init__(self, fuel, ox, of, pc, T_fuel=298.15, T_ox=298.15):
        self.of, self.pc = of, pc
        gas = product_gas()
        fsp, hf = reactant_enthalpy(fuel, T_fuel)
        osp, ho = reactant_enthalpy(ox, T_ox)
        Wf, Wo = gas.molecular_weights[gas.species_index(fsp)], gas.molecular_weights[gas.species_index(osp)]
        # per kg of mixture
        yf, yo = 1 / (1 + of), of / (1 + of)
        self.h0 = yf * hf / Wf + yo * ho / Wo
        gas.TPY = 1000.0, pc, {fsp: yf, osp: yo}
        self.Y_reactants = gas.Y.copy()

        def h_err(T):  # equilibrium enthalpy at (T, pc) minus reactant enthalpy
            gas.TPY = T, pc, self.Y_reactants
            gas.equilibrate("TP")
            return gas.enthalpy_mass - self.h0

        T_ad = brentq(h_err, 300.0, 6000.0, xtol=1e-6)
        h_err(T_ad)
        self.Tc, self.s0 = gas.T, gas.entropy_mass
        self.MWc = gas.mean_molecular_weight
        self.chamber = gas.state.copy()
        self.cp_frozen_c = gas.cp_mass   # transport properties come in stage 2 (Bartz)
        self._throat()

    def _expand(self, p):
        gas = product_gas()
        gas.state = self.chamber
        gas.SP = self.s0, p
        gas.equilibrate("SP")
        u = np.sqrt(max(2 * (self.h0 - gas.enthalpy_mass), 0.0))
        return gas, u, gas.density * u

    def _throat(self):
        res = minimize_scalar(lambda r: -self._expand(r * self.pc)[2],
                              bounds=(0.40, 0.75), method="bounded",
                              options={"xatol": 1e-7})
        gas, self.u_t, self.G_t = self._expand(res.x * self.pc)
        self.p_t, self.T_t = gas.P, gas.T
        self.cstar = self.pc / self.G_t

    def isentropic_exponent(self, dp=1e-3):
        g1, _, _ = self._expand(self.pc * (1 - dp))
        r1 = g1.density
        gas = product_gas(); gas.state = self.chamber
        r0 = gas.density
        return np.log(1 / (1 - dp)) / np.log(r0 / r1)

    def exit_state(self, eps=None, pe=None):
        """Supersonic exit from area ratio eps, or from exit pressure pe."""
        if pe is None:
            f = lambda lp: self.G_t / self._expand(np.exp(lp))[2] - eps
            pe = np.exp(brentq(f, np.log(self.pc * 1e-6), np.log(self.p_t * 0.999), xtol=1e-10))
        gas, u, G = self._expand(pe)
        return pe, gas.T, u, self.G_t / G

    def performance(self, eps=None, pe=None, pa=ct.one_atm) -> Result:
        pe, Te, ue, eps = self.exit_state(eps, pe)
        At_per_mdot = 1 / self.G_t
        Ae_per_mdot = eps * At_per_mdot
        isp_vac = (ue + pe * Ae_per_mdot) / G0
        isp_amb = (ue + (pe - pa) * Ae_per_mdot) / G0
        cf_amb = isp_amb * G0 / self.cstar
        return Result(self.of, self.pc, self.Tc, self.MWc, self.isentropic_exponent(),
                      self.cstar, self.p_t, self.T_t, pe, Te, eps, isp_amb, isp_vac, cf_amb,
                      self.cp_frozen_c)


def run_case(cfg: dict, eps=None, pa=ct.one_atm, of=None) -> Result:
    """Run from an engine.yaml dict. Without eps, expands to pe = pa (optimum)."""
    p, op = cfg["propellants"], cfg["operating"]
    e = Engine(p["fuel"], p["oxidizer"], of or p["of_ratio"], op["chamber_pressure_Pa"],
               p.get("fuel_temp_K", 298.15), p.get("oxidizer_temp_K", 298.15))
    return e.performance(eps=eps, pe=None if eps else pa, pa=pa)
