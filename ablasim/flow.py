"""Stage 2: quasi-1D nozzle flow and Bartz heat flux along the contour."""
import numpy as np
from scipy.optimize import brentq

# Onyx design point, from Stage 1 (IPA / N2O, O/F 4.0, Pc 350 psi) 
R_UNIV = 8314.46
P0     = 2.413e6
T0     = 2900.0
MW     = 23.94
R_GAS  = R_UNIV / MW
RHO0   = 2.396
CSTAR  = 1543.0
ETA_CSTAR = 0.95
GAMMA_CHAMBER = 1.199
GAMMA_THROAT  = 1.217
GAMMA_EXIT    = 1.259

# mach from area ratio function and isentropic state function
def mach_from_area(eps, gamma, supersonic):
    """Return Mach number for area ratio eps = A/At."""
    g = gamma

    def area_ratio(M):
        return (1.0 / M) * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M**2)) ** ((g + 1.0) / (2.0 * (g - 1.0)))

    def f(M):
        return area_ratio(M) - eps

    # determining mach regions
    if abs(eps - 1.0) < 1e-10:
        return 1.0
    if supersonic:
        low, high = 1.0, 10.0
    else:
        low, high = 0.001, 1.0
    return brentq(f, low, high)

# function to find the isentropic state at a given Mach number
def isentropic_state(M, T0, p0, rho0, gamma, R_gas):
    """Return (T, p, rho, a, u) at Mach M for isentropic flow from chamber (T0, p0, rho0)."""
    T = T0 / (1.0 + 0.5 * (gamma - 1.0) * M**2)
    p = p0 * (T / T0) ** (gamma / (gamma - 1.0))
    rho = rho0 * (T / T0) ** (1.0 / (gamma - 1.0))
    a = np.sqrt(gamma * R_gas * T)
    u = M * a
    return T, p, rho, a, u

# load contour from CSV file for ONYX nozzle
def load_contour(path):
    """Return x, r arrays (m) from contour.csv (columns x_m, r_m)."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    x = data[:, 0]
    r = data[:, 1]
    return x, r

# properties at discrete stations along the nozzle contour
def flow_profile(x, r, gamma=GAMMA_THROAT):
    """Mach, T, p, rho, a, u at every station along the contour (constant gamma)."""
    i_t = np.argmin(r)                 # throat = smallest radius
    eps = (r / r[i_t]) ** 2            # A/At = (r/rt)^2 for a round nozzle

    # compute Mach number at each station in a range of subsonic and supersonic flow
    M = np.zeros_like(r)
    for i in range(len(r)):
        M[i] = mach_from_area(eps[i], gamma, supersonic=(i >= i_t))

    T, p, rho, a, u = isentropic_state(M, T0, P0, RHO0, gamma, R_GAS)
    return {"x": x, "r": r, "eps": eps, "M": M,
            "T": T, "p": p, "rho": rho, "a": a, "u": u, "i_t": i_t}


# creates variables that determine ablation and heat flux along the nozzle contour
def transport(T, MW, gamma, R_gas, Pr_override=None):
    """Return (mu, cp, Pr) for the combustion gas.

    mu : viscosity [Pa·s], Bartz's fit converted to SI
    cp : specific heat [J/(kg·K)], from gamma and R
    Pr : Prandtl number, Eucken's approximation unless Pr_override is given
    """
    mu = 1.184e-7 * MW**0.5 * T**0.6
    cp = gamma * R_gas / (gamma - 1.0)
    Pr = Pr_override if Pr_override is not None else 4.0 * gamma / (9.0 * gamma - 5.0)
    return mu, cp, Pr

# Bartz equation for hot-gas heat transfer coefficient along the nozzle contour
def bartz_h(Dt, r_c, p0, cstar, T0, mu, cp, Pr, gamma, eps, M, T_wall):
    """Bartz hot-gas heat transfer coefficient h_g [W/(m^2 K)].

    Dt     : throat diameter [m]
    r_c    : throat radius of curvature [m]
    p0     : chamber pressure [Pa]
    cstar  : characteristic velocity [m/s] (use delivered c*)
    T0     : chamber temperature [K]
    mu, cp, Pr : chamber transport properties (from transport())
    gamma  : ratio of specific heats
    eps    : local area ratio A/At (scalar or array)
    M      : local Mach number (scalar or array)
    T_wall : hot-side wall temperature [K] (scalar or array)
    """
    X = 1.0 + 0.5 * (gamma - 1.0) * M**2

    # sigma: boundary-layer property correction (cold wall -> sigma > 1)
    sigma = 1.0 / ((0.5 * (T_wall / T0) * X + 0.5) ** 0.68 * X ** 0.12)

    # h_g at the throat, before the station and sigma factors
    h_throat = (0.026 / Dt**0.2) * (mu**0.2 * cp / Pr**0.6) \
               * (p0 / cstar) ** 0.8 * (Dt / r_c) ** 0.1

    # scale to each station by (At/A)^0.9 and apply sigma
    return h_throat * (1.0 / eps) ** 0.9 * sigma


def gas_recovery_temp(T, M, gamma, Pr):
    """T_gas: recovery temperature the gas presents to the wall [K]."""
    r_rec = Pr ** (1.0 / 3.0)          # turbulent recovery factor
    return T * (1.0 + r_rec * 0.5 * (gamma - 1.0) * M**2)


R_C_THROAT = 0.0343   # m, mean of the DXF throat arcs (54.6 mm upstream, 13.9 mm downstream)


def heat_flux_profile(x, r, T_wall, gamma=GAMMA_THROAT, r_c=R_C_THROAT, Pr_override=None):
    """Full Stage 2 result: flow state, h_g, T_gas and heat flux q at every station."""
    prof = flow_profile(x, r, gamma)            # M, T at every x
    i_t = prof["i_t"]
    Dt = 2.0 * r[i_t]                           # throat diameter

    mu, cp, Pr = transport(T0, MW, gamma, R_GAS, Pr_override)   # gas properties

    h_g = bartz_h(Dt, r_c, P0, CSTAR * ETA_CSTAR, T0, mu, cp, Pr,
                  gamma, prof["eps"], prof["M"], T_wall)        # h at every x
    T_gas = gas_recovery_temp(prof["T"], prof["M"], gamma, Pr)  # T_gas at every x
    q = h_g * (T_gas - T_wall)                                  # the one equation

    prof.update({"h_g": h_g, "T_gas": T_gas, "q": q, "T_wall": T_wall,
                 "mu": mu, "cp": cp, "Pr": Pr, "Dt": Dt})
    return prof


if __name__ == "__main__":
    x, r = load_contour("data/contour.csv")
    prof = heat_flux_profile(x, r, T_wall=300.0)
    i_t = prof["i_t"]
    print(f"throat at x = {x[i_t]*1e3:.1f} mm, r = {r[i_t]*1e3:.2f} mm")
    print(f"chamber: M = {prof['M'][0]:.3f}, T = {prof['T'][0]:.0f} K, q = {prof['q'][0]/1e6:.1f} MW/m2")
    print(f"throat:  M = {prof['M'][i_t]:.3f}, T = {prof['T'][i_t]:.0f} K, h_g = {prof['h_g'][i_t]:.0f} W/m2K, q = {prof['q'][i_t]/1e6:.1f} MW/m2")
    print(f"exit:    M = {prof['M'][-1]:.3f}, T = {prof['T'][-1]:.0f} K, q = {prof['q'][-1]/1e6:.1f} MW/m2")