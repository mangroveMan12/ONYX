"""Stage 3: transient heat conduction through the Onyx wall (silica-phenolic liner + CF overwrap)."""
from pathlib import Path

import numpy as np
from scipy.special import erfc
from scipy.linalg import solve_banded


def load_k_table(path):
    """Return temperature [K] and k [W/(m K)] arrays from a two-column CSV (T_K, k_W_mK)."""
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    T_TABLE = data[:, 0]
    K_TABLE = data[:, 1]
    return T_TABLE, K_TABLE


# load the table once, when wall.py is imported; path works no matter where you run from
K_TABLE_PATH = Path(__file__).resolve().parents[1] / "data" / "k_silica_wang2024.csv"
T_TABLE, K_TABLE = load_k_table(K_TABLE_PATH)


def k_silica(T):
    """k of high-silica/phenolic at temperature T [W/(m K)], interpolated from the table."""
    return np.interp(T, T_TABLE, K_TABLE)


def semi_infinite_flux(q, k, rho, cp, t, y, T_i=300.0):
    """Analytic T(y, t) for a constant surface heat flux q into a semi-infinite solid.

    q   : heat flux into the surface [W/m^2]
    k   : thermal conductivity [W/(m K)]
    rho : density [kg/m^3]
    cp  : specific heat [J/(kg K)]
    t   : time since heating started [s]
    y   : depth below the surface [m] (scalar or array)
    T_i : initial uniform temperature [K]
    """
    alpha = k / (rho * cp)                     # thermal diffusivity [m^2/s]
    L = np.sqrt(alpha * t)                     # how far heat has soaked in

    term1 = (2.0 * q / k) * L / np.sqrt(np.pi) * np.exp(-y**2 / (4.0 * L**2))
    term2 = (q * y / k) * erfc(y / (2.0 * L))
    return T_i + term1 - term2


def build_grid(layers, n_per_layer=40):
    """Return y (node depths), k, rho, cp at each node, and the bondline index."""
    y_list, k_list, rho_list, cp_list = [], [], [], []
    y_start = 0.0

    for i, layer in enumerate(layers):
        # node depths for this layer
        y_layer = np.linspace(y_start, y_start + layer["thickness"], n_per_layer + 1)

        # skip the first node if this isn't the first layer (shared bondline)
        if i > 0:
            y_layer = y_layer[1:]

        y_list.append(y_layer)
        k_list.append(np.full(len(y_layer), layer["k"]))
        rho_list.append(np.full(len(y_layer), layer["rho"]))
        cp_list.append(np.full(len(y_layer), layer["cp"]))

        y_start = y_start + layer["thickness"]

    y = np.concatenate(y_list)
    k = np.concatenate(k_list)
    rho = np.concatenate(rho_list)
    cp = np.concatenate(cp_list)

    i_bond = len(y_list[0]) - 1   # last node of the first layer
    return {"y": y, "k": k, "rho": rho, "cp": cp, "i_bond": i_bond}


def step_implicit(T, dt, grid, q_surface=0.0, h_surf=0.0, T_gas=0.0, T_fixed=None,
                  k_of_T=k_silica):
    """Advance wall temperatures T by one time step dt (implicit, stable for any dt).

    Surface heating, either or both:
      q_surface      : a fixed heat flux into the surface [W/m^2]
      h_surf, T_gas  : convection from the gas, h_surf*(T_gas - T_surface_new),
                       using the NEW surface temperature so it can't overshoot T_gas
      T_fixed        : if given, hold the surface at exactly this temperature (melting)
    k_of_T           : function giving the liner's k at a temperature; None = use the grid's constant k
    """
    k = grid["k"].copy()                       # don't change the grid itself
    if k_of_T is not None:
        nb = grid["i_bond"]
        k[:nb + 1] = k_of_T(T[:nb + 1])        # silica nodes get k at their own temperature

    # step 1: heat capacity of each slice
    y = grid["y"]
    rhocp = grid["rho"] * grid["cp"]
    dy = np.diff(y)
    rhocp_gap = rhocp[1:]
    C = np.zeros_like(y)
    C[:-1] += rhocp_gap * dy / 2
    C[1:] += rhocp_gap * dy / 2

    # step 2: conductance of each gap
    k_gap = k[1:]
    G = k_gap / dy

    # step 3: one equation per slice
    n = len(y)
    G_L = np.zeros(n)
    G_R = np.zeros(n)
    G_L[1:] = G
    G_R[:-1] = G
    a = -G_L
    b = C / dt + G_L + G_R
    c = -G_R
    d = C / dt * T
    d[0] += q_surface                      # fixed heat flux at the surface
    b[0] += h_surf                         # gas convection, implicit in the new surface T
    d[0] += h_surf * T_gas
    if T_fixed is not None:                # pin the surface node
        b[0] = 1.0
        c[0] = 0.0
        d[0] = T_fixed

    # step 4: solve all slices at once
    ab = np.zeros((3, n))
    ab[0, 1:] = c[:-1]        # upper diagonal: right neighbors
    ab[1, :] = b              # main diagonal: each slice itself
    ab[2, :-1] = a[1:]        # lower diagonal: left neighbors
    return solve_banded((1, 1), ab, d)


def run_station(grid, h_func, T_gas, t_burn, t_end, dt=0.01, T_i=300.0, snap_times=()):
    """March one wall column through the burn and the cooldown after it.

    grid   : from build_grid
    h_func : function giving h_g for a given surface temperature (Bartz at this station)
    T_gas  : gas recovery temperature at this station [K]
    t_burn : burn time [s]; after this no gas heat comes in
    t_end  : total time to simulate, burn + cooldown [s]
    snap_times : times [s] at which to save the full temperature profile through the wall
    """
    T = np.full(len(grid["y"]), T_i)          # wall starts cold
    n_steps = int(round(t_end / dt))

    t_hist = np.zeros(n_steps + 1)
    T_surf = np.zeros(n_steps + 1)
    T_bond = np.zeros(n_steps + 1)
    T_surf[0], T_bond[0] = T[0], T[grid["i_bond"]]
    snap_steps = {int(round(ts / dt)): ts for ts in snap_times}
    snaps = {}

    for n in range(1, n_steps + 1):
        t = n * dt
        if t <= t_burn:
            h = h_func(T[0])                   # Bartz h_g at the current surface temperature
        else:
            h = 0.0                            # engine off
        T = step_implicit(T, dt, grid, h_surf=h, T_gas=T_gas)

        t_hist[n] = t
        T_surf[n] = T[0]
        T_bond[n] = T[grid["i_bond"]]
        if n in snap_steps:
            snaps[snap_steps[n]] = T.copy()

    return {"t": t_hist, "T_surf": T_surf, "T_bond": T_bond, "T_final": T, "snaps": snaps}


def run_engine(x, r, layers, t_burn, t_end, dt=0.05, n_stations=50, n_per_layer=40):
    """Run a wall column at stations along the whole engine.

    Each station gets its own gas heat from Stage 2 (Bartz h_g and T_gas at that x).
    Returns a summary per station: when the surface melts, and the bondline temperatures.
    """
    from ablasim import flow  # Stage 2

    prof = flow.flow_profile(x, r)
    i_t = prof["i_t"]
    Dt = 2.0 * r[i_t]
    mu, cp, Pr = flow.transport(flow.T0, flow.MW, flow.GAMMA_THROAT, flow.R_GAS)
    T_gas_all = flow.gas_recovery_temp(prof["T"], prof["M"], flow.GAMMA_THROAT, Pr)

    grid = build_grid(layers, n_per_layer)
    idx = np.unique(np.append(np.linspace(0, len(x) - 1, n_stations).astype(int), i_t))

    out = {k: [] for k in ("x", "T_surf_max", "t_melt", "T_bond_burnout", "T_bond_max", "t_bond_max")}
    for i in idx:
        def h_func(Tw, i=i):
            return flow.bartz_h(Dt, flow.R_C_THROAT, flow.P0, flow.CSTAR * flow.ETA_CSTAR, flow.T0,
                                mu, cp, Pr, flow.GAMMA_THROAT, prof["eps"][i], prof["M"][i], Tw)

        res = run_station(grid, h_func, T_gas_all[i], t_burn, t_end, dt)
        melted = res["T_surf"] >= 1980.0
        k_burn = np.argmin(abs(res["t"] - t_burn))
        k_peak = res["T_bond"].argmax()

        out["x"].append(x[i])
        out["T_surf_max"].append(res["T_surf"].max())
        out["t_melt"].append(res["t"][melted.argmax()] if melted.any() else np.nan)
        out["T_bond_burnout"].append(res["T_bond"][k_burn])
        out["T_bond_max"].append(res["T_bond"][k_peak])
        out["t_bond_max"].append(res["t"][k_peak])

    return {k: np.array(v) for k, v in out.items()}


def step_ablate(T, dt, grid, h_surf, T_gas, T_melt=1980.0):
    """One time step with a melt cap. Returns new T and the leftover heat flux."""
    T_new = step_implicit(T, dt, grid, h_surf=h_surf, T_gas=T_gas)   # trial step
    if T_new[0] <= T_melt:
        return T_new, 0.0                                            # no melting

    T_new = step_implicit(T, dt, grid, T_fixed=T_melt)               # redo, surface pinned

    y = grid["y"]
    dy0 = y[1] - y[0]
    G0 = k_silica(T[1]) / dy0                                        # same k the solve used
    C0 = grid["rho"][1] * grid["cp"][1] * dy0 / 2

    q_in = h_surf * (T_gas - T_melt)                                 # heat from the gas
    q_wall = G0 * (T_melt - T_new[1]) + C0 * (T_melt - T[0]) / dt    # heat the wall takes
    q_melt = max(q_in - q_wall, 0.0)                                 # leftover melts silica
    return T_new, q_melt


def recede(T, grid, layers, ds, n_per_layer=40):
    """Remove ds of liner from the hot side. Returns new T, new grid, new layers."""
    layers_new = [layer.copy() for layer in layers]
    layers_new[0]["thickness"] -= ds
    if layers_new[0]["thickness"] <= 0:
        raise RuntimeError("liner burned through")
    grid_new = build_grid(layers_new, n_per_layer=n_per_layer)

    # new node at depth y used to be at depth y + ds
    T_new = np.interp(grid_new["y"] + ds, grid["y"], T)
    return T_new, grid_new, layers_new


def run_station_ablate(layers, h_func, T_gas, t_burn, t_end, dt=0.05,
                       H_abl=2.0e6, T_melt=1980.0, T_i=300.0, n_per_layer=40,
                       cp_gas=1950.0, f_gas=0.15, blowing=True):
    """March one wall column through burn + cooldown, with melting, recession and blowing."""
    m_gas = 0.0                          # gas leaving the surface [kg/(m^2 s)]
    grid = build_grid(layers, n_per_layer)
    T = np.full(len(grid["y"]), T_i)
    recession = 0.0                      # total liner thickness lost so far [m]
    t_burnthrough = None

    n_steps = int(round(t_end / dt))
    t_hist = np.zeros(n_steps + 1)
    T_surf = np.zeros(n_steps + 1)
    T_bond = np.zeros(n_steps + 1)
    recession_hist = np.zeros(n_steps + 1)
    T_surf[0], T_bond[0] = T[0], T[grid["i_bond"]]

    for n in range(1, n_steps + 1):
        t = n * dt
        if t <= t_burn:
            h0 = h_func(T[0])                                   # Bartz, no blowing
            if blowing:
                h = h0 * blowing_factor(m_gas, cp_gas, h0)      # cut by outgassing
            else:
                h = h0
        else:
            h = 0.0                                             # engine off
        T, q_melt = step_ablate(T, dt, grid, h, T_gas, T_melt=T_melt)

        ds = q_melt * dt / (grid["rho"][0] * H_abl)             # thickness melted this step [m]
        m_gas = f_gas * grid["rho"][0] * ds / dt                # gas it gives off, used next step
        if ds > 0:
            try:
                T, grid, layers = recede(T, grid, layers, ds, n_per_layer=n_per_layer)
            except RuntimeError:
                t_burnthrough = t
                recession += layers[0]["thickness"]
                t_hist[n:], T_surf[n:], T_bond[n:] = t, np.nan, np.nan
                recession_hist[n:] = recession
                break
        recession += ds

        t_hist[n] = t
        T_surf[n] = T[0]
        T_bond[n] = T[grid["i_bond"]]
        recession_hist[n] = recession

    return {"t": t_hist, "T_surf": T_surf, "T_bond": T_bond, "recession": recession_hist,
            "t_burnthrough": t_burnthrough, "T_final": T, "layers": layers}

def blowing_factor(m_gas, cp_gas, h0, lam=0.4):
    """How much outgassing cuts the gas heat transfer coefficient (1 = no effect).

    m_gas  : gas leaving the surface [kg/(m^2 s)]
    cp_gas : specific heat of the flame gas [J/(kg K)]
    h0     : h_g with no blowing (Bartz) [W/(m^2 K)]
    lam    : 0.4, typical for turbulent boundary layers
    """
    B  = m_gas * cp_gas / h0
    if B < 1e-9:
        return 1.0
    return np.log(1 + 2*lam*B) / (2*lam*B)


def run_engine_ablate(x, r, layers, t_burn, t_end, dt=0.05, n_stations=50,
                      H_abl=5.0e6, blowing=True, n_per_layer=40):
    """Ablation at stations along the whole engine: recession, burn-through, peak bondline T."""
    from ablasim import flow  # Stage 2

    prof = flow.flow_profile(x, r)
    i_t = prof["i_t"]
    Dt = 2.0 * r[i_t]
    mu, cp, Pr = flow.transport(flow.T0, flow.MW, flow.GAMMA_THROAT, flow.R_GAS)
    T_gas_all = flow.gas_recovery_temp(prof["T"], prof["M"], flow.GAMMA_THROAT, Pr)
    idx = np.unique(np.append(np.linspace(0, len(x) - 1, n_stations).astype(int), i_t))

    out = {k: [] for k in ("x", "recession", "t_burnthrough", "T_bond_max")}
    for i in idx:
        def h_func(Tw, i=i):
            return flow.bartz_h(Dt, flow.R_C_THROAT, flow.P0, flow.CSTAR * flow.ETA_CSTAR, flow.T0,
                                mu, cp, Pr, flow.GAMMA_THROAT, prof["eps"][i], prof["M"][i], Tw)

        res = run_station_ablate([d.copy() for d in layers], h_func, T_gas_all[i], t_burn, t_end,
                                 dt, H_abl=H_abl, cp_gas=cp, blowing=blowing, n_per_layer=n_per_layer)

        out["x"].append(x[i])
        out["recession"].append(res["recession"][-1])
        out["t_burnthrough"].append(res["t_burnthrough"] if res["t_burnthrough"] is not None else np.nan)
        out["T_bond_max"].append(np.nanmax(res["T_bond"]))

    return {k: np.array(v) for k, v in out.items()}
