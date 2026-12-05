"""Stage 1 report: design point + O/F sweep for the engine in engine.yaml.

    python scripts/stage1.py engine.yaml

Without a contour, the nozzle is expanded to sea-level optimum (pe = 1 atm).
Writes results/stage1_design_point.txt, results/stage1_of_sweep.csv, results/stage1_of_sweep.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablasim.config import load  # noqa: E402
from ablasim.thermo import Engine  # noqa: E402

SERIES, INK, INK2, GRID, BAND = "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e1", "#f1f0ec"
PA = 101325.0


def run(of, cfg):
    p, op = cfg["propellants"], cfg["operating"]
    e = Engine(p["fuel"], p["oxidizer"], of, op["chamber_pressure_Pa"],
               p["fuel_temp_K"], p["oxidizer_temp_K"])
    return e.performance(pe=PA, pa=PA)


def main(path="engine.yaml"):
    cfg = load(path)
    out = Path(cfg["solver"]["output_dir"]); out.mkdir(exist_ok=True)
    p, op = cfg["propellants"], cfg["operating"]
    eta = op.get("c_star_efficiency", 1.0)

    d = run(p["of_ratio"], cfg)
    lines = [
        f"Stage 1 design point: {p['fuel']} / {p['oxidizer']}, O/F {p['of_ratio']}, "
        f"Pc {op['chamber_pressure_Pa']/6894.757:.0f} psi, expanded to 1 atm (no contour yet)",
        f"  Chamber temperature    {d.Tc:8.0f} K",
        f"  Molecular weight       {d.MW_c:8.2f} kg/kmol",
        f"  Isentropic exponent    {d.gamma_c:8.4f}",
        f"  c* ideal               {d.cstar:8.0f} m/s",
        f"  c* delivered (eta={eta}) {d.cstar*eta:6.0f} m/s",
        f"  Throat T / p           {d.T_t:8.0f} K / {d.p_t/1e6:.3f} MPa",
        f"  Optimum area ratio     {d.eps:8.2f}",
        f"  Exit temperature       {d.T_e:8.0f} K",
        f"  Isp sea level (ideal)  {d.isp_amb:8.1f} s",
        f"  Isp vacuum (ideal)     {d.isp_vac:8.1f} s",
        f"  Cf sea level           {d.cf_amb:8.3f}",
        f"  Mass flux at throat    {op['chamber_pressure_Pa']/(d.cstar*eta):8.0f} kg/(m^2 s)  (mdot = this x throat area)",
    ]
    if op.get("mass_flow_kg_s"):
        md, pc, tb = op["mass_flow_kg_s"], op["chamber_pressure_Pa"], op["burn_time_s"]
        At = md * d.cstar * eta / pc
        dt = (4 * At / np.pi) ** 0.5
        F = md * d.isp_amb * eta * 9.80665
        mp = md * tb
        lines += [
            f"Sizing from mdot = {md} kg/s, burn {tb} s (c* efficiency applied):",
            f"  Throat diameter        {dt*1e3:8.1f} mm  ({dt/0.0254:.2f} in)",
            f"  Exit diameter (eps opt){dt*d.eps**0.5*1e3:8.1f} mm  ({dt*d.eps**0.5/0.0254:.2f} in)",
            f"  Thrust, sea level      {F/1e3:8.2f} kN  ({F/4.44822:.0f} lbf)",
            f"  Propellant mass        {mp:8.1f} kg  (IPA {mp/(1+p['of_ratio']):.1f}, {p['oxidizer']} {mp*p['of_ratio']/(1+p['of_ratio']):.1f})",
            f"  Total impulse          {F*tb/1e3:8.0f} kN s",
        ]
    (out / "stage1_design_point.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    ofs = np.round(np.arange(1.5, 7.01, 0.25), 2)
    rows = [run(of, cfg) for of in ofs]
    with open(out / "stage1_of_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["of", "Tc_K", "cstar_m_s", "isp_sl_s", "isp_vac_s", "eps_opt", "gamma", "MW"])
        for r in rows:
            w.writerow([r.of, f"{r.Tc:.1f}", f"{r.cstar:.1f}", f"{r.isp_amb:.2f}", f"{r.isp_vac:.2f}",
                        f"{r.eps:.3f}", f"{r.gamma_c:.4f}", f"{r.MW_c:.3f}"])

    isp = np.array([r.isp_amb for r in rows]); tc = np.array([r.Tc for r in rows])
    lo, hi = p.get("of_ratio_sweep", [p["of_ratio"]] * 2)
    ipk = int(np.argmax(isp))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.6), sharex=True)
    for ax, y, label, unit, fmt in [(axes[0], isp, "Sea-level Isp, ideal", "s", "{:.0f} s"),
                                    (axes[1], tc, "Chamber temperature", "K", "{:.0f} K")]:
        ax.axvspan(lo, hi, color=BAND, zorder=0, lw=0)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.plot(ofs, y, color=SERIES, lw=2)
        ax.plot([p["of_ratio"]], [np.interp(p["of_ratio"], ofs, y)], "o", ms=8, color=SERIES,
                mec="white", mew=2, zorder=3)
        ax.annotate(fmt.format(np.interp(p["of_ratio"], ofs, y)) + f" at O/F {p['of_ratio']}",
                    (p["of_ratio"], np.interp(p["of_ratio"], ofs, y)), xytext=(8, -16),
                    textcoords="offset points", color=INK, fontsize=9)
        ax.set_title(f"{label} ({unit})", loc="left", color=INK, fontsize=11)
    axes[0].annotate(f"peak {isp[ipk]:.0f} s at O/F {ofs[ipk]}", (ofs[ipk], isp[ipk]), xytext=(0, 8),
                     textcoords="offset points", ha="center", color=INK2, fontsize=9)
    axes[1].text(lo + (hi - lo) / 2, tc.min(), "design range", ha="center", va="bottom", color=INK2, fontsize=9)
    axes[1].set_xlabel("Mixture ratio O/F (mass)")
    fig.suptitle(f"{p['fuel']} / {p['oxidizer']} at {op['chamber_pressure_Pa']/6894.757:.0f} psi, "
                 "shifting equilibrium, expanded to 1 atm", x=0.06, ha="left", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "stage1_of_sweep.png", dpi=160, facecolor="white")
    print(f"\npeak sea-level Isp {isp[ipk]:.1f} s at O/F {ofs[ipk]}, Tc there {tc[ipk]:.0f} K")
    print(f"design range O/F {lo}-{hi}: Isp {np.interp(lo, ofs, isp):.1f}-{np.interp(hi, ofs, isp):.1f} s, "
          f"Tc {np.interp(lo, ofs, tc):.0f}-{np.interp(hi, ofs, tc):.0f} K")


if __name__ == "__main__":
    main(*sys.argv[1:])
