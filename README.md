# ablasim

Quasi-1D simulator for ablative-lined rocket engines: thermochemistry → nozzle flow and Bartz heat flux → layered wall conduction → pyrolysis, silica melt and surface recession, with the contour updated every time step. Built for the Space Enterprise at Berkeley silica-lined, CF-overwrapped engine.

## Stage 0: define the engine

1. Export your chamber/nozzle inner contour from CAD to `data/contour.csv` with columns `x_m,r_m` (x = 0 at injector face).
2. Fill every `null` in `engine.yaml`.
3. Run the gate:

```bash
pip install pyyaml numpy
python -m ablasim.check engine.yaml
```

Stage 0 is done when it prints `complete`.

## Roadmap

| # | Stage | Done when |
|---|-------|-----------|
| 0 | Define inputs | `ablasim.check` reports nothing missing |
| 1 | Thermochemistry (Cantera) | Tc, γ, c*, Isp within ~1% of NASA CEA |
| 2 | Quasi-1D nozzle + Bartz heat flux | Matches hand calcs; q peaks at throat |
| 3 | Wall thermal model (silica + CF) | Matches analytic slab; bondline T(t) output |
| 4 | Ablation + recession, contour updated each step | Mass/energy balance closes |
| 5 | Validate vs hot fire | Predicted vs measured with % error |
| 6 | Web app + docs | Teammate runs a case in the browser |

## Reference data

- `data/reference/e3final_rpa.txt`: RPA run of the previous team engine (e3final, 2023). IPA / LOX, O/F 1.9, Pc 2.068 MPa, Ae/At 6.43. Used as the Stage 1 validation case: Cantera must reproduce its Tc, gamma, c*, and Isp within ~1%.

## Getting the contour out of Fusion 360

1. Create Sketch on the origin plane that contains the engine centerline.
2. In the sketch: Create → Project / Include → Intersect, and select the engine body. This draws where the body cuts the plane.
3. Delete everything except the inner wall curves on one side of the centerline (injector face to nozzle exit).
4. Finish Sketch, then right-click the sketch in the Browser → Save As DXF.
5. Convert:

```bash
pip install ezdxf
python -m ablasim.dxf_to_csv contour.dxf --units mm --axis x
```

Use `--units` to match the document units (Browser → Document Settings → Units), `--axis y` if the centerline is on the sketch's Y axis, and `--flip` if the nozzle points toward negative coordinates. The script prints throat radius, contraction and expansion ratio so you can sanity-check against CAD.

## Stage 1: thermochemistry

```bash
pip install cantera scipy matplotlib pytest
python -m pytest tests            # gate: matches e3final RPA run within 1%
python scripts/stage1.py engine.yaml
```

Shifting-equilibrium chamber + nozzle with Cantera and NASA Glenn thermo data (same data as CEA/RPA). Liquid propellant enthalpies: IPA via heat of vaporization, LOX at CEA's O2(L) reference, N2O via the ESDU 91022 saturated-liquid correlation.

Validation vs e3final RPA (IPA/LOX, O/F 1.9, 300 psi, eps 6.43): Tc, c*, throat and exit state, Isp (SL and vac), isentropic exponent and MW all within 0.11%.

## Stage 2: nozzle flow and heat flux

`ablasim/flow.py` reads the contour, solves the area–Mach relation (subsonic before the throat, supersonic after), and gets T, p, ρ and velocity at every station from isentropic relations. Gas-side heat transfer uses the Bartz correlation with the σ correction and the recovery temperature. At the Onyx throat with a 300 K wall: h_g ≈ 8.4 kW/(m²·K), q ≈ 21.8 MW/m².

## Stage 3: wall temperatures

`ablasim/wall.py` solves 1D transient conduction through each wall station: silica-phenolic liner, then the CF/epoxy overwrap, with an insulated back face (the engine sits inside the body tube). Implicit finite-volume scheme, so it is stable for any time step. Gas heating is coupled implicitly at the surface. Liner conductivity varies with temperature (`data/k_silica_wang2024.csv`, from Wang et al., *Compos. Sci. Technol.* 256, 2024). Checked against the semi-infinite constant-flux analytic solution and an energy-conservation test.

![Wall temperature map](docs/stage3_wall_map.png)

## Stage 4: ablation and recession

The surface is capped at the silica melt temperature (1980 K). Any gas heat the wall can't conduct away melts liner at a rate set by the effective heat of ablation H_abl, and the grid recedes each step. A blowing correction cuts h_g using the gas given off by the ablating liner. Burn-through is detected and reported.

```bash
python scripts/stage4_engine.py     # recession + peak bondline T along the whole engine
python scripts/stage4_blowing.py    # throat recession with vs without blowing
```

![Recession and bondline temperature along Onyx](docs/stage4_engine.png)

**What it shows for Onyx (20 s burn, H_abl = 5 MJ/kg):**
- Chamber loses ~2 mm and the nozzle exit under 1 mm: safe, with margin.
- The throat loses ~9.3 of 12.7 mm, and the bondline there peaks around 710 K, well above the 180 °C epoxy limit. The problem zone is only about x = 185–230 mm, which points to a local graphite throat insert or a thicker liner in that zone.
- Blowing only reduces throat recession by ~2% here.

**Limitations (honest list):**
- H_abl is the biggest unknown. Burn-through time ranges from ~7 s to survival across 0.5–10 MJ/kg. It needs to come from hot-fire data (Stage 5).
- Each station is solved on its own (no axial conduction), and throat growth is not yet fed back into chamber pressure.
- Constant γ and Eucken Prandtl number in Bartz (Pr is ~25% high vs RPA).

## Tests

```bash
python -m pytest tests
```
Thermochemistry vs RPA, area–Mach and isentropic relations, Bartz/heat flux, the wall solver vs the analytic solution, energy conservation, ablation, burn-through, k(T) and blowing.
