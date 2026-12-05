# ONYX

Tools for calculating integral phenomena for space flight.

## ablasim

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
