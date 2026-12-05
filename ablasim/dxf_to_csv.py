"""Convert a Fusion 360 section-sketch DXF of the inner wall into data/contour.csv.

Usage:
    python -m ablasim.dxf_to_csv contour.dxf --units mm --axis x
    python -m ablasim.dxf_to_csv contour.dxf --units in --axis y --flip

Sketch requirements: only the inner wall curves on ONE side of the engine
centerline, from injector face to nozzle exit. The centerline must lie on the
sketch's X axis (--axis x) or Y axis (--axis y).

Output: x_m,r_m with x = 0 at the injector face, strictly increasing.
"""
import argparse
import sys

import ezdxf
import numpy as np

UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}


def sample_entities(msp, step, axis_i=0):
    pts = []
    for e in msp:
        t = e.dxftype()
        try:
            if t == "LINE":
                a, b = np.array(e.dxf.start)[:2], np.array(e.dxf.end)[:2]
                if abs(b[axis_i] - a[axis_i]) < 1e-9 * max(np.linalg.norm(b - a), 1e-12):
                    continue  # face perpendicular to the axis (injector face, exit plane): not wall
                n = max(2, int(np.linalg.norm(b - a) / step) + 1)
                pts += list(np.linspace(a, b, n))
            elif t == "SPLINE":
                pts += [np.array(p)[:2] for p in e.construction_tool().approximate(400)]
            elif t in ("ARC", "CIRCLE", "ELLIPSE"):
                pts += [np.array(p)[:2] for p in e.flattening(step / 4)]
            elif t in ("LWPOLYLINE", "POLYLINE"):
                pts += [np.array(p)[:2] for p in e.flattening(step / 4)] if hasattr(e, "flattening") \
                    else [np.array(p)[:2] for p in e.points()]
        except Exception as ex:  # skip anything odd, but say so
            print(f"warning: skipped {t}: {ex}", file=sys.stderr)
    return np.array(pts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dxf")
    ap.add_argument("--units", choices=UNITS, required=True, help="units the sketch was drawn in")
    ap.add_argument("--axis", choices=["x", "y"], default="x", help="sketch axis the engine centerline lies on")
    ap.add_argument("--flip", action="store_true", help="use if the nozzle exit is at the low-coordinate end")
    ap.add_argument("--out", default="data/contour.csv")
    ap.add_argument("--n", type=int, default=400, help="output points")
    a = ap.parse_args(argv)

    msp = ezdxf.readfile(a.dxf).modelspace()
    raw = sample_entities(msp, step=0.5, axis_i=0 if a.axis == "x" else 1)
    if len(raw) < 3:
        sys.exit("No usable curves found in the DXF.")
    s = UNITS[a.units]
    ax, rad = (raw[:, 0], raw[:, 1]) if a.axis == "x" else (raw[:, 1], raw[:, 0])
    x, r = ax * s, np.abs(rad) * s
    if a.flip:
        x = -x
    x -= x.min()

    keep = r > 1e-6
    x, r = x[keep], r[keep]
    # Inner wall is single-valued r(x): sort by x, keep the smallest r at repeated x, then resample
    o = np.lexsort((r, x)); x, r = x[o], r[o]
    first = np.r_[True, np.diff(x) > 1e-9]
    x, r = x[first], r[first]
    xs = np.linspace(x.min(), x.max(), a.n)
    rmin = np.interp(xs, x, r)
    it = int(np.argmin(rmin))
    print(f"points: {len(xs)}  length: {xs[-1]*1e3:.1f} mm")
    print(f"chamber r: {rmin[0]*1e3:.2f} mm  throat r: {rmin[it]*1e3:.2f} mm at x = {xs[it]*1e3:.1f} mm  "
          f"exit r: {rmin[-1]*1e3:.2f} mm")
    print(f"contraction ratio: {(rmin[0]/rmin[it])**2:.2f}  expansion ratio: {(rmin[-1]/rmin[it])**2:.2f}")
    if it in (0, len(xs) - 1):
        print("warning: throat is at an end. Check --axis / --flip, or that only the inner wall is in the sketch.")
    np.savetxt(a.out, np.column_stack([xs, rmin]), delimiter=",", header="x_m,r_m", comments="", fmt="%.6f")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
