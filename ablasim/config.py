"""Load and validate engine.yaml."""
from __future__ import annotations

import csv
from pathlib import Path

import yaml

# Keys that must be filled before stage 0 is done. Dotted paths; "*" = every list item.
REQUIRED = [
    "propellants.fuel",
    "propellants.oxidizer",
    "propellants.oxidizer_temp_K",
    "propellants.of_ratio",
    "operating.chamber_pressure_Pa",
    "operating.burn_time_s",
    "wall.layers.*.thickness_m",
    "wall.throat_insert.present",
]
LINER_REQUIRED = ["resin"]
CF_REQUIRED = ["resin_Tg_K"]
PARAMETRIC_REQUIRED = [
    "throat_radius_m", "chamber_radius_m", "exit_radius_m", "chamber_length_m",
]


def load(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _get(d, dotted):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _expand(cfg, dotted):
    """Expand 'a.b.*.c' over list items into concrete (label, value) pairs."""
    if "*" not in dotted:
        return [(dotted, _get(cfg, dotted))]
    head, tail = dotted.split(".*.")
    items = _get(cfg, head) or []
    return [(f"{head}[{i}].{tail}", _get(it, tail)) for i, it in enumerate(items)]


def missing_fields(cfg: dict, base_dir: Path) -> list[str]:
    missing = [lbl for key in REQUIRED for lbl, v in _expand(cfg, key) if v is None]

    layers = _get(cfg, "wall.layers") or []
    for i, layer in enumerate(layers):
        req = LINER_REQUIRED if layer.get("model") == "charring_melting_ablator" else CF_REQUIRED
        missing += [f"wall.layers[{i}].{k}" for k in req if layer.get(k) is None]

    if _get(cfg, "wall.throat_insert.present") and not _get(cfg, "wall.throat_insert.material"):
        missing.append("wall.throat_insert.material")

    src = _get(cfg, "geometry.source")
    if src == "csv":
        p = base_dir / (_get(cfg, "geometry.csv.path") or "")
        if not p.is_file():
            missing.append(f"geometry.csv.path (file not found: {p})")
        else:
            missing += _check_contour(p)
    elif src == "parametric":
        missing += [f"geometry.parametric.{k}" for k in PARAMETRIC_REQUIRED
                    if _get(cfg, f"geometry.parametric.{k}") is None]
    else:
        missing.append("geometry.source (must be 'csv' or 'parametric')")
    return missing


def _check_contour(p: Path) -> list[str]:
    with open(p) as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"x_m", "r_m"} <= set(rows[0]):
        return [f"contour CSV {p.name} needs header 'x_m,r_m'"]
    xs = [float(r["x_m"]) for r in rows]
    rs = [float(r["r_m"]) for r in rows]
    problems = []
    if any(b <= a for a, b in zip(xs, xs[1:])):
        problems.append("contour x_m must be strictly increasing")
    if min(rs) <= 0:
        problems.append("contour r_m must be positive")
    i_t = rs.index(min(rs))
    if i_t in (0, len(rs) - 1):
        problems.append("contour has no throat (minimum radius at an end)")
    return problems
