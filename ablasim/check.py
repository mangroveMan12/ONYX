"""Stage 0 gate: python -m ablasim.check engine.yaml"""
import sys
from pathlib import Path

from .config import load, missing_fields


def main(argv=None):
    argv = argv or sys.argv[1:]
    path = Path(argv[0] if argv else "engine.yaml")
    cfg = load(path)
    missing = missing_fields(cfg, path.parent)
    if missing:
        print(f"{path}: {len(missing)} item(s) still missing:")
        for m in missing:
            print(f"  - {m}")
        return 1
    print(f"{path}: complete. Stage 0 done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
