"""Named, versioned parameter sets under data/theta/ (WP7.4): `:theta save NAME` writes NAME.v1.json, then v2, ...;
`:theta load NAME` reads the newest, `NAME@2` a given version. The values are those of launcher.collect (substrate and
filter parameters, mirror); nothing here touches the physics of the sphere."""

import json
import re
from pathlib import Path

ROOT = Path("data/theta")


def _versions(name: str, root: Path) -> list[int]:
    return sorted(int(m.group(1)) for p in root.glob(f"{name}.v*.json") if (m := re.fullmatch(re.escape(name) + r"\.v(\d+)\.json", p.name)))


def save(name: str, values: dict, root: Path = ROOT) -> Path:
    if not re.fullmatch(r"[\w.+-]+", name):
        raise ValueError(f"bad theta name {name!r}")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.v{(_versions(name, root) or [0])[-1] + 1}.json"
    path.write_text(json.dumps(values, indent=1))
    return path


def load(spec: str, root: Path = ROOT) -> dict:
    name, _, ver = spec.partition("@")
    have = _versions(name, root)
    if not have:
        raise KeyError(f"no saved theta {name!r}; saved: {', '.join(names(root)) or 'none'}")
    v = int(ver) if ver else have[-1]
    if v not in have:
        raise KeyError(f"theta {name!r} has versions {have}")
    return json.loads((root / f"{name}.v{v}.json").read_text())


def names(root: Path = ROOT) -> list[str]:
    return sorted({p.name.rsplit(".v", 1)[0] for p in root.glob("*.v*.json")})
