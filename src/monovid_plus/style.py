"""Style packs: YAML files with `extends` support, dotted get(), colour parsing."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

BUILTIN_DIR = Path(__file__).parent / "styles"
_NAMED = {"white": (255, 255, 255), "black": (0, 0, 0), "red": (225, 29, 72), "yellow": (255, 216, 77),
          "green": (11, 59, 46), "gray": (128, 128, 128), "grey": (128, 128, 128), "none": None}


def color(v, default=(255, 255, 255, 255)) -> Tuple[int, int, int, int]:
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        v = tuple(int(x) for x in v)
        return v if len(v) == 4 else (*v, 255)
    s = str(v).strip().lower()
    if s in _NAMED and _NAMED[s] is not None:
        return (*_NAMED[s], 255)
    s = s.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) == 6:
        s += "ff"
    if len(s) != 8:
        raise ValueError(f"bad colour {v!r}")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4, 6))  # type: ignore


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


class Style:
    def __init__(self, data: Dict[str, Any], base_dir: Path = Path(".")):
        self.data, self.base_dir = data, Path(base_dir)

    @property
    def name(self) -> str:
        return self.data.get("name", "unnamed")

    def get(self, path: str, default=None):
        cur: Any = self.data
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return default if cur is None else cur

    def color(self, path: str, default="#ffffff"):
        return color(self.get(path, default))

    def size(self) -> Tuple[int, int]:
        w, h = (int(x) for x in str(self.get("size", "1920x1080")).lower().split("x"))
        return w - w % 2, h - h % 2

    def file(self, name: str) -> Path:
        """Resolve an asset path relative to the pack, then cwd."""
        p = Path(name)
        for cand in (p, self.base_dir / p, Path.cwd() / p):
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"asset {name!r} not found (looked next to the style pack and in cwd)")

    def font_dirs(self) -> List[str]:
        return [str(self.base_dir), str(self.base_dir / "fonts")]


def list_styles() -> List[str]:
    return sorted(p.stem for p in BUILTIN_DIR.glob("*.yaml"))


def load_style(name_or_path: str, overrides: Dict[str, Any] | None = None, _depth: int = 0) -> Style:
    if _depth > 8:
        raise ValueError("style `extends` chain too deep")
    p = Path(name_or_path)
    if not p.suffix:
        p = BUILTIN_DIR / f"{name_or_path}.yaml"
        if not p.exists() and Path(f"{name_or_path}.yaml").exists():
            p = Path(f"{name_or_path}.yaml")
    if not p.exists():
        raise FileNotFoundError(f"style {name_or_path!r} not found; built-in: {', '.join(list_styles())}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if "extends" in data:
        parent = load_style(data.pop("extends"), _depth=_depth + 1)
        data = _merge(parent.data, data)
    if overrides:
        data = _merge(data, overrides)
    data.setdefault("name", p.stem)
    return Style(data, p.parent)
