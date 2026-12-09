"""Đọc config YAML có kế thừa (`_base_`) và ghi đè từ dòng lệnh (`key.sub=value`)."""
import copy
from pathlib import Path

import yaml


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("_base_", None)
    return _merge(_load(path.parent / base), cfg) if base else cfg


def load_config(path, overrides=()) -> dict:
    cfg = _load(Path(path))
    for ov in overrides:
        key, val = ov.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return cfg
