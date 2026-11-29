"""Bootstrap CIs, matched-CLAP Pareto test, plots."""
from __future__ import annotations

import numpy as np
import pandas as pd


def paired_ci(diff, n_boot: int = 10000, seed: int = 0, level: float = 0.95) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, (1 + level) / 2])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(diff))}


def check_ci(obj, path: str = ""):
    """Raise if any CI in a table, or in a (nested) dict of CIs, has lo > hi."""
    if isinstance(obj, pd.DataFrame):
        bad = obj[obj["lo"] > obj["hi"]]
        if len(bad):
            raise ValueError(f"lo > hi in {path or 'table'}:\n{bad.to_string()}")
    elif isinstance(obj, dict):
        if {"lo", "hi"} <= obj.keys() and obj["lo"] > obj["hi"]:
            raise ValueError(f"lo > hi in {path or 'dict'}: {obj}")
        for k, v in obj.items():
            check_ci(v, f"{path}.{k}" if path else str(k))
    return obj
