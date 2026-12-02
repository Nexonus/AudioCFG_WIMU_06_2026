from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from audiocfg.analysis.bootstrap import paired_ci

SETS = {"null_tracks": "A", "null_tracks_B": "B", "null_tracks_C": "C"}
PROBE = re.compile(r"^(?P<variant>[NL])_(?P<set>[A-C])_s(?P<seed>\d+)$")


def run_info(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    report = json.loads((run_dir / "report.json").read_text())
    cfg = manifest["config"]
    seed = report.get("train_seed", cfg.get("train_seed") or cfg["master_seed"])
    p0 = report["p0_learned_zero"]
    return {
        "run": run_dir.name,
        "variant": "L" if cfg.get("sigma_range") else "N",
        "set": SETS[Path(cfg["null_tracks"]).stem],
        "seed": int(seed),
        "p0": p0["mean"],
        "p0_lo": p0["lo"],
        "p0_hi": p0["hi"],
        "n_val": p0["n"],
        "loss_zero": report["val_mean_loss"]["zero"],
        "loss_learned": report["val_mean_loss"]["learned_zero"],
        "commit": manifest["git"]["commit"][:8],
        "null": str(next(run_dir.glob("*_learned_zero.safetensors"))),
    }


def load_runs(dirs) -> pd.DataFrame:
    runs = pd.DataFrame([run_info(Path(d)) for d in dirs])
    runs.insert(0, "label", runs["variant"] + "_" + runs["set"] + "_s" + runs["seed"].astype(str))
    if runs["label"].duplicated().any():
        raise ValueError(f"duplicate runs: {runs.label[runs.label.duplicated()].tolist()}")
    return runs.sort_values(["variant", "set", "seed"]).reset_index(drop=True)


def spread(runs: pd.DataFrame, col: str = "p0") -> pd.DataFrame:
    """Mean, SD and range over seeds within each set, plus over set means ('all')."""
    rows = []
    for variant, v in runs.groupby("variant"):
        for s, d in v.groupby("set"):
            rows.append({"variant": variant, "set": s, "level": "seeds", **_stats(d[col])})
        if v["set"].nunique() > 1:
            set_means = v.groupby("set")[col].mean()
            rows.append({"variant": variant, "set": "all", "level": "sets", **_stats(set_means)})
    return pd.DataFrame(rows)


def _stats(x: pd.Series) -> dict:
    return {
        "n": len(x),
        "mean": x.mean(),
        "sd": x.std(ddof=1) if len(x) > 1 else np.nan,
        "min": x.min(),
        "max": x.max(),
    }


def pooled_gain(runs: pd.DataFrame, dirs) -> dict:
    """Per variant: gain averaged over runs per val track, CI by bootstrap over tracks."""
    per_run = {}
    for d in map(Path, dirs):
        v = pd.read_csv(d / "val_losses.csv", dtype={"id": str}).set_index("id")
        per_run[d.name] = v["zero"] - v["learned_zero"]
    gains = pd.DataFrame(per_run)
    out = {}
    for variant, v in runs.groupby("variant"):
        out[variant] = paired_ci(gains[v["run"]].mean(axis=1).to_numpy()) | {"runs": len(v)}
    return out


def cosine_matrix(runs: pd.DataFrame) -> pd.DataFrame:
    from audiocfg.nulls.variants import load_null

    flat = np.stack([load_null(p).float().reshape(-1).numpy() for p in runs["null"]])
    unit = flat / np.linalg.norm(flat, axis=1, keepdims=True)
    return pd.DataFrame(unit @ unit.T, index=runs["label"], columns=runs["label"])


def cosine_summary(cos: pd.DataFrame) -> pd.DataFrame:
    """Mean cosine for pair types: same set other seed, other set, full vs late."""
    labels = [PROBE.match(lbl).groupdict() for lbl in cos.index]
    rows = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            if a["variant"] != b["variant"]:
                kind = (
                    "N_vs_L" if a["seed"] == b["seed"] and a["set"] == b["set"] else "N_vs_L_other"
                )
            elif a["set"] == b["set"]:
                kind = f"{a['variant']}_same_set"
            else:
                kind = f"{a['variant']}_other_set"
            rows.append({"pair": kind, "cosine": cos.iat[i, j]})
    pairs = pd.DataFrame(rows, columns=["pair", "cosine"])
    return pairs.groupby("pair")["cosine"].agg(["count", "mean", "min", "max"]).reset_index()


def probe_spread(table: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    """Stage 0 tables with replica probes (N_A_s2026...): mean and SD over runs per variant."""
    parts = table["null"].str.extract(PROBE)
    rep = table.join(parts).dropna(subset=["variant"])
    agg = rep.groupby(["variant", *by])[value].agg(["count", "mean", "std", "min", "max"])
    return agg.reset_index()


def plot(runs: pd.DataFrame, cos: pd.DataFrame, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"A": "C0", "B": "C1", "C": "C2"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(runs))
    for i, r in runs.iterrows():
        ax[0].errorbar(
            x[i],
            r["p0"],
            yerr=[[r["p0"] - r["p0_lo"]], [r["p0_hi"] - r["p0"]]],
            fmt="o" if r["variant"] == "N" else "s",
            color=colors[r["set"]],
            capsize=3,
        )
    ax[0].axhline(0, color="black", lw=0.8)
    ax[0].set_xticks(x, runs["label"], rotation=45, ha="right")
    ax[0].set(title="Zysk straty na walidacji (zera − null), 95% CI", ylabel="Δ strata")
    im = ax[1].imshow(cos.to_numpy(), vmin=0, vmax=1, cmap="viridis")
    ax[1].set_xticks(range(len(cos)), cos.columns, rotation=90)
    ax[1].set_yticks(range(len(cos)), cos.index)
    ax[1].set_title("Kosinus między nullami")
    fig.colorbar(im, ax=ax[1])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
