from __future__ import annotations

import numpy as np
import pandas as pd

from audiocfg.analysis.bootstrap import paired_ci

CLIP = ["prompt_id", "sample"]


def strength(traj: pd.DataFrame) -> pd.Series:
    # ||v_c - v_null|| / ||v_c - v_zero||; Delta = beta d + r, ||r||/||d|| recovered from rho
    g, rho = traj["guidance"], traj["rho"]
    with np.errstate(divide="ignore", invalid="ignore"):
        side = traj["g_eff"] * rho / ((g - 1) * np.sqrt(1 - rho**2))
    return np.sqrt((1 - traj["beta"]) ** 2 + side**2)


def step_table(traj: pd.DataFrame) -> pd.DataFrame:
    """Per null and step: guidance-strength ratio (ratio of clip means, as in W6) and mean stats."""
    traj = traj.assign(strength=strength(traj))
    traj = traj[np.isfinite(traj["strength"])]
    weighted = traj.assign(num=traj["strength"] * traj["d_rms"])
    by = weighted.groupby(["null", "step"])
    out = by[["sigma", "beta", "g_eff", "rho"]].mean()
    out["strength"] = by["num"].sum() / by["d_rms"].sum()
    return out.reset_index()


def w6_steps(clips: pd.DataFrame, g: float, domain="music", ref="zero", cand="learned"):
    sel = clips[(clips["domain"] == domain) & (clips["guidance"] == g)]
    rms = {
        n: np.stack(sel[sel["null"] == n]["guidance_rms"].to_numpy()).mean(0) for n in (ref, cand)
    }
    ratio = rms[cand] / rms[ref]
    return pd.DataFrame(
        {"null": "w6_" + cand, "step": np.arange(1, len(ratio) + 1), "strength": ratio}
    )


def block_table(steps: pd.DataFrame, size: int = 5) -> pd.DataFrame:
    b = steps.assign(block=(steps["step"] - 1) // size)
    out = b.groupby(["null", "block"]).mean(numeric_only=True).drop(columns="step").reset_index()
    out.insert(1, "steps", [f"{size * k + 1}-{size * (k + 1)}" for k in out["block"]])
    return out.drop(columns="block")


def late_summary(traj: pd.DataFrame, late_sigma: float) -> dict:
    late = traj[traj["sigma"] < late_sigma].assign(strength=strength)
    out = {"late_sigma": late_sigma, "late_steps": sorted(int(s) for s in late["step"].unique())}
    for null, d in late.groupby("null"):
        clip = d.groupby(CLIP)[["beta", "g_eff", "rho"]].mean()
        prompt = clip.groupby(level="prompt_id").mean()
        ok = d[np.isfinite(d["strength"])]
        out[null] = {
            "g_eff": paired_ci(prompt["g_eff"].to_numpy()),
            "rho": paired_ci(prompt["rho"].to_numpy()),
            "clips_beta_negative": int((clip["beta"] < 0).sum()),
            "clips": len(clip),
            "prompts": len(prompt),
            "strength": float((ok["strength"] * ok["d_rms"]).sum() / ok["d_rms"].sum()),
            "rows_dropped": int(len(d) - len(ok)),
        }
    return out


def loss_bins(losses: pd.DataFrame, ref: str = "zero") -> pd.DataFrame:
    wide = losses.pivot_table(index=["bin", "sigma_hi", "sigma_lo"], columns="null", values="loss")
    for null in [c for c in wide.columns if c != ref]:
        wide[f"{null}_vs_{ref}_pct"] = 100 * (wide[null] - wide[ref]) / wide[ref]
    return wide.reset_index()


def plot(blocks: pd.DataFrame, steps: pd.DataFrame, bins: pd.DataFrame, g: float, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"learned": "N*", "t5_music": "M", "w6_learned": "W6 (prototyp)"}
    color = {"learned": "C0", "t5_music": "C1", "w6_learned": "grey"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for null, d in blocks.groupby("null"):
        style = dict(linestyle="--") if null.startswith("w6") else dict(marker="o")
        ax[0].plot(d["steps"], d["strength"], color=color.get(null), label=names.get(null), **style)
    ax[0].axhline(1, color="black", lw=0.8)
    ax[0].set(title=f"Siła guidance null / zera (g = {g:g})", xlabel="kroki", ylabel="stosunek")
    ax[0].tick_params(axis="x", rotation=45)
    rho_ax = ax[1].twinx()
    for null, d in steps.dropna(subset=["rho"]).groupby("null"):
        c, name = color.get(null), names.get(null, null)
        ax[1].plot(d["step"], d["g_eff"], color=c, label=f"g_eff {name}")
        rho_ax.plot(d["step"], d["rho"], color=c, linestyle=":", label=f"ρ {name}")
    ax[1].axhline(g, color="black", lw=0.8)
    ax[1].set(title="g_eff (linia ciągła) i ρ (kropki)", xlabel="krok", ylabel="g_eff")
    rho_ax.set(ylim=(0, 1), ylabel="ρ")
    rho_ax.legend(fontsize=8, loc="lower right")
    for col in [c for c in bins.columns if c.endswith("_pct")]:
        null = col.split("_vs_")[0]
        ax[2].plot(bins["bin"], bins[col], marker="o", color=color.get(null), label=names.get(null))
    ax[2].axhline(0, color="black", lw=0.8)
    ax[2].set(
        title="Strata null wobec zer", xlabel="przedział σ (1 = σ 500, 10 = σ 0,3)", ylabel="%"
    )
    for a, loc in zip(ax, ("upper left", "upper left", "lower right"), strict=True):
        a.legend(fontsize=8, loc=loc)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
