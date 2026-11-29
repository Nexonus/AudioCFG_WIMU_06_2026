from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from audiocfg.analysis.bootstrap import paired_ci
from audiocfg.generate.sweep import select_prompts
from audiocfg.nulls.variants import resolve_null, zero_null
from audiocfg.repro.config import Stage0Config
from audiocfg.repro.seeds import derive_seed

STATS = ("beta", "g_eff", "rho")


def stage0_items(cfg: Stage0Config) -> pd.DataFrame:
    prompts = select_prompts(pd.read_csv(cfg.prompts), cfg.prompts_per_domain, cfg.first_prompt)
    prompts = prompts[prompts["domain"] == cfg.domain]
    stream = f"eval_{cfg.seed_set}"
    rows = [
        {
            "prompt_id": r.prompt_id,
            "text": r.text,
            "sample": k,
            "seed": derive_seed(cfg.master_seed, stream, r.prompt_id, k),
        }
        for k in range(cfg.samples_per_prompt)
        for r in prompts.itertuples()
    ]
    return pd.DataFrame(rows)


def stats_frame(items: pd.DataFrame, g: float, sigmas, probe: dict, d_rms) -> pd.DataFrame:
    """Long table: one row per (clip, step, probe null)."""
    n, steps = len(items), len(sigmas)
    base = (
        items[["prompt_id", "sample", "seed"]].loc[items.index.repeat(steps)].reset_index(drop=True)
    )
    base = base.assign(
        guidance=g,
        step=np.tile(np.arange(1, steps + 1), n),
        sigma=np.tile(np.asarray(sigmas, dtype=np.float64), n),
        d_rms=np.asarray(d_rms, dtype=np.float64).reshape(-1),
    )
    parts = [
        base.assign(null=name, **{s: v[..., i].reshape(-1).numpy() for i, s in enumerate(STATS)})
        for name, v in probe.items()
    ]
    return pd.concat(parts, ignore_index=True)


def sigma_edges(cfg: Stage0Config) -> np.ndarray:
    lo, hi = cfg.sigma_range
    return np.geomspace(hi, lo, cfg.sigma_bins + 1)


def resolve_probes(cfg: Stage0Config, sao) -> dict:
    probes = {}
    for name, spec in cfg.probe_nulls.items():
        null = resolve_null(spec, sao)
        if null is None:
            raise ValueError(f"probe null {name!r} is the zero null itself")
        probes[name] = null.float()
    return probes


def loss_table(ids, edges, k: int, losses: dict) -> pd.DataFrame:
    bins = len(edges) - 1
    base = pd.DataFrame(
        {
            "id": np.repeat(np.asarray(ids, dtype=str), bins),
            "bin": np.tile(np.arange(1, bins + 1), len(ids)),
            "sigma_hi": np.tile(edges[:-1], len(ids)),
            "sigma_lo": np.tile(edges[1:], len(ids)),
        }
    )
    parts = [
        base.assign(null=name, loss=v.view(len(ids), bins, k).mean(2).reshape(-1).numpy())
        for name, v in losses.items()
    ]
    return pd.concat(parts, ignore_index=True)


def late_rule(table: pd.DataFrame, late_sigma: float, ref: str = "zero") -> dict:
    wide = table.pivot_table(index=["id", "bin", "sigma_hi"], columns="null", values="loss")
    late = wide[wide.index.get_level_values("sigma_hi") <= late_sigma]
    out = {"late_bins": sorted(set(late.index.get_level_values("bin")))}
    for null in (c for c in wide.columns if c != ref):
        diff = (late[null] - late[ref]).groupby(level="id").mean()
        out[null] = paired_ci(diff.to_numpy())
        out[null]["worse_than_zero"] = out[null]["lo"] > 0
    return out


def run_sigma_losses(sao, cfg: Stage0Config, cache: dict, out: Path):
    from audiocfg.train.objective import sigma_bin_draws
    from audiocfg.train.probe import eval_losses, null_states

    ids = [str(i) for i in cache["ids"]]
    edges = sigma_edges(cfg)
    shape = tuple(cache["latents"].shape[1:])
    t, noise = sigma_bin_draws(
        cfg.master_seed, "stage0_sigma", ids, edges, cfg.draws_per_bin, shape
    )
    nulls = {"zero": zero_null(sao.text_shape)} | resolve_probes(cfg, sao)
    losses = {}
    for name, null in nulls.items():
        losses[name] = eval_losses(
            sao,
            cache["latents"],
            cache["seconds_total"],
            t,
            noise,
            null_states(null),
            cfg.eval_batch,
        )
        print(f"losses {name}: mean {float(losses[name].mean()):.5f}", flush=True)
    table = loss_table(ids, edges, cfg.draws_per_bin, losses)
    path = out / "losses_sigma.csv"
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.7g")
    return path, late_rule(table, cfg.late_sigma)


def run_trajectory(sao, cfg: Stage0Config, out: Path, guidance=None) -> tuple[list[Path], dict]:
    items = stage0_items(cfg)
    probes = resolve_probes(cfg, sao)

    paths, check = [], {}
    for g in guidance or cfg.guidance:
        frames = []
        for start in range(0, len(items), cfg.batch_size):
            batch = items.iloc[start : start + cfg.batch_size]
            kw = dict(num_steps=cfg.steps, seconds=cfg.seconds, decode=False)
            res = sao.sample(list(batch.text), list(batch.seed), g, probe_nulls=probes, **kw)
            sigmas = sao.scheduler.sigmas[: cfg.steps].float().cpu().numpy()
            if not check:
                plain = sao.sample(list(batch.text), list(batch.seed), g, **kw)
                check = {
                    "latent_max_abs_diff_vs_plain": float(
                        (res.latents - plain.latents).abs().max()
                    ),
                    "latent_max_abs": float(plain.latents.abs().max()),
                }
                print("trajectory check:", check, flush=True)
            frames.append(stats_frame(batch, float(g), sigmas, res.probe, res.guidance_rms))
            print(f"g={g:g}: {start + len(batch)}/{len(items)}", flush=True)
        path = out / f"trajectory_g{g:g}.csv"
        pd.concat(frames, ignore_index=True).to_csv(
            path, index=False, lineterminator="\n", float_format="%.6g"
        )
        paths.append(path)
    return paths, check
