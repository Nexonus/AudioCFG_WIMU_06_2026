from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from audiocfg.generate.sweep import select_prompts
from audiocfg.nulls.variants import resolve_null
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


def run_trajectory(sao, cfg: Stage0Config, out: Path, guidance=None) -> tuple[list[Path], dict]:
    items = stage0_items(cfg)
    probes = {}
    for name, spec in cfg.probe_nulls.items():
        null = resolve_null(spec, sao)
        if null is None:
            raise ValueError(f"probe null {name!r} is the zero null itself")
        probes[name] = null.float()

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
