from types import SimpleNamespace

import pytest
import torch
from test_train import SAO_SCHEDULER

from audiocfg.models.sao import (
    StableAudio,
    build_uncond,
    combine_cfg,
    guidance_rms,
    null_projection,
)
from audiocfg.nulls.variants import load_null, resolve_null, save_null


def test_build_uncond_zero_timing_slots():
    null = torch.randn(128, 768)
    out = build_uncond(null, batch_size=3)
    assert out.shape == (3, 130, 768)
    assert torch.equal(out[:, :128], null.expand(3, -1, -1))
    assert torch.count_nonzero(out[:, 128:]) == 0


def test_build_uncond_per_sample_null_and_batch_check():
    nulls = torch.randn(2, 128, 768)
    assert torch.equal(build_uncond(nulls, 2)[1, :128], nulls[1])
    with pytest.raises(ValueError):
        build_uncond(nulls, 3)


def test_combine_cfg_matches_pipeline_formula_per_sample():
    uncond, cond = torch.randn(3, 64, 10), torch.randn(3, 64, 10)
    scale = torch.tensor([1.0, 3.0, 7.0])
    out = combine_cfg(uncond, cond, scale)
    assert torch.equal(out[0], cond[0])
    for i, g in enumerate(scale.tolist()[1:], start=1):
        assert torch.equal(out[i], uncond[i] + g * (cond[i] - uncond[i]))


def test_guidance_rms():
    uncond = torch.zeros(2, 4, 5)
    cond = torch.ones(2, 4, 5) * torch.tensor([1.0, 2.0]).view(2, 1, 1)
    assert torch.allclose(guidance_rms(uncond, cond), torch.tensor([1.0, 2.0]))


def test_null_projection_splits_along_and_sideways():
    d = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    r = torch.tensor([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]])
    beta = torch.tensor([0.5, -1.0])
    uncond = torch.randn(2, 3)
    scale = torch.tensor([7.0, 3.0])
    out = null_projection(uncond, uncond + d, uncond + beta[:, None] * d + r, scale)
    g_eff = scale - (scale - 1) * beta
    rho0 = 6 * 3 / torch.sqrt((g_eff[0] * 1) ** 2 + (6 * 3) ** 2)
    assert torch.allclose(
        out, torch.stack([beta, g_eff, torch.stack([rho0, torch.tensor(0.0)])], 1)
    )
    guided = uncond + beta[:, None] * d + r + scale[:, None] * (d - beta[:, None] * d - r)
    assert torch.allclose(guided - uncond, g_eff[:, None] * d + (1 - scale[:, None]) * r)


class _ToySAO(StableAudio):
    dtype = torch.float32
    sample_rate = 44100
    text_shape = (128, 8)

    def __init__(self):
        from diffusers import CosineDPMSolverMultistepScheduler

        sched = CosineDPMSolverMultistepScheduler(**SAO_SCHEDULER)
        super().__init__(
            SimpleNamespace(
                transformer=None, vae=None, scheduler=sched, _execution_device=torch.device("cpu")
            )
        )

    def conditioning(self, prompts, seconds_start, seconds_end):
        text = torch.stack(
            [torch.randn(130, 8, generator=torch.Generator().manual_seed(len(p))) for p in prompts]
        )
        return text, torch.zeros(len(prompts), 1, 8)

    def initial_noise(self, generators):
        return torch.stack([torch.randn(4, 6, generator=g) for g in generators])

    def rotary(self, latent_len, global_len):
        return None

    def encode_text(self, prompts):
        return torch.randn(len(prompts), 128, 8, generator=torch.Generator().manual_seed(7))

    def predict(self, latents, t, encoder_states, global_states, rotary):
        return torch.tanh(
            latents * encoder_states.mean((1, 2))[:, None, None] + encoder_states[:, :4, :6]
        )


def test_probe_nulls_leave_trajectory_unchanged():
    sao, zeros = _ToySAO(), torch.zeros(128, 8)
    args = (["a", "bbb"], [1, 2], [7.0, 3.0])
    plain = sao.sample(*args, null_text=zeros, num_steps=6, decode=False)
    probed = sao.sample(
        *args,
        null_text=zeros,
        num_steps=6,
        decode=False,
        probe_nulls={"same": zeros, "other": torch.randn(128, 8)},
    )
    assert plain.probe is None
    assert torch.equal(plain.latents, probed.latents)
    assert torch.equal(plain.guidance_rms, probed.guidance_rms)
    assert probed.probe["other"].shape == (2, 6, 3)
    same = probed.probe["same"]
    assert torch.allclose(same[..., 0], torch.zeros(2, 6))
    assert torch.allclose(same[..., 1], torch.tensor([7.0, 3.0])[:, None].expand(2, 6))
    with pytest.raises(ValueError):
        sao.sample(
            *args[:2], 1.0, null_text=zeros, num_steps=2, decode=False, probe_nulls={"x": zeros}
        )


def test_stage0_trajectory_table(tmp_path):
    import pandas as pd

    from audiocfg.generate.stage0 import run_trajectory
    from audiocfg.repro.config import Stage0Config

    rows = [
        {"prompt_id": f"{d}_{i}", "domain": d, "rank": i, "text": f"{d} {'x' * i}"}
        for d in ("music", "sfx")
        for i in range(4)
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "p.csv", index=False)
    null = save_null(tmp_path / "n.safetensors", torch.randn(128, 8))
    cfg = Stage0Config(
        name="t",
        prompts=tmp_path / "p.csv",
        prompts_per_domain=3,
        guidance=(7, 3),
        probe_nulls={"learned": str(null), "m": "t5:music"},
        steps=5,
        batch_size=2,
    )
    paths, check = run_trajectory(_ToySAO(), cfg, tmp_path, guidance=[7])
    assert [p.name for p in paths] == ["trajectory_g7.csv"]
    assert check["latent_max_abs_diff_vs_plain"] == 0
    t = pd.read_csv(paths[0])
    assert len(t) == 3 * 2 * 5 * 2 and set(t.null) == {"learned", "m"}
    assert set(t.prompt_id) == {"music_0", "music_1", "music_2"}
    assert (
        t.groupby(["prompt_id", "sample", "null"])
        .step.apply(list)
        .map(lambda s: s == [1, 2, 3, 4, 5])
        .all()
    )
    assert (t.sigma.diff()[t.step > 1] < 0).all()
    assert ((t.rho >= 0) & (t.rho <= 1)).all()
    assert (t.g_eff - (7 - 6 * t.beta)).abs().max() < 1e-4


def test_null_roundtrip_and_resolve(tmp_path):
    null = torch.randn(128, 768)
    path = save_null(tmp_path / "n.safetensors", null, {"init": "zero"})
    assert torch.equal(load_null(path), null)
    assert torch.equal(resolve_null(str(path)), null)
    assert resolve_null("zero") is None
    with pytest.raises(ValueError):
        resolve_null("nope")


@pytest.mark.gpu
def test_zero_null_equals_stock_pipeline():
    from audiocfg.models.sao import StableAudio

    sao = StableAudio.load()
    prompt, seed, steps, g, seconds = "rain on a tin roof", 1234, 8, 7.0, 5.0

    gen = torch.Generator("cpu").manual_seed(seed)
    stock = sao.pipe(
        prompt,
        num_inference_steps=steps,
        guidance_scale=g,
        audio_end_in_s=seconds,
        generator=[gen],
        output_type="latent",
    ).audios
    ours = sao.sample([prompt], [seed], g, null_text=None, num_steps=steps, seconds=seconds)
    zeros = sao.sample(
        [prompt], [seed], g, null_text=torch.zeros(sao.text_shape), num_steps=steps, seconds=seconds
    )
    again = sao.sample([prompt], [seed], g, null_text=None, num_steps=steps, seconds=seconds)
    assert torch.equal(ours.latents, stock)
    assert torch.equal(zeros.latents, stock)
    assert torch.equal(again.latents, ours.latents)
    assert ours.guidance_rms.shape == (1, steps)
