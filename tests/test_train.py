import math

import numpy as np
import pandas as pd
import pytest
import torch

from audiocfg.analysis.bootstrap import check_ci, paired_ci
from audiocfg.train.loop import lr_at, train_null
from audiocfg.train.objective import draws, noisy_and_target, sigma_bin_draws
from audiocfg.train.probe import eval_losses, null_states

SAO_SCHEDULER = dict(
    sigma_min=0.3,
    sigma_max=500,
    sigma_data=1.0,
    prediction_type="v_prediction",
    sigma_schedule="exponential",
    solver_order=2,
    solver_type="midpoint",
    final_sigmas_type="zero",
)


def test_objective_matches_diffusers_edm_preconditioning():
    from diffusers import CosineDPMSolverMultistepScheduler

    sched = CosineDPMSolverMultistepScheduler(**SAO_SCHEDULER)
    x0, eps = (
        torch.randn(3, 64, 16, dtype=torch.float64),
        torch.randn(3, 64, 16, dtype=torch.float64),
    )
    t = torch.tensor([0.2, 0.5, 0.95], dtype=torch.float64)
    x_t, v = noisy_and_target(x0, t, eps)
    for i in range(3):
        sigma = torch.tan(t[i] * math.pi / 2)
        x_edm = x0[i] + sigma * eps[i]
        assert torch.allclose(sched.precondition_inputs(x_edm, sigma), x_t[i])
        assert torch.allclose(sched.precondition_noise(sigma), t[i])
        assert torch.allclose(sched.precondition_outputs(x_edm, v[i], sigma), x0[i])


def test_draws_depend_only_on_item_id():
    t1, n1 = draws(2026, "val", ["a", "b"], 2, (4, 8))
    t2, n2 = draws(2026, "val", ["b"], 2, (4, 8))
    assert torch.equal(t1[1], t2[0]) and torch.equal(n1[1], n2[0])
    assert not torch.equal(n1[0, 0], n1[0, 1])
    assert ((t1 > 0) & (t1 < 1)).all()


def test_sigma_bin_draws_stay_in_their_bin():
    edges = np.geomspace(500, 0.3, 11)
    t, noise = sigma_bin_draws(2026, "s", ["a", "b"], edges, 3, (4, 8))
    assert t.shape == (2, 30) and noise.shape == (2, 30, 4, 8)
    sigma = torch.tan(t.double() * math.pi / 2).view(2, 10, 3)
    hi, lo = torch.tensor(edges[:-1])[None, :, None], torch.tensor(edges[1:])[None, :, None]
    assert ((sigma <= hi * 1.0001) & (sigma >= lo * 0.9999)).all()
    t_b, noise_b = sigma_bin_draws(2026, "s", ["b"], edges, 3, (4, 8))
    assert torch.equal(t[1], t_b[0]) and torch.equal(noise[1], noise_b[0])


def test_lr_schedule():
    assert lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert lr_at(100, 100, 1.0, 10) == pytest.approx(0.0)


def test_paired_ci():
    ci = paired_ci(np.full(50, 0.3) + np.random.default_rng(0).normal(0, 0.01, 50))
    assert ci["lo"] < 0.3 < ci["hi"] and ci["lo"] > 0.29


def test_check_ci():
    ok = {"a": {"mean": 1.0, "lo": 0.5, "hi": 1.5}, "b": {"c": {"lo": 0.0, "hi": 0.0}}}
    assert check_ci(ok) is ok
    flipped = {k: -v for k, v in ok["a"].items()}
    with pytest.raises(ValueError, match="b.c"):
        check_ci({"b": {"c": flipped}, "x": 1})
    with pytest.raises(ValueError):
        check_ci(pd.DataFrame([ok["a"], flipped]))


class _FakeTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = torch.nn.Linear(4, 4)
        self.frozen.requires_grad_(False)

    def enable_gradient_checkpointing(self):
        pass

    def disable_gradient_checkpointing(self):
        pass


class _FakeSAO:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.transformer = _FakeTransformer()

    def encode_timing(self, batch, start, end):
        return torch.zeros(batch, 2, 32), torch.zeros(batch, 1, 64)

    def v_prediction(self, x_t, t, enc, glob):
        return enc[:, 0, :].reshape(x_t.shape) + 0 * self.transformer.frozen.weight.sum()


class _ProbeSAO(_FakeSAO):
    text_shape = (5, 32)

    def encode_text(self, prompts):
        return torch.zeros(len(prompts), 5, 32)


def test_stage0_sigma_losses_and_late_rule(tmp_path):
    from audiocfg.generate.stage0 import run_sigma_losses
    from audiocfg.nulls.variants import save_null
    from audiocfg.repro.config import Stage0Config

    bad = torch.zeros(5, 32)
    bad[0] = 3.0
    cfg = Stage0Config(
        name="t",
        probe_nulls={"learned": str(save_null(tmp_path / "n.safetensors", bad)), "m": "t5:x"},
        draws_per_bin=2,
        eval_batch=7,
    )
    cache = {
        "ids": [f"tr{i}" for i in range(6)],
        "latents": torch.randn(6, 4, 8),
        "seconds_total": torch.full((6,), 30.0),
    }
    path, rule = run_sigma_losses(_ProbeSAO(), cfg, cache, tmp_path)
    table = pd.read_csv(path, dtype={"id": str})
    assert len(table) == 6 * 10 * 3 and set(table.null) == {"zero", "learned", "m"}
    assert rule["late_bins"] == [6, 7, 8, 9, 10]
    assert rule["learned"]["worse_than_zero"] and rule["learned"]["n"] == 6
    assert rule["m"]["mean"] == 0 and not rule["m"]["worse_than_zero"]
    check_ci(rule)


def test_train_null_only_moves_null_and_lowers_loss():
    sao = _FakeSAO()
    frozen_before = sao.transformer.frozen.weight.clone()
    latents = torch.ones(16, 4, 8)
    seconds = torch.full((16,), 30.0)
    init = torch.zeros(5, 32)
    t, noise = draws(1, "val", list(range(16)), 2, (4, 8))
    before = eval_losses(sao, latents, seconds, t, noise, null_states(init)).mean()
    null, hist = train_null(
        sao,
        latents,
        seconds,
        init,
        steps=200,
        batch_size=8,
        lr=0.05,
        master_seed=1,
        warmup=10,
        log=lambda row: None,
    )
    after = eval_losses(sao, latents, seconds, t, noise, null_states(null)).mean()
    assert after < before
    assert torch.equal(sao.transformer.frozen.weight, frozen_before)
    assert null.shape == init.shape and len(hist) == 200
    assert torch.count_nonzero(null[1:]) == 0


def _train(**kw):
    sao = _FakeSAO()
    args = dict(steps=5, batch_size=4, lr=0.05, master_seed=1, warmup=1, log=lambda row: None)
    return train_null(
        sao,
        torch.randn(8, 4, 8, generator=torch.Generator().manual_seed(0)),
        torch.full((8,), 30.0),
        torch.zeros(5, 32),
        **(args | kw),
    )


def test_train_null_t_range_default_matches_full_range_and_seed_matters():
    a, _ = _train()
    b, _ = _train(t_range=None)
    c, _ = _train(master_seed=2)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_train_null_t_range_limits_sampled_t(monkeypatch):
    import audiocfg.train.loop as loop

    seen = []
    real = loop.v_loss
    monkeypatch.setattr(
        loop, "v_loss", lambda sao, x0, t, *a: seen.append(t) or real(sao, x0, t, *a)
    )
    _train(t_range=(0.0006, 0.5))
    t = torch.cat(seen)
    assert t.min() >= 0.0006 and t.max() <= 0.5


def test_null_config_hash_unchanged_by_new_defaults():
    from audiocfg.repro.config import NullTrainConfig

    cfg = NullTrainConfig.from_yaml("configs/null_music_v1.yaml")
    assert cfg.config_hash() == "365cc08090c86483648b9e23c0bdbf689e6f89b3000dfa5235dc2ad453d81118"
    late = NullTrainConfig.from_yaml("configs/null_music_late.yaml")
    assert late.sigma_range == (0.3, 13.0) and late.config_hash() != cfg.config_hash()
