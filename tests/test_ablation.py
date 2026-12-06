import numpy as np
import pandas as pd

from audiocfg.analysis.ablation import matched_clap, paired_vs_ref, summary


def fake_scores(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(12):
        for k in range(3):
            noise = rng.normal(0, 0.01)
            for g in (1, 2, 3, 4.5, 7):
                clap = 0.1 + 0.02 * np.log(g) + noise
                rows.append(("Z", p, k, g, clap, 5 + 0.2 * g))
            for g in (3, 4.5):
                clap = 0.1 + 0.02 * np.log(g) + noise
                rows.append(("S", p, k, g, clap, 5 + 0.2 * g + 0.5))
    df = pd.DataFrame(rows, columns=["null", "prompt_id", "sample", "guidance", "clap", "PQ"])
    return df.assign(clip=range(len(df)), peak=0.5, clipped_frac=0.0, CE=df.PQ)


def test_paired_and_matched_recover_a_constant_shift():
    scores = fake_scores()
    s = summary(scores)
    assert s.query("null == 'S'").clips.tolist() == [36, 36]
    paired = paired_vs_ref(scores, metrics=("clap", "PQ"))
    pq = paired[paired.metric == "PQ"]
    assert np.allclose(pq["mean"], 0.5) and (pq.n_prompts == 12).all() and (pq.pairs == 36).all()
    assert np.allclose(paired[paired.metric == "clap"]["mean"], 0, atol=1e-12)
    matched = matched_clap(scores, metrics=("PQ",), n_boot=50)
    assert np.allclose(matched.g_star_ref, [3, 4.5]) and np.allclose(matched.delta, 0.5)
    assert (matched.lo <= matched.delta).all() and (matched.delta <= matched.hi).all()


def test_paired_skips_missing_pairs():
    scores = fake_scores()
    drop = (scores.null == "Z") & (scores.prompt_id < 6)
    paired = paired_vs_ref(scores[~drop], metrics=("PQ",))
    assert (paired.n_prompts == 6).all() and (paired.pairs == 18).all()
