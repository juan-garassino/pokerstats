"""The exam for play before the flop."""
import numpy as np
import torch

from pokerStats.learn import preflop
from pokerStats.learn.net import PokerNet

torch.set_num_threads(1)


def player(**push):
    torch.manual_seed(0)
    net = PokerNet(32, 1).eval()
    with torch.no_grad():
        for action, by in push.items():
            net.policy[-1].bias[int(action[1:])] = by
    return net


def test_results_of_every_option_add_up():
    net, rng = player(_1=6.0), np.random.default_rng(0)
    found = preflop.spots(net, 3, 10_000, rng)
    scores = preflop.try_all(net, found, 3, 10_000, rng)
    assert (np.isnan(scores) == ~found["mask"]).all()
    fold = scores[found["mask"][:, 0], 0]
    assert ((fold <= 0) & (fold >= -100)).all() and np.isin(np.round(fold[fold > -1.01], 2), (0, -.5, -1)).all()
    assert np.nanmin(scores) >= -140 and np.nanmax(scores[:, 13]) > 1        # an all-in can win more than the blinds


def test_advice_finds_a_planted_mistake():
    rng = np.random.default_rng(0)
    n = 12_000
    x, mask = rng.standard_normal((n, 6)), np.ones((n, 14), dtype=bool)
    scores = 5 * rng.standard_normal((n, 1)) + 2 * rng.standard_normal((n, 14))       # shared and own luck
    scores[:, 5] += np.where(x[:, 0] > 0, 1.0, -1.0)
    policy = np.zeros((n, 14))
    policy[:, 1] = 1.0
    data = {"inner": x, "policy": policy, "mask": mask, "scores": scores, "raised": np.zeros(n, dtype=int),
            "hole": np.stack([rng.integers(52, size=n)] * 2, axis=1), "count": np.ones(n)}
    better, rare = preflop.left_behind(data)
    assert .3 < better.mean() < .5 and rare[better != 0].all()                      # 1 on the half where option 5 is right
    scores[:, 5] -= np.where(x[:, 0] > 0, 1.0, -1.0)
    assert abs(preflop.left_behind(data)[0].mean()) < .15                             # and none where there is nothing to find


def test_folding_everything_leaves_the_blinds_behind():
    net, rng, parts = player(_0=9.0), np.random.default_rng(1), []
    for _ in range(4):
        found = preflop.spots(net, 2, 10_000, rng)
        found["scores"] = preflop.try_all(net, found, 2, 10_000, rng)
        parts.append(found)
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("inner", "policy", "mask", "raised", "hole", "count", "scores")}
    better, _ = preflop.left_behind(data)
    assert 1.2 < better.mean() < 1.8                  # raising wins 1 on top of the half blind that folding loses
