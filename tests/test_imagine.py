"""Thinking ahead with imagined hands."""
import numpy as np
import torch

from pokerStats.learn import imagine
from pokerStats.learn.net import PokerNet
from pokerStats.learn.search import SearchAgent, combo, play

torch.set_num_threads(1)


def small():
    torch.manual_seed(0)
    return PokerNet(32, 1).eval()


def test_deals_follow_the_ranges_and_never_repeat_a_card():
    rng, ranges = np.random.default_rng(0), np.ones((4, 1326), dtype=np.float32)
    ranges[2] = 0
    ranges[2, [combo((0, 1)), combo((20, 21))]] = 1, 3
    decks = imagine.deal(ranges, 1, [50, 51], [5, 6, 7], 2000, rng)
    assert (decks[:, 2:4] == [50, 51]).all() and (decks[:, 8:11] == [5, 6, 7]).all()
    assert all(len(set(d)) == 13 for d in decks.tolist())
    aces = (decks[:, 4:6] == [20, 21]).all(axis=1).mean()
    assert .65 < aces < .82


def test_leaning_needs_evidence_and_keeps_to_legal_options():
    rng, mask, policy = np.random.default_rng(0), np.zeros(14, dtype=bool), np.zeros(14)
    mask[[0, 1, 5]] = True
    policy[[0, 1]] = .5
    scores = np.full((200, 14), np.nan)
    scores[:, mask] = rng.standard_normal((200, 3)) * .1
    scores[:, 5] += 2
    mix = imagine.lean(policy, mask, scores, 5.0, .05)
    assert mix[5] > .9 and mix[~mask].sum() == 0 and abs(mix.sum() - 1) < 1e-9      # an option it never tried is found
    scores[:, mask] = rng.standard_normal((200, 3)) * 20                              # nothing but noise
    mix = imagine.lean(policy, mask, scores, 50.0, .5)
    assert .3 < mix[0] < .7


def test_the_best_hand_does_not_fold_to_an_all_in():
    net, rng = small(), np.random.default_rng(0)
    mask = np.zeros(14, dtype=bool)
    mask[[0, 1]] = True
    policy = np.where(mask, .5, 0)
    wins = lambda hole: imagine.consider(net, policy, mask, np.ones((3, 1326), dtype=np.float32), 1, hole, [], [2000] * 3, 0,
                                         [(2, 2000)], 21.5, rng, worlds=100)[0][1]
    assert wins([51, 50]) > .95 and wins([0, 21]) < .3                                # two aces, then seven-deuce


def test_never_looks_at_other_hands_and_plays_whole_hands():
    def first(deck):
        agent = SearchAgent(small(), 0, seed=3, worlds=8)
        agent.new_hand([10_000] * 3, deck, 0, 50, 100)
        return agent.act()
    assert first([0, 5, 1, 2, 3, 4, 10, 11, 12, 13, 14]) == first([0, 5, 30, 31, 40, 41, 20, 21, 22, 23, 24])
    rng, net = np.random.default_rng(0), small()
    for _ in range(4):
        agents = [SearchAgent(net, k, seed=k, worlds=8, iterations=5) for k in range(4)]
        assert abs(play(agents, [int(c) for c in rng.permutation(52)[:13]], 0, 30, 100)) <= 90
