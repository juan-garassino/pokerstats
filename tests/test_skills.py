"""The skills exam."""
import numpy as np
import torch

from pokerStats.learn import skills
from pokerStats.learn.net import PokerNet

torch.set_num_threads(1)


def test_share_of_hands_beaten():
    np.testing.assert_allclose(skills.beaten(np.array([.1, .5, .5, .9]), np.array([1., 1, 1, 1])), [.125, .5, .5, .875])
    np.testing.assert_allclose(skills.beaten(np.array([.1, .5, .9]), np.array([0., 0, 1])), [0, 0, .5])


def test_a_network_that_always_calls_fails_the_right_skills():
    net = PokerNet(32, 1)
    with torch.no_grad():
        net.policy[-1].bias[1] = 12.0
    # Checked down to the river with 49 big blinds left behind a pot of two: a mistake there is expensive.
    spot = {"stacks": [5000, 5000], "deck": [0, 5, 10, 15, 20, 25, 30, 35, 40], "button": 0, "actions": [[1, 0]] * 6}
    found = skills.examine(net, spot)[0]
    rate = {name: s[1] / s[0] for name, s in found.items() if s[0] > 0}
    assert rate["bluffs with a weak hand"] < .01 and rate["catches bluffs with a medium hand"] > .99
    assert rate["gives up a weak hand against a bet"] < .01
    for name in ("gives up a weak hand against a bet", "bets a very strong hand (the rest is trapping)"):
        assert found[name][3] / found[name][0] > .2           # and it pays for that
    assert all(s[3] >= -.02 * s[0] for s in found.values())   # nobody beats balanced play by much


def test_picking_the_same_hands():
    w, right = np.ones(4), np.array([0., 0, 1, 1])
    assert skills.picking([(w, right, right)]) > .99 and skills.picking([(w, 1 - right, right)]) < -.99


def test_the_turn_counts_draws_apart():
    net = PokerNet(32, 1)
    with torch.no_grad():
        net.policy[-1].bias[1] = 12.0
    spot = {"stacks": [800, 800], "deck": [0, 5, 10, 15, 20, 24, 32, 39, 40], "button": 0, "actions": [[1, 0]] * 6}
    found = skills.examine(net, spot, street=2)[0]
    assert found["bets a draw"][0] > 0 and found["bets a draw"][1] < .01 * found["bets a draw"][0]
    assert found["bets a draw"][2] > 0 and "bets a draw" not in skills.examine(net, spot)[0]
