"""The river leak test."""
import numpy as np
import torch

import pokerengine
from pokerStats.learn import leaks
from pokerStats.learn.net import PokerNet

torch.set_num_threads(1)


def river():
    game = pokerengine.Game([2000, 2000], [0, 5, 10, 15, 20, 25, 30, 35, 40], 0, 50, 100)
    for _ in range(6):
        game.check_call()
    return game


def test_the_solvers_own_play_put_back_in_keeps_its_score():
    ranges = np.ones((2, 1326), dtype=np.float32)
    solved = pokerengine.Solver(river(), ranges)
    solved.run(150)
    copy, todo = pokerengine.Solver(river(), ranges), [()]
    before = copy.exploitability()
    while todo:
        path = todo.pop()
        found = solved.strategy(list(path))
        if found:
            copy.set_strategy(list(path), found[2])
            todo += [(*path, a) for a in found[1]]
    np.testing.assert_allclose(copy.exploitability(), solved.exploitability(), rtol=1e-3)
    assert copy.exploitability() < 0.1 * before


def test_a_network_that_always_calls_leaks_more_than_a_solved_one():
    net = PokerNet(32, 1)
    with torch.no_grad():
        net.policy[-1].bias[1] = 8.0
    spots, rng = [], np.random.default_rng(0)
    while len(spots) < 3:
        spot = leaks.play_to_river(net, rng, 2, 5000)
        spots += [spot] if spot else []
    first = [leaks.leak(net, s) for s in spots]
    assert min(first) > 0.2                                     # value bets are always paid
    assert first == [leaks.leak(net, s) for s in spots]         # and the score has no luck in it


def test_the_turn_test_fills_in_every_river_card():
    """A solved turn put back in, river cards included, keeps its score."""
    game, ranges = pokerengine.Game([600, 600], [0, 5, 10, 15, 20, 25, 30, 35, 40], 0, 50, 100), np.ones((2, 1326), dtype=np.float32)
    for _ in range(4):
        game.check_call()
    solved = pokerengine.Solver(game, ranges)
    solved.run(40)
    copy, todo = pokerengine.Solver(game, ranges), [()]
    while todo:
        path = list(todo.pop())
        found = solved.strategy(path)
        if found:
            copy.set_strategy(path, found[2])
            todo += [(*path, a) for a in found[1]]
        elif not any(k == 3 for k, _ in path):
            todo += [(*path, (3, c)) for c in range(52) if solved.strategy([*path, (3, c)])]
    np.testing.assert_allclose(copy.exploitability(), solved.exploitability(), rtol=1e-3)
