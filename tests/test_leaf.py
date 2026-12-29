"""Flop search and the small network that values hands when the turn is dealt."""
import numpy as np
import pytest
import torch

import pokerengine
from pokerStats.learn import leaf
from pokerStats.learn.net import PokerNet, save
from pokerStats.learn.search import COMBOS, SearchAgent, match

torch.set_num_threads(1)


def calling_net():
    torch.manual_seed(0)
    net = PokerNet(64, 1)
    with torch.no_grad():
        net.policy[-1].bias[1] = 4.0
    return net


def flop_game(board, stack=10000):
    rest = [c for c in range(52) if c not in board]
    game = pokerengine.Game([stack] * 2, rest[:4] + board + rest[4:6], 0, 50, 100)
    game.raise_to(300)
    game.check_call()
    return game


def test_the_engine_computes_the_same_values_as_torch():
    net = leaf.LeafNet(16)
    torch.nn.init.normal_(net.layers[-1].weight, 0, 0.3)
    board, ranges = [50, 20, 3], np.random.default_rng(0).random((2, 1326)).astype(np.float32)
    ranges[:, np.isin(COMBOS, board).any(axis=1)] = 0
    # No bets allowed: the flop is checked through, so the root is worth exactly the leaf.
    game = flop_game(board)
    solver = pokerengine.Solver(game, ranges, bets=[], raises=[], max_raises=1, max_all_in=0.0, leaf=net.engine())
    solver.run(1)
    flop = pokerengine.Flop(board)
    ranges /= ranges.sum(axis=1, keepdims=True)
    x, faced = flop.inputs(ranges, min(game.stacks) / game.pot, 1)
    with torch.no_grad():
        value = net(torch.from_numpy(x)).numpy().reshape(2, -1)
    pairs = ranges[:, flop.hands] * faced
    value -= (pairs * value).sum() / pairs.sum()      # what one seat wins the other loses
    np.testing.assert_allclose(solver.values()[:, flop.hands] / game.pot, value, atol=2e-3)


def test_flop_search_plays_whole_hands():
    net, values = calling_net(), leaf.LeafNet(8).engine()
    with pytest.raises(ValueError):
        SearchAgent(net, 0, first_street=1)
    agents = [SearchAgent(net, seat, seed=seat, leaf=values, iterations=4) for seat in (0, 1)]
    deck = [50, 45, 0, 1, 20, 25, 30, 35, 40]
    for agent in agents:
        agent.new_hand([5000, 5000], deck, 0, 50, 100)
    game = agents[0].game
    streets = set()
    while not game.done:
        streets.add(game.street)
        move = ("call", 0) if game.street == 0 else agents[game.to_act].act()
        for agent in agents:
            agent.observe(*move)
    assert 1 in streets and all(a.searches > 0 and a.fallbacks == 0 and np.isfinite(a.ranges).all() for a in agents)


def test_collect_train_and_play(tmp_path):
    torch.manual_seed(0)
    net, rng = calling_net(), np.random.default_rng(0)
    spots = []
    while len(spots) < 6:
        one = leaf.spot(net, rng, rounds=3)
        spots += [one] if one else []
    data = tmp_path / "data"
    data.mkdir()
    np.savez(data / "a.npz", **{k: np.stack([s[k] for s in spots]) for k in spots[0]})
    out, model = str(tmp_path / "leaf.pt"), str(tmp_path / "net.pt")
    ours, odds = leaf.train(str(data), out, epochs=3, width=16)
    assert np.isfinite([ours, odds]).all()
    save(net, model)
    result = match(model, decks=10, workers=1, iterations=3, leaf=out, against_turn=True, log=False)
    assert result["hands"] == 20 and result["searches"] > 0
