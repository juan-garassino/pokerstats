import numpy as np
import torch

import pokerengine
from pokerStats.learn.actions import CALL, legal_bands, to_engine
from pokerStats.learn.agent import NetAgent
from pokerStats.learn.net import PokerNet
from pokerStats.learn.search import COMBOS, SearchAgent, band_of, combo, match, play, range_policy
from pokerStats.learn.selfplay import Config, Trainer, choose

torch.set_num_threads(1)


def calling_net():
    """An untrained network that mostly calls, so hands reach the river."""
    torch.manual_seed(0)
    net = PokerNet(64, 1)
    with torch.no_grad():
        net.policy[-1].bias[CALL] = 4.0
    return net


def test_combo_order_matches_the_solver():
    assert len(COMBOS) == 1326 and all(combo(c) == k for k, c in enumerate(COMBOS))
    game = pokerengine.Game([10000, 10000], [0, 1, 2, 3, 40, 29, 18, 7, 38], 0, 50, 100)
    while game.street < 3:
        game.check_call()
    solver = pokerengine.Solver(game, np.ones((2, 1326), dtype=np.float32))
    solver.run(5)
    _, actions, probs = solver.strategy([])
    blocked = np.isin(COMBOS, game.board).any(axis=1)
    np.testing.assert_allclose(probs.sum(axis=0), np.where(blocked, 0, 1), atol=1e-4)


def test_every_amount_maps_back_to_the_band_it_came_from():
    env, rng = pokerengine.BatchEnv(1, 2, stack=10000, sb=50, bb=100, seed=3), np.random.default_rng(3)
    for _ in range(300):
        obs = env.encode()
        mask, lo, hi = legal_bands(obs)
        for action in np.nonzero(mask[0])[0]:
            kind, amount = to_engine(np.array([action]), obs, lo, hi, rng)
            assert band_of(int(kind[0]), int(amount[0]), obs, hi) == action
        action = rng.choice(np.nonzero(mask[0])[0], size=1)
        env.step(*to_engine(action, obs, lo, hi, rng), auto_reset=True)


def test_range_policy_equals_the_network_on_the_real_hand():
    trainer = Trainer(Config(players=2, tables=64, steps=8, device="cpu"))
    trainer.train(updates=3)
    net = trainer.net.eval()
    env = pokerengine.BatchEnv(1, 2, stack=10000, sb=50, bb=100, seed=5)
    obs = env.encode()
    mask, _, _ = legal_bands(obs)
    table = range_policy(net, obs, mask)
    action, logp, _ = choose(net, obs, mask, np.array([0]), "cpu", with_value=False)
    assert abs(np.log(table[combo(obs["hole"][0]), action[0]]) - logp[0]) < 1e-4


def test_search_never_uses_the_opponents_cards_and_plays_whole_hands():
    net, rng = calling_net(), np.random.default_rng(0)
    solved = 0
    for hand in range(8):
        deck = [int(c) for c in rng.permutation(52)[:11]]
        swapped = deck[:2] + deck[9:11] + deck[4:9]
        # The first decision is the same whatever the opponent holds.
        ranges = []
        for cards in (deck[:9], swapped):
            agents = [SearchAgent(net, 0, seed=hand, first_street=3, iterations=10), NetAgent(net, 1, seed=hand)]
            result = play(agents, cards, hand % 2, 50, 100)
            assert -50 <= result <= 50 and np.isfinite(agents[0].ranges).all() and agents[0].fallbacks == 0
            solved += agents[0].searches
            for agent in agents[:1]:
                agent.new_hand([5000, 5000], cards, hand % 2, 50, 100)
                for _ in range(6):
                    agent.observe("call", 0)
                actions, probs = agent.solve()
                ranges.append(probs)
        np.testing.assert_array_equal(*ranges)
    assert solved > 0


def test_small_match_runs(tmp_path):
    from pokerStats.learn.net import save
    path = str(tmp_path / "net.pt")
    save(calling_net(), path)
    result = match(path, decks=20, workers=2, iterations=10, first_street=3, log=False)
    assert result["hands"] == 40 and result["searches"] > 0


def test_replaying_a_hand_street_by_street_gives_the_same_ranges():
    """Slumbot reveals the board as it goes, so each decision replays the hand."""
    net = calling_net()
    full = [50, 45, 0, 1, 20, 25, 30, 35, 40]
    placeholder = full[:8] + [41]
    moves = [("call", 0)] * 4                       # preflop and flop checked through
    whole, replayed = (SearchAgent(net, 0, seed=1, iterations=6) for _ in range(2))
    whole.new_hand([5000, 5000], full, 1, 50, 100)
    replayed.new_hand([5000, 5000], placeholder, 1, 50, 100)
    for agent in (whole, replayed):
        for move in moves:
            agent.observe(*move)
        agent.solve()
    whole.observe("call", 0)
    whole.observe("call", 0)
    replayed.new_hand([5000, 5000], full, 1, 50, 100, same_hand=True)
    for move in moves + [("call", 0)] * 2:
        replayed.observe(*move)
    np.testing.assert_allclose(whole.ranges, replayed.ranges)
    assert whole.game.street == 3 and replayed.searches == 1 and replayed.fallbacks == 0


def test_search_works_at_bigger_tables_once_two_players_are_left():
    net, rng = calling_net(), np.random.default_rng(2)
    solved = 0
    for hand in range(4):
        deck = [int(c) for c in rng.permutation(52)[:2 * 4 + 5]]
        agents = [SearchAgent(net, k, seed=[hand, k], first_street=3, iterations=5) for k in range(4)]
        for agent in agents:
            agent.new_hand([5000] * 4, deck, hand % 4, 50, 100)
        game = agents[0].game
        start = game.street
        while not game.done:
            if game.street == 0:       # two players fold before the flop
                kind = "fold" if game.can_fold and sum(game.folded) < 2 else "call"
                move = (kind, 0)
            else:
                start = game.street
                assert all(a.thinks == (start >= 3) for a in agents)
                move = agents[game.to_act].act()
            for agent in agents:
                agent.observe(*move)
        solved += sum(a.searches for a in agents)
        assert all(a.fallbacks == 0 and np.isfinite(a.ranges).all() for a in agents)
    assert solved > 0


def test_a_small_match_at_a_bigger_table_runs(tmp_path):
    from pokerStats.learn.net import save
    path = str(tmp_path / "net.pt")
    save(calling_net(), path)
    result = match(path, decks=10, workers=1, iterations=5, first_street=3, players=4, log=False)
    assert result["hands"] == 40 and np.isfinite(result["rate"])
