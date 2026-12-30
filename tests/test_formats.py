"""Antes, prize money, remembering players, and training on all of them at once."""
import numpy as np
import pytest
import torch

import pokerengine
from pokerStats.learn.actions import legal_bands, to_engine
from pokerStats.learn.agent import NetAgent
from pokerStats.learn.evaluate import versus_simple
from pokerStats.learn.net import PokerNet, SEAT_DIM, SEAT_F, add_format_inputs, to_tensors
from pokerStats.learn.selfplay import Config, Trainer
from pokerStats.learn.tournament import play

torch.set_num_threads(1)


def play_out(env, choose, steps, seed=0):
    rng, payoffs = np.random.default_rng(seed), []
    for _ in range(steps):
        obs = env.encode()
        payoffs.append(obs["final_payoff"][obs["finished"]])
        mask, lo, hi = legal_bands(obs)
        env.step(*to_engine(choose(obs, mask, rng), obs, lo, hi, rng), auto_reset=True)
    return np.concatenate(payoffs)


def anything(obs, mask, rng):
    return (rng.random((len(mask), 1)) > (mask / mask.sum(axis=1, keepdims=True)).cumsum(axis=1)).sum(axis=1)


def test_prize_money_adds_up_and_winner_takes_all_equals_chips():
    env = pokerengine.BatchEnv(64, 5, sb=50, bb=100, stack_range=(500, 30000), ev_samples=8, ante_share=0.5, prize_share=1.0)
    payoffs = play_out(env, anything, 150)
    assert len(payoffs) > 300 and np.abs(payoffs.sum(axis=1)).max() < 0.05
    results = []
    for prizes in (np.zeros((64, 9)), np.eye(9)[[0] * 64]):
        env = pokerengine.BatchEnv(64, 3, sb=50, bb=100, seed=4, ev_samples=0)
        env.reset(stacks=np.full((64, 3), 3000), payouts=prizes)
        rng, total = np.random.default_rng(1), 0.0
        while True:
            obs = env.encode()
            total = total + obs["final_payoff"]
            if not obs["active"].any():
                break
            mask, lo, hi = legal_bands(obs)
            env.step(*to_engine(anything(obs, mask, rng), obs, lo, hi, rng))
        results.append(total)
    np.testing.assert_allclose(*results, atol=1e-3)


def test_habits_are_remembered_until_new_players_sit_down():
    env = pokerengine.BatchEnv(32, 2, stack=10000, sb=50, bb=100)
    env.reset(buttons=np.zeros(32, dtype=np.int64))

    def folder_and_caller(obs, mask, rng):       # seat 0 folds whenever it can, seat 1 never does
        return np.where((obs["seat"] == 0) & mask[:, 0], 0, 1)

    play_out(env, folder_and_caller, 200)
    obs = env.encode()
    habits = obs["seats"][:, :2, 12:]
    first = obs["seat"] == 0
    seat0 = np.where(first[:, None], habits[:, 0], habits[:, 1])
    seat1 = np.where(first[:, None], habits[:, 1], habits[:, 0])
    assert (seat0[:, 0] > 0.5).all() and (seat0[:, 1] < -0.2).all() and (seat1[:, 1] > seat0[:, 1]).all()
    env.forget()
    assert not env.encode()["seats"][:, :, 12:].any()


def test_a_replayed_hand_is_not_counted_twice():
    agent = NetAgent(PokerNet(32, 1), 0, seed=0)
    deck = list(range(9))
    for _ in range(5):                           # the same unfinished hand again and again
        agent.new_hand([5000, 5000], deck, 0, 50, 100)
        agent.observe("call", 0)
    assert not agent.env.encode()["seats"][:, :, 12:].any()
    agent.new_hand([5000, 5000], deck, 0, 50, 100, ante=20, payouts=[0.7, 0.3])
    obs = agent.env.encode()
    assert obs["pot"][0] == 190 and obs["globals"][0, 24] == 1.0 and abs(obs["globals"][0, 25] - 1) < 1e-6
    agent.observe("fold", 0)
    agent.new_hand([5000, 5000], deck, 0, 50, 100)
    assert (agent.env.encode()["seats"][0, :2, 12] > 0).all()


def test_networks_from_before_play_exactly_the_same():
    torch.manual_seed(0)
    net = PokerNet(64, 1).eval()
    old = {k: v.clone() for k, v in net.state_dict().items()}
    old["table_in.weight"] = torch.randn(64, 121)
    net.load_state_dict(add_format_inputs(old, net.state_dict()))
    env = pokerengine.BatchEnv(16, 4, sb=50, bb=100, stack_range=(500, 30000), ante_share=1.0, prize_share=1.0)
    play_out(env, anything, 60)
    obs = env.encode()
    x = torch.cat([to_tensors(obs, "cpu")["seats"].flatten(1), to_tensors(obs, "cpu")["globals"]], dim=1)
    before = np.concatenate([obs["seats"][:, :, :11].reshape(16, -1), obs["globals"][:, :22]], axis=1)
    with torch.no_grad():
        np.testing.assert_allclose(net.table_in(x) - net.table_in.bias, before @ old["table_in.weight"].numpy().T, atol=1e-4)
    assert obs["seats"][:, :, 11:].any() and x.shape[1] == SEAT_DIM + 34 and SEAT_F == 20


@pytest.mark.parametrize("players", [2, [2, 3, 9]])
def test_training_on_every_format(players):
    trainer = Trainer(Config(players=players, tables=96, steps=16, width=32, blocks=1, minibatch=1024, device="cpu",
                             stack_bb=(5, 300), ante_share=0.5, prize_share=0.4, style_share=1.0, session=2))
    has_habit = (trainer.lean != 0).any(axis=2)
    assert has_habit.any() and not has_habit[np.arange(9)[None] >= trainer.env.players_of[:, None]].all()
    for table, n in enumerate(trainer.env.players_of):
        assert not has_habit[table, :n].all()     # somebody at every table plays normally
    trainer.train(updates=2)
    assert trainer.hands > 0 and all(torch.isfinite(p).all() for p in trainer.net.parameters())


def test_a_leaning_opponent_loses_differently_and_formats_can_be_measured():
    net = PokerNet(32, 1).eval()
    folds = versus_simple(net, net, 2, tables=256, hands_per_table=10, lean=(5, 0, 0), stack_range=(500, 30000), ante_share=1.0)
    assert folds[0] > 0 and folds[2] == 2560


def test_whole_tournaments_pay_out_everything():
    torch.manual_seed(1)
    a, b = PokerNet(32, 1).eval(), PokerNet(32, 1).eval()
    rate, error, games = play(a, b, players=5, games=40, hands=4)
    assert np.isfinite([rate, error]).all() and games == 40 and abs(rate) < 100
    # Against itself, over both sides of the same games, nothing is won: prizes add up to one.
    owner_a, _, _ = play(a, a, players=4, games=200, hands=4)
    assert abs(owner_a) < 40


def test_only_the_player_remembers_opponents_with_habits(monkeypatch):
    from pokerStats.learn import evaluate
    from pokerStats.learn.net import HABITS, PokerNet
    seen, real = {"player": 0.0, "opponent": 0.0}, evaluate.choose

    def spy(net, obs, mask, rows, device, with_value=True, lean=None):
        who = "player" if lean is None else "opponent"
        seen[who] = max(seen[who], float(np.abs(obs["seats"][rows][:, :, -HABITS:]).max()))
        return real(net, obs, mask, rows, device, with_value, lean)

    monkeypatch.setattr(evaluate, "choose", spy)
    net = PokerNet(32, 1)
    evaluate.versus_simple(net, net, 2, tables=16, hands_per_table=5, lean=(0, 0, 1.5))
    assert seen["player"] > 0 and seen["opponent"] == 0
    seen["player"] = 0.0
    evaluate.versus_simple(net, net, 2, tables=16, hands_per_table=5, lean=(0, 0, 1.5), remember=False)
    assert seen["player"] == 0
