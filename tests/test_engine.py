"""Tests for the Rust engine's Python bindings, sizing helpers, bots and viewer.

Rule-by-rule scenarios live in engine/tests/rules.rs (run with `cargo test`).
"""
import numpy as np
import pytest

pokerengine = pytest.importorskip("pokerengine")

from pokerStats.bots import STYLES, HeuristicBot
from pokerStats.sizing import pot_fraction_of, raise_to_for_pot_fraction


def test_game_heads_up_flow_and_payoffs():
    # Seat 0 (button, small blind) holds aces, seat 1 kings; board is dry.
    deck = [48, 49, 44, 45, 0, 5, 10, 19, 28]
    game = pokerengine.Game([200, 200], deck, button=0, sb=1, bb=2)
    assert game.to_act == 0 and game.bets == [1, 2]
    assert (game.to_call, game.min_raise_to, game.max_raise_to) == (1, 4, 200)
    game.raise_to(6)
    game.check_call()
    assert game.street == 1 and game.to_act == 1 and game.board == deck[4:7]
    for _ in range(6):
        game.check_call()
    assert game.done and game.showdown
    assert game.payoffs == [6, -6]
    assert game.stacks == [206, 194]


def test_game_rejects_illegal_actions():
    game = pokerengine.Game([200, 200], list(range(9)))
    with pytest.raises(ValueError):
        game.raise_to(3)
    game.check_call()
    with pytest.raises(ValueError):
        game.fold()
    with pytest.raises(ValueError):
        pokerengine.Game([200, 200], [0, 0, 1, 2, 3, 4, 5, 6, 7])


@pytest.mark.parametrize("players", [2, 6, 9])
def test_batch_env_random_play_conserves_chips(players):
    tables = 512
    env = pokerengine.BatchEnv(tables, players, stack=200, sb=1, bb=2, seed=5)
    rng = np.random.default_rng(0)
    finished = 0
    for _ in range(400):
        obs = env.observe()
        assert obs["hole"].shape == (tables, players, 2)
        done = obs["done"]
        assert (obs["payoff"][done].sum(axis=1) == 0).all()
        assert (obs["stack"][done].sum(axis=1) == 200 * players).all()
        assert ((obs["stack"] + obs["total"]).sum(axis=1)[~done] == 200 * players).all()
        finished += int(done.sum())
        if done.any():
            env.reset(mask=done)
            obs = env.observe()
        kind = np.ones(tables, dtype=np.int64)
        pick = rng.random(tables)
        raise_now = obs["can_raise"] & (pick < 0.3)
        kind[raise_now] = 2
        kind[obs["can_fold"] & (pick > 0.85)] = 0
        span = obs["max_raise_to"] - obs["min_raise_to"]
        amount = obs["min_raise_to"] + (rng.random(tables) ** 3 * span).astype(np.int64)
        env.step(kind, amount)
    assert finished > tables


def test_batch_env_rejects_illegal_step_without_applying_any():
    env = pokerengine.BatchEnv(4, 2, seed=1)
    before = env.observe()["bet"].copy()
    kind = np.array([1, 1, 2, 1], dtype=np.int64)
    amount = np.array([0, 0, 3, 0], dtype=np.int64)
    with pytest.raises(ValueError):
        env.step(kind, amount)
    assert (env.observe()["bet"] == before).all()


def test_pot_fraction_sizing_round_trips_and_clamps():
    # Pot 100 including a 50 bet we face with nothing in: a pot-sized raise is to 200.
    to = raise_to_for_pot_fraction(1.0, pot=100, cur_bet=50, my_bet=0, min_to=100, max_to=1000)
    assert to == 200
    assert pot_fraction_of(to, pot=100, cur_bet=50, my_bet=0) == pytest.approx(1.0)
    assert raise_to_for_pot_fraction(0.1, 100, 50, 0, min_to=100, max_to=1000) == 100
    assert raise_to_for_pot_fraction(5.0, 100, 50, 0, min_to=100, max_to=300) == 300
    assert raise_to_for_pot_fraction(0.5, pot=60, cur_bet=0, my_bet=0, min_to=20, max_to=500) == 30


def test_bots_and_viewer_play_full_hands_legally():
    from rich.console import Console
    from pokerStats.viewer import DEFAULT_STYLES, TableView, baseline_seats

    class Frames:
        count = 0

        def update(self, renderable, refresh=False):
            self.count += 1

    assert set(DEFAULT_STYLES) <= set(STYLES)
    for players in (2, 6):
        console = Console(width=150, height=44, file=open("/dev/null", "w"))
        view = TableView(baseline_seats(players, DEFAULT_STYLES, 100, 100, seed=1), delay=0,
                         seed=1, console=console)
        frames = Frames()
        for _ in range(15):
            view.play_hand(frames)
            console.print(view.render())
        assert frames.count > 15
        assert sum(seat.net for seat in view.seats) == 0
    assert isinstance(HeuristicBot("maniac", seed=0).style.bluff, float)


def test_engine_matches_pokerkit_on_random_hands():
    pytest.importorskip("pokerkit")
    from tests.engine_diff import run

    hands, _ = run(3000, workers=1, seed=11)
    assert hands == 3000
