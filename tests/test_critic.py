"""The judge: values for every action and seat."""
import numpy as np
import torch

from pokerStats.learn.critic import by_seat, from_actor, targets
from pokerStats.learn.selfplay import Config, Trainer

torch.set_num_threads(1)


def test_seat_orders_are_inverse():
    values, seat, players = np.arange(27.0).reshape(3, 9), np.array([0, 3, 5]), np.array([9, 9, 9])
    assert by_seat(values, seat, players)[1, 3] == values[1, 0]     # the actor is first in the judge's order
    np.testing.assert_array_equal(from_actor(by_seat(values, seat, players), seat, players), values)


def test_the_luck_of_later_choices_disappears():
    """Matching pennies: whatever the second player does, the first player's choice was worth nothing."""
    rng = np.random.default_rng(0)
    first, second = rng.integers(2, size=5000), rng.integers(2, size=5000)
    won = np.where(first == second, 1.0, -1.0)
    chosen, expected = np.zeros((2, 5000, 9)), np.zeros((2, 5000, 9))
    chosen[1, :, 0], chosen[1, :, 1] = won, -won                    # a judge that sees both choices
    finished = np.array([np.zeros(5000, bool), np.zeros(5000, bool), np.ones(5000, bool)])
    payoff = np.zeros((3, 5000, 9))
    payoff[2, :, 0], payoff[2, :, 1] = won, -won
    worth = targets(chosen, expected, finished, payoff, lam=1.0)
    assert np.abs(worth[0]).max() == 0 and np.abs(won).min() == 1   # the plain result is all luck
    blind = targets(np.zeros_like(chosen), expected, finished, payoff, lam=1.0)
    np.testing.assert_array_equal(blind[0, :, 0], won)              # a judge that knows nothing changes nothing


def test_training_with_the_judge_makes_lessons_quieter_and_restarts_cleanly():
    cfg = Config(players=[2, 3], tables=256, steps=16, width=32, blocks=1, minibatch=1024, device="cpu", lr=1e-3, lr_final=1e-3,
                 judge=True, judge_first=25, style_share=0.4)
    trainer = Trainer(cfg)
    before = trainer.net.cards_in.weight.clone()
    trainer.train(updates=25)
    torch.testing.assert_close(trainer.net.cards_in.weight, before)       # only the judge has learned so far
    batch = trainer.rollout()
    usual, quiet = batch["noise"]
    blind = Trainer(cfg).rollout()["noise"][1]                            # a judge that knows nothing
    assert quiet < 0.9 * blind
    trainer.update(batch)
    assert (trainer.net.cards_in.weight != before).any()
    again = Trainer(cfg)
    again.net.load_state_dict(trainer.net.state_dict())
    again.restore(trainer.state())
    assert again.judged == trainer.judged
    torch.testing.assert_close(again.judge.base.weight, trainer.judge.base.weight)
