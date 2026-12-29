"""Learning from solved hands."""
import numpy as np
import torch

from pokerStats.learn import think
from pokerStats.learn.net import PokerNet
from pokerStats.learn.selfplay import Config, Trainer, taught

torch.set_num_threads(1)


def calling_net():
    torch.manual_seed(0)
    net = PokerNet(32, 1)
    with torch.no_grad():
        net.policy[-1].bias[1] = 4.0
    return net


def solved(count=12):
    rng, found = np.random.default_rng(0), []
    while len(found) < count:
        found += think.one_hand(calling_net(), rng, first_street=3, iterations=20)
    return found


def test_lessons_are_legal_and_hold_no_dealt_cards():
    for one in solved():
        np.testing.assert_allclose(one["target"][0].astype(float).sum(axis=1), 1, atol=5e-3)
        assert (one["target"][0][:, ~one["mask"][0]] < 1e-6).all()
        assert not (one["hole"][0][:, :, None] == one["board"][0][None, None, :]).any()
        assert (one["board"] >= 0).all() and "opp_hole" not in one


def test_training_moves_the_network_towards_the_solver(tmp_path):
    found = solved(30)
    np.savez(tmp_path / "a.npz", **{k: np.concatenate([f[k] for f in found]) for k in found[0]})
    trainer = Trainer(Config(tables=32, steps=8, width=32, blocks=1, minibatch=512, device="cpu", thought_coef=5.0, lr=3e-3))
    trainer.thoughts = think.Thoughts(str(tmp_path))
    assert trainer.thoughts.refresh() == len(found) * think.HANDS
    exam = trainer.thoughts.batch(1024, "cpu")
    with torch.no_grad():
        before = float(think.distance(trainer.net, exam)[0])
    trainer.train(updates=15)
    with torch.no_grad():
        after = float(think.distance(trainer.net, exam)[0])
    assert after < 0.8 * before


def test_new_files_are_picked_up_and_old_lessons_make_room(tmp_path):
    one = {"board": np.full((10, 5), -1), "hole": np.tile([0, 1], (10, 1, 1)), "target": np.zeros((10, 1, 14))}
    thoughts = think.Thoughts(str(tmp_path), keep=15)
    for name in "abc":
        np.savez(tmp_path / f"{name}.npz", **one)
        count = thoughts.refresh()
    assert count == 15 and thoughts.refresh() == 15 and len(thoughts.parts) == 3


def test_a_minute_of_thinking_writes_files(tmp_path):
    from pokerStats.learn.net import save
    path = str(tmp_path / "net.pt")
    save(calling_net(), path)
    assert think.think(path, str(tmp_path / "out"), minutes=0.15, workers=1, turn_share=0.0) > 0
    assert list((tmp_path / "out").glob("*.npz"))


def test_the_flop_can_be_solved_too():
    from pokerStats.learn.leaf import LeafNet
    rng, streets, leaf = np.random.default_rng(1), set(), LeafNet(8).engine()
    while 3 not in streets:
        for one in think.one_hand(calling_net(), rng, first_street=1, iterations=3, leaf=leaf):
            streets.add(int((one["board"][0] >= 0).sum()))
            np.testing.assert_allclose(one["target"][0].astype(float).sum(axis=1), 1, atol=5e-3)
            assert (one["target"][0][:, ~one["mask"][0]] < 1e-6).all()


def test_costs_are_zero_for_the_best_action_and_training_lowers_them(tmp_path):
    found = solved(30)
    for one in found:
        cost, mask = one["cost"][0].astype(float), one["mask"][0]
        assert (cost >= 0).all() and cost[:, mask].min(axis=1).max() < 0.02
        # What the solver itself plays gives up little.
        assert (cost * one["target"][0]).sum(axis=1).mean() < 0.25
    np.savez(tmp_path / "a.npz", **{k: np.concatenate([f[k] for f in found]) for k in found[0]})
    trainer = Trainer(Config(tables=32, steps=8, width=32, blocks=1, minibatch=512, device="cpu", thought_coef=0.0,
                             cost_coef=5.0, reward_share=0.0, lr=3e-3))
    trainer.thoughts = think.Thoughts(str(tmp_path))
    trainer.thoughts.refresh()
    exam = trainer.thoughts.batch(1024, "cpu")
    with torch.no_grad():
        before = float(think.distance(trainer.net, exam)[1])
    trainer.train(updates=15)
    with torch.no_grad():
        assert float(think.distance(trainer.net, exam)[1]) < 0.7 * before


def test_taught_decisions_are_late_cash_streets_with_two_players_left():
    seats = torch.zeros(4, 9, 20)
    seats[:, :3, 0] = 1                       # three at the table ...
    seats[:3, 2, 5] = 1                       # ... one folded in the first three rows
    board = torch.full((4, 5), -1)
    board[[0, 2, 3], :4] = 7
    prize = torch.zeros(4, 34)
    prize[2, 24] = 1
    got = taught({"seats": seats, "board": board, "globals": prize}, 2)
    assert got.tolist() == [True, False, False, False]
