"""Learning from solved hands."""
import numpy as np
import pytest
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


def solved(count=12, street=3, iterations=60, leaf=None):
    rng, net, found = np.random.default_rng(0), calling_net(), []
    while len(found) < count:
        for spot in think.situations(net, rng):
            before = think.start_of(spot, street)
            if before is not None and len(found) < count:
                found += think.study(net, spot, before, rng, iterations=iterations, leaf=leaf)
    return found


def test_lessons_are_legal_and_hold_no_dealt_cards():
    for one in solved():
        np.testing.assert_allclose(one["target"][0].astype(float).sum(axis=1), 255, atol=7)
        assert (one["target"][0][:, ~one["mask"][0]] == 0).all()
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
        before = float(think.distance(trainer.net, exam))
    trainer.train(updates=15)
    with torch.no_grad():
        after = float(think.distance(trainer.net, exam))
    assert after < 0.8 * before


def test_new_files_are_picked_up_and_old_lessons_make_room(tmp_path):
    one = {"board": np.full((10, 5), -1), "hole": np.tile([0, 1], (10, 1, 1)), "target": np.zeros((10, 1, 14))}
    thoughts = think.Thoughts(str(tmp_path), keep=15)
    for name in "abc":
        np.savez(tmp_path / f"{name}.npz", **one)
        count = thoughts.refresh()
    assert count == 15 and thoughts.refresh() == 15 and len(thoughts.seen) == 3


def test_a_minute_of_thinking_writes_files(tmp_path):
    from pokerStats.learn.net import save
    path = str(tmp_path / "net.pt")
    save(calling_net(), path)
    assert think.think(path, str(tmp_path / "out"), minutes=0.25, workers=1)[3] > 0
    assert list((tmp_path / "out").glob("*.npz"))


@pytest.mark.parametrize("street", [1, 2])
def test_earlier_streets_can_be_solved_too(street):
    from pokerStats.learn.leaf import LeafNet
    for one in solved(2, street, 20, LeafNet(8).engine()):
        assert (one["board"][0] >= 0).sum() == street + 2
        np.testing.assert_allclose(one["target"][0].astype(float).sum(axis=1), 255, atol=7)
        assert (one["target"][0][:, ~one["mask"][0]] == 0).all()


def test_a_solve_teaches_several_decisions_with_the_right_player_to_act():
    rng, net = np.random.default_rng(3), calling_net()
    spot, before = next((s, b) for s in think.situations(net, rng) if (b := think.start_of(s, 3)) and s["stacks"][0] > 5000)
    found = think.study(net, spot, before, rng, iterations=100)
    assert len(found) > 2
    assert len({one["globals"].tobytes() + one["hist_code"].tobytes() for one in found}) == len(found)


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


def test_every_street_gets_its_share_of_a_batch():
    board = np.full((100, 5), -1, dtype=np.int64)
    board[:, :3], board[4:, 3], board[8:, 4] = [0, 5, 10], 15, 20        # 4 flops, 4 turns, 92 rivers
    thoughts = think.Thoughts("nowhere")
    thoughts.data = {"board": board, "hole": np.tile([30, 31], (100, 2, 1)), "target": np.full((100, 2, 14), 18, dtype=np.uint8),
                     "hist_code": np.zeros((100, 48)), **{k: np.zeros((100, 2)) for k in ("seats", "globals", "hist_f")},
                     "odds": np.zeros((100, 2, 13), dtype=np.uint8)}
    cards = (thoughts.batch(400, "cpu")["board"] >= 0).sum(dim=1)
    assert [int((cards == n).sum()) for n in (3, 4, 5)] == [100, 100, 200]


def test_free_sizes_teach_more_options():
    rng = np.random.default_rng(0)
    net, found = PokerNet(32, 1).eval(), {False: np.zeros(14), True: np.zeros(14)}
    before = [(1, 0)] * 6
    spot = {"stacks": [5000, 5000], "deck": [0, 5, 10, 15, 20, 25, 30, 35, 40], "button": 0, "ante": 0}
    for free in found:
        for _ in range(4):
            for one in think.study(net, spot, before, rng, iterations=20, sizes=think.any_sizes(rng) if free else None):
                found[free] += one["target"][0].sum(axis=0)
    assert ((found[True] > 0) >= (found[False] > 0)).all() and (found[True] > 0).sum() > (found[False] > 0).sum()
