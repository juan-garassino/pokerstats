"""Tests for the self-play learner (action bands, network, rollout bookkeeping, evaluation)."""
import numpy as np
import pytest

pokerengine = pytest.importorskip("pokerengine")
torch = pytest.importorskip("torch")

from pokerStats.learn.actions import ALL_IN, CALL, FOLD, MIN_RAISE, N_ACTIONS, legal_bands, to_engine
from pokerStats.learn.evaluate import probe, versus_simple
from pokerStats.learn.net import SEAT_DIM, SEAT_F, PokerNet, load, save, to_tensors
from pokerStats.learn.selfplay import Config, Trainer


def small_trainer(players=2, **kw):
    return Trainer(Config(players=players, tables=64, steps=12, width=64, blocks=1, minibatch=512,
                          device="cpu", **kw))


@pytest.mark.parametrize("players", [2, 6, 9])
def test_every_band_choice_is_a_legal_engine_action(players):
    env = pokerengine.BatchEnv(256, players, sb=50, bb=100, seed=3, stack_range=(2000, 20000))
    rng = np.random.default_rng(0)
    seen = np.zeros(N_ACTIONS, dtype=bool)
    for _ in range(300):
        obs = env.encode()
        mask, lo, hi = legal_bands(obs)
        assert mask[:, CALL].all() and (mask[:, FOLD] == obs["can_fold"]).all()
        assert (mask[:, ALL_IN] == obs["can_raise"]).all()
        weights = mask / mask.sum(axis=1, keepdims=True)
        action = (rng.random((256, 1)) > weights.cumsum(axis=1)).sum(axis=1)
        assert mask[np.arange(256), action].all()
        seen[action] = True
        kind, amount = to_engine(action, obs, lo, hi, rng)
        raising = kind == 2
        assert (amount[raising] >= obs["min_raise_to"][raising]).all()
        assert (amount[raising] <= obs["max_raise_to"][raising]).all()
        assert (amount[action == MIN_RAISE] == obs["min_raise_to"][action == MIN_RAISE]).all()
        assert (amount[action == ALL_IN] == obs["max_raise_to"][action == ALL_IN]).all()
        env.step(kind, amount, auto_reset=True)   # raises ValueError on any illegal action
    assert seen.all(), "every band should be reachable"


def test_observation_is_relative_to_the_player_to_act():
    # Seat 0 is the button and acts first heads-up; after its raise, seat 1 sees it as "seat 1".
    deck = np.array([[48, 49, 0, 5, 10, 19, 28, 33, 38]], dtype=np.int64)
    env = pokerengine.BatchEnv(1, 2, stack=10000, sb=50, bb=100)
    env.reset(decks=deck, buttons=np.array([0], dtype=np.int64))
    obs = env.encode()
    assert obs["seat"][0] == 0 and list(obs["hole"][0]) == [48, 49]
    assert list(obs["opp_hole"][0, 0]) == [0, 5] and (obs["opp_hole"][0, 1:] == -1).all()
    assert (obs["board"][0] == -1).all() and (obs["hist_code"][0] == 0).all()
    assert obs["seats"][0, 0, 8] == 1.0 and obs["seats"][0, 1, 10] == 1.0   # we are button, they are BB

    env.step(np.array([2], dtype=np.int64), np.array([300], dtype=np.int64))
    obs = env.encode()
    assert obs["seat"][0] == 1 and list(obs["hole"][0]) == [0, 5]
    assert obs["hist_code"][0, 0] == 1 + 4 * 1 + 3          # the opponent (relative seat 1) raised
    assert obs["hist_f"][0, 0, 0] == pytest.approx((300 - 100) / (150 + 50) / 4)
    assert obs["to_call"][0] == 200 and obs["seats"][0, 0, 10] == 1.0


def test_network_masks_illegal_actions_and_hides_nothing_from_value():
    env = pokerengine.BatchEnv(32, 6, sb=50, bb=100, seed=1)
    obs = env.encode()
    mask, _, _ = legal_bands(obs)
    net = PokerNet(width=64, blocks=1)
    logp, value = net(to_tensors(obs, "cpu"), torch.from_numpy(mask))
    probs = logp.exp()
    assert probs.shape == (32, N_ACTIONS) and value.shape == (32,)
    assert torch.allclose(probs.sum(dim=1), torch.ones(32), atol=1e-5)
    assert (probs[~torch.from_numpy(mask)] < 1e-6).all()

    # The policy must not change when only the opponents' cards change; the value may.
    other = dict(obs)
    other["opp_hole"] = np.where(obs["opp_hole"] >= 0, (obs["opp_hole"] + 7) % 52, -1)
    logp2, value2 = net(to_tensors(other, "cpu"), torch.from_numpy(mask))
    assert torch.equal(logp, logp2) and not torch.equal(value, value2)


@pytest.mark.parametrize("players", [2, 3])
def test_rollout_gives_every_decision_its_hand_result(players):
    trainer = small_trainer(players, lam=1.0)
    trainer.net.eval()
    batch = trainer.rollout()
    size = len(batch["action"])
    assert size > 64 * 12 * 0.9 and trainer.hands > 0
    assert batch["mask"][np.arange(size), batch["action"]].all()
    # With lambda = 1 the return of a decision is exactly the hand's result for that seat, so
    # across all seats of all (zero-sum) hands the returns of final decisions cannot all share a sign.
    assert np.isfinite(batch["ret"]).all() and batch["ret"].min() < 0 < batch["ret"].max()
    # Nobody can lose more than a 200 BB stack or win more than everyone else's.
    assert batch["ret"].min() >= -200 / 20 - 1e-4 and batch["ret"].max() <= (players - 1) * 200 / 20 + 1e-4


def test_update_changes_the_policy_and_pool_fills():
    trainer = small_trainer(snapshot_every=1, pool_fraction=0.2)
    before = [p.detach().clone() for p in trainer.net.parameters()]
    trainer.train(updates=2, log_every=100)
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.net.parameters()))
    assert len(trainer.pool) == 2 and trainer.updates == 2
    batch = trainer.rollout()   # now includes tables against a past version
    assert len(batch["action"]) > 0


def test_evaluation_helpers_run():
    net = PokerNet(width=64, blocks=1).eval()
    rate, error, hands = versus_simple(net, "call", tables=64, hands_per_table=5)
    assert hands == 320 and np.isfinite(rate) and error > 0
    result = probe(net, "7h 2c")
    assert result["fold"] + result["call"] == pytest.approx(1.0, abs=1e-5)


def test_mini_training_learns_to_beat_random_play():
    """A short CPU run from scratch must end up clearly ahead of a player acting at random."""
    trainer = Trainer(Config(tables=256, steps=24, width=96, blocks=1, minibatch=2048, device="cpu", seed=1))
    trainer.train(updates=25, log_every=1000)
    rate, error, hands = versus_simple(trainer.net.eval(), "random", tables=256, hands_per_table=20)
    assert rate - 3 * error > 100, f"{rate:+.0f} BB/100 ± {error:.0f} over {hands} hands"


def test_one_network_trains_on_several_table_sizes_at_once():
    trainer = Trainer(Config(players=[2, 3, 9], tables=96, steps=12, width=64, blocks=1, minibatch=512,
                             device="cpu", lam=1.0, pool_fraction=0.3, snapshot_every=1))
    assert sum(trainer.table_counts.values()) == 96 and set(trainer.table_counts) == {2, 3, 9}
    trainer.train(updates=2, log_every=100)            # second rollout plays against a past version
    trainer.net.eval()
    batch = trainer.rollout()
    size = len(batch["action"])
    assert size > 0 and batch["mask"][np.arange(size), batch["action"]].all()
    assert np.isfinite(batch["ret"]).all() and batch["ret"].min() >= -200 / 20 - 1e-4
    # Decisions from every table size are in the batch: the number of opponents' hole-card slots
    # filled in the value input is players - 1.
    opponents = (batch["opp_hole"][:, :, 0] >= 0).sum(axis=1)
    assert {1, 2, 8} <= set(opponents.tolist())


def test_exploiter_trains_only_against_the_frozen_target():
    from pokerStats.learn.exploit import exploit
    target = PokerNet(width=64, blocks=1)
    before = [p.detach().clone() for p in target.parameters()]
    trainer, (rate, error, hands) = exploit(target, players=2, updates=3, tables=64, device="cpu", log_every=100)
    assert all(torch.equal(a, b) for a, b in zip(before, target.parameters())) and not trainer.pool
    batch = trainer.rollout()
    assert 0 < len(batch["action"]) and np.isfinite(rate) and hands > 0


def test_six_seat_checkpoints_still_load():
    from pokerStats.learn.net import upgrade_six_seat_state
    new = PokerNet(width=64, blocks=1).state_dict()
    old = {k: v.clone() for k, v in new.items()}
    old["table_in.weight"] = torch.randn(64, 6 * 11 + 19)
    old["hist_in.weight"] = torch.randn(64, 40 * 32)
    old["hist_emb.weight"] = torch.randn(25, 24)
    old["opp_in.weight"] = torch.randn(32, 5 * 64)
    up = upgrade_six_seat_state(old, new)
    PokerNet(width=64, blocks=1).load_state_dict(up)
    assert (up["table_in.weight"][:, 6 * SEAT_F:SEAT_DIM] == 0).all()          # seats 7-9 start silent
    assert (up["opp_in.weight"][:, 5 * 64:] == 0).all()
    assert torch.equal(up["table_in.weight"][:, 0], old["table_in.weight"][:, 0])
    assert upgrade_six_seat_state(new, new) is new


def test_highlights_find_and_replay():
    from rich.console import Console
    from rich.live import Live
    from pokerStats.learn import highlights
    from pokerStats.viewer import NAMES, Seat, TableView
    hands = highlights.find(PokerNet(width=64, blocks=1).eval(), players=3, hands=40, top=1, seed=3)
    assert hands and hands[0]["group"] == "pot"
    hand = hands[0]
    assert "BIGGEST POT" in highlights.describe(hand)
    script = [tuple(a) for a in hand["actions"]]
    seats = [Seat(NAMES[i], highlights.Replay(script), "net", hand["stacks"][i]) for i in range(3)]
    view = TableView(seats, delay=0, console=Console(file=open("/dev/null", "w"), width=100))
    with Live(console=view.console, auto_refresh=False) as live:
        view.play_hand(live, deck=list(hand["deck"]), button=hand["button"], title="replay")
    assert not script and list(view.game.payoffs) == hand["payoffs"]     # the replay is the same hand


def test_a_restart_carries_on_where_training_stopped(tmp_path):
    first = small_trainer()
    first.train(updates=2)
    path = str(tmp_path / "run.pt")
    save(first.net, path, trainer=first.state())

    net, extra = load(path)
    second = small_trainer()
    second.net.load_state_dict(net.state_dict())
    second.restore(extra["trainer"])
    assert (second.updates, second.hands, second.minutes) == (first.updates, first.hands, first.minutes)
    moments = [t.opt.state_dict()["state"][0]["exp_avg"] for t in (first, second)]
    assert torch.equal(*moments)

    second.train(updates=4)
    assert second.updates == 4
    # The last update of the schedule runs at three quarters of the way down.
    lr = second.opt.param_groups[0]["lr"]
    assert abs(lr - (3e-4 + (3e-5 - 3e-4) * 0.75)) < 1e-9


def test_odds_are_inputs_and_older_networks_play_as_before(tmp_path):
    env = pokerengine.BatchEnv(64, 3, 10000, 50, 100, seed=2)
    env.reset()
    for _ in range(4):
        env.encode()
        env.step(np.ones(64, dtype=np.int64), np.zeros(64, dtype=np.int64))
    obs = env.encode()
    mask = torch.from_numpy(legal_bands(obs)[0])
    data = to_tensors(obs, "cpu")
    assert ((data["odds"][:, 1:3] >= 0) & (data["odds"][:, 1:3] <= 1)).all() and (data["share"] > 0).any()
    torch.manual_seed(0)
    net = PokerNet(32, 1)
    torch.nn.init.normal_(net.policy[-1].weight)
    path = str(tmp_path / "old.pt")
    state = {k: v for k, v in net.state_dict().items() if k not in ("odds_in.weight", "share_in.weight")}
    torch.save({"config": net.config, "state": state}, path)
    torch.testing.assert_close(load(path)[0](data, mask)[0], net(data, mask)[0])
    # The policy must not see the share against the real opposing hands.
    torch.nn.init.normal_(net.odds_in.weight)
    torch.nn.init.normal_(net.share_in.weight)
    logp, value = net(data, mask)
    logp2, value2 = net({**data, "share": torch.rand(64)}, mask)
    torch.testing.assert_close(logp, logp2)
    assert not torch.allclose(value, value2)


def test_batches_come_in_few_sizes():
    from pokerStats.learn.selfplay import round_size
    up = [round_size(n, up=True) for n in range(1, 5000)]
    assert len(set(up)) < 30 and all(n <= size <= 1.5 * n for n, size in zip(range(1, 5000), up))
    assert [round_size(n, up=False) for n in (1, 5, 6, 7, 8192, 8193)] == [1, 4, 6, 6, 8192, 8192]


def test_taking_out_card_luck_changes_no_average():
    from pokerStats.learn.selfplay import card_luck
    trainer = Trainer(Config(players=[2, 6], tables=256, steps=12, width=64, blocks=1, device="cpu"))
    trainer.net.eval()
    env, rng, found = trainer.env, np.random.default_rng(0), []
    env.reset()
    before = np.zeros(256, dtype=np.int64)
    for _ in range(60):
        obs = env.encode()
        cards = (obs["board"] >= 0).sum(axis=1)
        rows = np.nonzero(obs["active"] & (cards > before))[0]
        if len(rows):
            found.append(card_luck(trainer.net, obs, rows, before[rows], 4, rng, "cpu"))
        before = cards
        env.step(np.ones(256, dtype=np.int64), np.zeros(256, dtype=np.int64), auto_reset=True)     # everybody calls
    luck = np.concatenate(found)
    assert len(luck) > 500 and luck.std() > 0 and abs(luck.mean()) < 4 * luck.std() / len(luck) ** 0.5


def test_training_with_card_luck_taken_out():
    trainer = Trainer(Config(players=[2, 3, 6], tables=64, steps=12, width=64, blocks=1, minibatch=512, device="cpu",
                             other_cards=3, preflop_carry=0.3, later_carry=0.3, prize_share=0.3))
    trainer.train(updates=3)
    assert trainer.updates == 3 and all(torch.isfinite(p).all() for p in trainer.net.parameters())


def test_learning_to_read_the_opponent():
    trainer = small_trainer(players=[2, 6], reading=1.0, lr=1e-3)
    batch = trainer.rollout()
    from pokerStats.learn.reading import strengths
    known = strengths(batch)
    assert (known >= 0).any() and (known == -1).any() and known.max() <= 9
    errors = [trainer.update(dict(batch))["reading"] for _ in range(12)]
    assert errors[-1] < errors[0]
    again = small_trainer(players=[2, 6], reading=1.0)
    again.restore(trainer.state())
    assert all(torch.equal(a, b) for a, b in zip(again.reader.parameters(), trainer.reader.parameters()))


def test_quieter_decisions_leave_the_value_targets_alone():
    """`carry` changes how decisions are judged, never what the value estimate learns."""
    batches = [small_trainer(players=[2, 6], preflop_carry=c, later_carry=c).rollout() for c in (1.0, 0.0)]
    np.testing.assert_allclose(batches[0]["ret"], batches[1]["ret"], atol=1e-6)
    river = (batches[0]["board"] >= 0).sum(axis=1) == 5
    np.testing.assert_allclose(batches[0]["adv"][river], batches[1]["adv"][river], atol=1e-6)
    assert not np.allclose(batches[0]["adv"][~river], batches[1]["adv"][~river])


def test_a_dropped_option_is_tried_again_and_the_push_fades():
    def chance(options):
        trainer = small_trainer(players=[2, 6], options=options, lr=1e-3)
        with torch.no_grad():
            trainer.net.policy[-1].bias[7] = -12.0
        for _ in range(12):
            trainer.update(trainer.rollout())
        batch = trainer.rollout()
        rows = (batch["board"] < 0).all(axis=1) & batch["mask"][:, 7]
        with torch.no_grad():
            logp, _ = trainer.net(to_tensors(batch, "cpu", rows), torch.from_numpy(batch["mask"][rows]), with_value=False)
        return float(logp[:, 7].exp().mean())
    assert chance(0.0) < 1e-4 < 5e-4 < chance(0.01)
    trainer = small_trainer(options=0.01)
    trainer.train(updates=2)
    assert trainer.trying < 1 and small_trainer(options=0.01).trying == 1
