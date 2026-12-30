"""Measuring a trained network: fast matches against simple policies, matches against the
baseline bots, and probe hands with an obvious right answer."""

import random

import numpy as np
import torch

import pokerengine
from pokerStats.bots import CALL, FOLD, RAISE, HeuristicBot, View
from .actions import BAND_NAMES, CALL as A_CALL, FOLD as A_FOLD, legal_bands, to_engine
from .agent import NetAgent
from .net import HABITS, to_tensors
from .selfplay import choose

RANKS, SUITS = "23456789TJQKA", "cdhs"


def card(name: str) -> int:
    return RANKS.index(name[0]) * 4 + SUITS.index(name[1])


def card_name(index: int) -> str:
    return RANKS[index // 4] + SUITS[index % 4]


def summary(results) -> tuple:
    """(win rate in BB per 100 hands, its standard error, hands)."""
    x = np.asarray(results, dtype=np.float64)
    return 100 * x.mean(), 100 * x.std(ddof=1) / np.sqrt(len(x)), len(x)


def versus_simple(net, opponent, players=2, tables=2048, hands_per_table=50, stack_bb=100,
                  bb=100, device="cpu", seed=1, lean=None, remember=True, **formats) -> tuple:
    """The network in seat 0 of every table against `opponent` in the other seats.

    `opponent` is "call" (always check/call), "random" (uniform over legal actions) or another
    network. All-in hands are scored by their average over runouts. `lean` gives the opponents a
    habit: what to add to their log-odds of (folding, calling, raising). Opponents with a habit never
    remember how others play; the network does unless `remember` is off. `formats` go to `BatchEnv`
    (`stack_range`, `ante_share`, `prize_share`).
    """
    rng = np.random.default_rng(seed)
    env = pokerengine.BatchEnv(tables, players, stack=stack_bb * bb, sb=bb // 2, bb=bb, seed=seed, ev_samples=32,
                               **formats)
    played = np.zeros(tables, dtype=np.int64)
    results = []
    while True:
        obs = env.encode()
        counted = obs["finished"] & (played < hands_per_table)
        results.extend(obs["final_payoff"][counted, 0])
        played[obs["finished"]] += 1
        if (played >= hands_per_table).all():
            return summary(results)
        strangers = {**obs, "seats": obs["seats"].copy()}
        strangers["seats"][:, :, -HABITS:] = 0
        mask, lo, hi = legal_bands(obs)
        hero = obs["seat"] == 0
        action = np.full(tables, A_CALL, dtype=np.int64)
        rows = np.nonzero(hero)[0]
        if len(rows):
            action[rows] = choose(net, obs if remember else strangers, mask, rows, device, with_value=False)[0]
        rows = np.nonzero(~hero)[0]
        if len(rows) and opponent == "random":
            weights = mask[rows] / mask[rows].sum(axis=1, keepdims=True)
            action[rows] = (rng.random((len(rows), 1)) > weights.cumsum(axis=1)).sum(axis=1)
        elif len(rows) and opponent != "call":
            action[rows] = choose(
                opponent, obs if lean is None else strangers, mask, rows, device, with_value=False,
                lean=None if lean is None else np.tile(np.float32(lean), (len(rows), 1)))[0]
        kind, amount = to_engine(action, obs, lo, hi, rng)
        env.step(kind, amount, auto_reset=True)


def versus_bots(net, styles: list, hands=2000, stack_bb=100, bb=100, device="cpu", seed=1) -> tuple:
    """The network in seat 0 against baseline bots (one per entry of `styles`), one table,
    stacks reset every hand. Slow (the bots estimate equity in Python); use a few thousand hands."""
    rng = random.Random(seed)
    n = 1 + len(styles)
    agent = NetAgent(net, 0, device, seed)
    bots = [None] + [HeuristicBot(style, seed=rng.getrandbits(32)) for style in styles]
    stacks = [stack_bb * bb] * n
    results = []
    for hand in range(hands):
        deck = rng.sample(range(52), 2 * n + 5)
        button = hand % n
        game = pokerengine.Game(stacks, deck, button, bb // 2, bb)
        agent.new_hand(stacks, deck, button, bb // 2, bb)
        street, raises = 0, 0
        while not game.done:
            i = game.to_act
            if game.street != street:
                street, raises = game.street, 0
            if i == 0:
                kind, amount = agent.act()
            else:
                view = View(
                    hole=[card_name(deck[2 * i]), card_name(deck[2 * i + 1])],
                    board=[card_name(c) for c in game.board], street=game.street, pot=game.pot,
                    my_bet=game.bets[i], cur_bet=max(game.bets), to_call=game.to_call,
                    stack=game.stacks[i], can_fold=game.can_fold, can_raise=game.can_raise,
                    min_raise_to=game.min_raise_to, max_raise_to=game.max_raise_to, bb=bb,
                    opponents=n - sum(game.folded) - 1, raises_this_street=raises)
                kind, amount = bots[i].act(view)
                if kind == RAISE and not game.can_raise or kind == FOLD and not game.can_fold:
                    kind = CALL
            if kind == FOLD:
                game.fold()
            elif kind == CALL:
                game.check_call()
            else:
                amount = min(max(amount, game.min_raise_to), game.max_raise_to)
                game.raise_to(amount)
                raises += 1
            agent.observe(kind, amount)
        results.append(game.expected_payoffs[0] / bb if game.board and len(game.board) < 5 else game.payoffs[0] / bb)
    return summary(results)


@torch.no_grad()
def probe(net, hero_cards: str, device="cpu", stack_bb=100, bb=100) -> dict:
    """Heads-up, the button shoves all-in preflop; what does the big blind do with `hero_cards`?
    Returns the network's probability of each legal action."""
    hero = [card(c) for c in hero_cards.split()]
    rest = [c for c in range(52) if c not in hero]
    deck = np.array([rest[:2] + hero + rest[2:7]], dtype=np.int64)
    env = pokerengine.BatchEnv(1, 2, stack=stack_bb * bb, sb=bb // 2, bb=bb)
    env.reset(decks=deck, buttons=np.array([0], dtype=np.int64))
    env.step(np.array([2], dtype=np.int64), np.array([stack_bb * bb], dtype=np.int64))
    obs = env.encode()
    mask, _, _ = legal_bands(obs)
    logp, _ = net(to_tensors(obs, device), torch.from_numpy(mask).to(device), with_value=False)
    probs = logp.exp().cpu().numpy()[0]
    return {BAND_NAMES[a]: float(probs[a]) for a in (A_FOLD, A_CALL)}


def report(net, players=2, device="cpu", bot_hands=1000, quick=False) -> dict:
    """Print and return the standard checks for a checkpoint. `players` is one table size or a
    list of sizes; with a list, every size gets the fast matches and only the smallest and
    largest get the (slow) matches against the baseline bots."""
    net.eval()
    sizes = [players] if isinstance(players, int) else sorted(set(players))
    out = {}
    for n in sizes:
        if len(sizes) > 1:
            print(f"  -- {n} players")
        for name in ("call", "random"):
            result = out[n, name] = versus_simple(net, name, n, hands_per_table=20 if quick else 50, device=device)
            print(f"  vs always-{name:<7} {result[0]:+8.1f} BB/100  (± {result[1]:.1f}, {result[2]:,} hands)")
        if not quick and n in (sizes[0], sizes[-1]):
            for style in ("tight", "station", "maniac"):
                result = out[n, style] = versus_bots(net, [style] * (n - 1), hands=bot_hands, device=device)
                print(f"  vs {style:<14} {result[0]:+8.1f} BB/100  (± {result[1]:.1f}, {result[2]:,} hands)")
    if 2 in sizes:
        for cards in ("7h 2c", "Ah As", "Kd Ks", "9c 4d"):
            out[cards] = probe(net, cards, device)
            print(f"  heads-up, facing a 100 BB shove with {cards}: "
                  f"fold {out[cards]['fold']:.0%}, call {out[cards]['call']:.0%}")
    return out


def head_to_head(net_a, net_b, players: int, tables=2048, hands_per_table=50, device="cpu", **formats) -> tuple:
    """A against B at one table size, both ways round: one A among B's, then one B among A's.
    Returns (A's win rate as the odd one out, B's win rate as the odd one out), each a summary."""
    a_among_b = versus_simple(net_a, net_b, players, tables, hands_per_table, device=device, seed=11, **formats)
    b_among_a = versus_simple(net_b, net_a, players, tables, hands_per_table, device=device, seed=12, **formats)
    return a_among_b, b_among_a


def main():
    import argparse
    from .net import load
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint, alone or against another one.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--against", default=None, help="another checkpoint for a head-to-head match")
    parser.add_argument("--players", type=int, nargs="+", default=[2], choices=range(2, 10))
    parser.add_argument("--hands-per-table", type=int, default=50)
    parser.add_argument("--stacks", type=int, nargs=2, default=None, metavar=("LOW", "HIGH"), help="in big blinds")
    parser.add_argument("--antes", action="store_true", help="play every hand with antes")
    parser.add_argument("--prizes", action="store_true", help="play every hand for prize money")
    parser.add_argument("--quick", action="store_true", help="skip the slow matches against the baseline bots")
    opts = parser.parse_args()

    net, _ = load(opts.model)
    net.eval()
    if not opts.against:
        report(net, opts.players, quick=opts.quick)
        return
    other, _ = load(opts.against)
    other.eval()
    formats = {"ante_share": float(opts.antes), "prize_share": float(opts.prizes)}
    if opts.stacks:
        formats["stack_range"] = (opts.stacks[0] * 100, opts.stacks[1] * 100)
    for n in sorted(set(opts.players)):
        (a, a_err, hands), (b, b_err, _) = head_to_head(net, other, n, hands_per_table=opts.hands_per_table, **formats)
        print(f"{n} players: {opts.model} among {n - 1} x {opts.against}: {a:+.1f} BB/100 ± {a_err:.1f}; "
              f"the reverse: {b:+.1f} ± {b_err:.1f}  ({hands:,} hands each)", flush=True)


if __name__ == "__main__":
    main()
