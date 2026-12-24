"""Finds a network's most interesting hands in self-play and replays them in the terminal table.

    python -m pokerStats.learn.highlights --model checkpoints/all_sizes_9.pt --players 6 --hands 3000
    python -m pokerStats.learn.highlights --replay checkpoints/highlights.json

Every seat is played by the same network. Hands are picked in four groups: biggest pots, bluffs
that worked (the winner bet a worse hand and a better one folded), light calls that were right
(a river call with one pair or less that won) and big folds that were right.
"""

import argparse
import json
import random

import numpy as np

import pokerengine
from pokerStats.bots import CALL, FOLD, RAISE
from pokerStats.equity import hand_name, score_hand
from .actions import legal_bands, to_engine
from .selfplay import choose

KINDS = [FOLD, CALL, RAISE]
GROUPS = {"pot": "biggest pot", "bluff": "bluff that worked", "call": "light call that was right",
          "fold": "big fold that was right"}
RANKS, SUITS, GLYPHS = "23456789TJQKA", "cdhs", "♣♦♥♠"


def name(card: int) -> str:
    return RANKS[card // 4] + SUITS[card % 4]


def pretty(card: int) -> str:
    return RANKS[card // 4] + GLYPHS[card % 4]


def play(net, players: int, rng, env, bb=100, stack_bb=100, device="cpu") -> dict:
    """One self-play hand, recorded action by action."""
    deck = rng.sample(range(52), 2 * players + 5)
    button = rng.randrange(players)
    stacks = [stack_bb * bb] * players
    game = pokerengine.Game(stacks, deck, button, bb // 2, bb)
    env.reset(stacks=np.array([stacks], dtype=np.int64), decks=np.array([deck], dtype=np.int64),
              buttons=np.array([button], dtype=np.int64))
    draw = np.random.default_rng(rng.getrandbits(32))
    actions = []
    while not game.done:
        obs = env.encode()
        mask, lo, hi = legal_bands(obs)
        action, _, _ = choose(net, obs, mask, np.array([0]), device, with_value=False)
        kind, amount = to_engine(action, obs, lo, hi, draw)
        kind, amount, seat = int(kind[0]), int(amount[0]), game.to_act
        actions.append((seat, kind, amount, game.street, game.pot, game.to_call))
        if kind == 0:
            game.fold()
        elif kind == 1:
            game.check_call()
        else:
            game.raise_to(amount)
        env.step(np.array([kind], dtype=np.int64), np.array([amount], dtype=np.int64), False)
    return {"players": players, "deck": deck, "button": button, "stacks": stacks, "bb": bb,
            "actions": actions, "payoffs": list(game.payoffs), "folded": list(game.folded),
            "showdown": bool(game.showdown), "pot": game.pot}


def strength(hand: dict, seat: int, cards: int = 5):
    n = hand["players"]
    board = hand["deck"][2 * n:2 * n + cards]
    return score_hand([name(c) for c in hand["deck"][2 * seat:2 * seat + 2] + board])


def classify(hand: dict) -> dict:
    """Scores for the groups this hand belongs to (higher = more notable), in big blinds."""
    bb, actions, out = hand["bb"], hand["actions"], {}
    winner = int(np.argmax(hand["payoffs"]))
    won = hand["payoffs"][winner] / bb
    out["pot"] = won
    raises = [a for a in actions if a[1] == 2]
    if not hand["showdown"] and raises and raises[-1][0] == winner and raises[-1][3] >= 2:
        last = actions.index(raises[-1])
        cards = raises[-1][3] + 2
        mine = strength(hand, winner, cards)
        beaten = [a[0] for a in actions[last + 1:] if a[1] == 0 and strength(hand, a[0], cards) > mine]
        if beaten and mine[0] <= PAIR:
            out["bluff"] = won
    seat, kind, _, street, pot, to_call = actions[-1]
    if hand["showdown"] and street == 3 and kind == 1 and to_call > 0 and hand["payoffs"][seat] > 0:
        if strength(hand, seat)[0] <= PAIR and to_call >= pot / 3:
            out["call"] = hand["payoffs"][seat] / bb
    for i, (seat, kind, _, street, pot, to_call) in enumerate(actions):
        if kind == 0 and street == 3 and to_call > 0 and strength(hand, seat)[0] >= PAIR + 1:
            bettor = [a for a in actions[:i] if a[1] == 2][-1][0]
            if strength(hand, bettor) > strength(hand, seat):
                out["fold"] = strength(hand, seat)[0] * 1000 + pot / bb
    return out


PAIR = score_hand(["As", "Ad", "7c", "5h", "2d"])[0]


def find(net, players: int, hands: int, top: int = 3, seed: int = 0, device="cpu") -> list:
    rng = random.Random(seed)
    env = pokerengine.BatchEnv(1, players, sb=50, bb=100)
    best = {g: [] for g in GROUPS}
    for _ in range(hands):
        hand = play(net, players, rng, env, device=device)
        for group, score in classify(hand).items():
            best[group].append((score, hand))
            best[group] = sorted(best[group], key=lambda x: -x[0])[:top]
    return [dict(hand, group=group) for group in GROUPS for _, hand in best[group]]


def describe(hand: dict) -> str:
    """The hand as a few lines of text."""
    from pokerStats.viewer import NAMES, POSITIONS
    n, bb, deck = hand["players"], hand["bb"], hand["deck"]
    pos = lambda s: POSITIONS[n][(s - hand["button"]) % n]
    who = lambda s: f"{NAMES[s]} ({pos(s)})"
    lines = [f"{GROUPS[hand['group']].upper()} · {n} players"]
    lines.append("  " + "   ".join(f"{who(s)} {pretty(deck[2 * s])} {pretty(deck[2 * s + 1])}" for s in range(n)
                                   if any(a[0] == s and a[1] != 0 for a in hand["actions"])))
    street = -1
    for seat, kind, amount, st, pot, to_call in hand["actions"]:
        if st != street:
            street = st
            board = " ".join(pretty(c) for c in deck[2 * n:2 * n + (0, 3, 4, 5)[st]])
            lines.append(f"  {('preflop', 'flop', 'turn', 'river')[st]} {board} (pot {pot / bb:.1f})")
        if kind == 0:
            if st > 0 or to_call > bb:
                lines.append(f"    {who(seat)} folds")
        elif kind == 1:
            lines.append(f"    {who(seat)} " + (f"calls {to_call / bb:.1f}" if to_call else "checks"))
        else:
            lines.append(f"    {who(seat)} raises to {amount / bb:.1f}")
    winner = int(np.argmax(hand["payoffs"]))
    end = f"shows {hand_name(strength(hand, winner))}" if hand["showdown"] else "wins without showdown"
    lines.append(f"  → {who(winner)} {end}, +{hand['payoffs'][winner] / bb:.1f} BB")
    return "\n".join(lines)


class Replay:
    """A seat that repeats the recorded actions."""

    def __init__(self, script: list):
        self.script = script

    def act(self, view=None) -> tuple:
        _, kind, amount, *_ = self.script.pop(0)
        return KINDS[kind], amount


def replay(hands: list, delay: float = 0.9, fullscreen: bool = False):
    from rich.live import Live
    from pokerStats.viewer import NAMES, Seat, TableView
    for hand in hands:
        script = [tuple(a) for a in hand["actions"]]
        seats = [Seat(NAMES[i], Replay(script), "net", hand["stacks"][i]) for i in range(hand["players"])]
        view = TableView(seats, bb=hand["bb"], delay=delay)
        with Live(console=view.console, screen=fullscreen, auto_refresh=False) as live:
            view.play_hand(live, deck=list(hand["deck"]), button=hand["button"], title=GROUPS[hand["group"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", help="checkpoint to play")
    parser.add_argument("--players", type=int, default=6, choices=range(2, 10))
    parser.add_argument("--hands", type=int, default=3000, help="self-play hands to search")
    parser.add_argument("--top", type=int, default=3, help="hands kept per group")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default="checkpoints/highlights.json")
    parser.add_argument("--replay", metavar="FILE", help="replay a saved file in the table viewer")
    parser.add_argument("--delay", type=float, default=0.9)
    parser.add_argument("--text", action="store_true", help="print the hands as text, no table")
    opts = parser.parse_args()
    if opts.replay:
        hands = json.load(open(opts.replay))
    else:
        from .net import load
        net, _ = load(opts.model)
        hands = find(net.eval(), opts.players, opts.hands, opts.top, opts.seed)
        json.dump(hands, open(opts.save, "w"))
        print(f"saved {len(hands)} hands to {opts.save}")
    if opts.text:
        print("\n\n".join(describe(h) for h in hands))
    else:
        replay(hands, opts.delay)


if __name__ == "__main__":
    main()
