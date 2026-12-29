"""
Leak test: how much a perfect opponent would win from a network's river play, or turn and river play.

    python -m pokerStats.learn.leaks --make models/all_sizes_9.pt ... --spots models/river_spots.json
    python -m pokerStats.learn.leaks --models A.pt B.pt --spots models/river_spots.json [--street turn --count 40]

Every network gets the same river situations. Its own earlier play says which hands both sides can
hold there; its answers for all those hands are put into the solver's river tree, and the best
possible reply is worked out exactly. No cards are dealt, so there is no luck in a score: differences
between networks on the same spots are precise. Lower is better; 0 cannot be beaten.

From the turn, every river card and the network's play on it count too; that takes much longer.

Limits: two players left, and bets rounded to the solver's sizes.
"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

import pokerengine
from .actions import ALL_IN, CALL, FOLD, MIN_RAISE, legal_bands
from .agent import NetAgent
from .net import load
from .search import NAMES, SearchAgent, band_of, range_policy

DOUBT = 0.001     # keeps hands the network almost never plays this way at a tiny weight


def play_to_river(net, rng, players: int, stack: int):
    """One self-play hand; the situation if it reaches a river with two players and chips behind."""
    deck, button = [int(c) for c in rng.permutation(52)[:2 * players + 5]], int(rng.integers(players))
    agent = NetAgent(net, 0, seed=int(rng.integers(2 ** 31)))
    stacks = [stack] * players
    agent.new_hand(stacks, deck, button, 50, 100)
    game, actions = pokerengine.Game(stacks, deck, button, 50, 100), []
    while not game.done and game.street < 3:
        agent.seat = game.to_act             # one agent plays every seat
        kind, amount = agent.act()
        code = NAMES.index(kind)
        actions.append([code, int(amount) if code == 2 else 0])
        agent.observe(kind, amount)
        [game.fold, game.check_call, lambda: game.raise_to(amount)][code]()
    if game.done or sum(not out for out in game.folded) != 2:
        return None
    return {"stacks": stacks, "deck": deck, "button": button, "actions": actions}


def make_spots(models: list, count: int, seed: int = 0) -> list:
    """River situations from the self-play of several networks, half heads-up and half at 6 players."""
    nets, rng, spots = [load(m)[0].eval() for m in models], np.random.default_rng(seed), []
    while len(spots) < count:
        k = len(spots)
        stack = int(100 * np.exp(rng.uniform(np.log(20), np.log(200))))
        spot = play_to_river(nets[k % len(nets)], rng, 2 if k // len(nets) % 2 else 6, stack)
        if spot:
            spots.append(spot)
    return spots


def to_menu(policy: np.ndarray, actions: list, obs: dict) -> np.ndarray:
    """The network's 14 action probabilities (hands, 14) as probabilities of the solver's actions."""
    _, lo, hi = legal_bands(obs)
    out = np.zeros((len(actions), len(policy)), dtype=np.float32)
    raises = [(k, amount) for k, (kind, amount) in enumerate(actions) if kind == 2]
    call = next(k for k, (kind, _) in enumerate(actions) if kind == 1)
    fold = next((k for k, (kind, _) in enumerate(actions) if kind == 0), call)
    out[fold] += policy[:, FOLD]
    out[call] += policy[:, CALL]
    top = float(obs["max_raise_to"][0])
    base = float(obs["cur_bet"][0])
    for band in range(MIN_RAISE, ALL_IN + 1):
        if policy[:, band].max() <= 0:
            continue
        if not raises:                       # the tree allows no more raises here
            out[call] += policy[:, band]
            continue
        size = (float(obs["min_raise_to"][0]) if band == MIN_RAISE else top if band == ALL_IN
                else (lo[0, band - 3] + min(hi[0, band - 3], top)) / 2)
        same = [r for r in raises if band_of(2, r[1], obs, hi) == band]
        best = min(same or raises, key=lambda r: abs(np.log((r[1] - base) / max(size - base, 1))))
        out[best[0]] += policy[:, band]
    return out


@torch.no_grad()
def leak(net, spot: dict, street: int = 3) -> float:
    """Share of the pot a perfect opponent wins from the start of the street, averaged over both seats."""
    reader = SearchAgent(net, 0, first_street=9, doubt=DOUBT)      # follows both ranges, never solves
    deal = (spot["stacks"], spot["deck"], spot["button"], 50, 100)
    reader.new_hand(*deal)
    before = []
    for kind, amount in spot["actions"]:
        if reader.game.street == street:
            break
        reader.observe(NAMES[kind], amount)
        before.append((kind, amount))
    if len(reader.live) != 2:
        return np.nan
    pot = reader.root.pot
    solver = pokerengine.Solver(reader.root, reader.ranges[reader.live])
    board = reader.root.board
    cards = [c for c in range(52) if c not in board]
    todo = [()]
    while todo:
        path = todo.pop()
        dealt = any(kind == 3 for kind, _ in path)
        found = solver.strategy(list(path))
        if found is None:
            # Either the hand is over here, or the river comes: go on below it. The betting is the
            # same for every card, so one card stands for all of them until the answers are filled in.
            if not dealt and street == 2 and solver.strategy([*path, (3, cards[0])]) is not None:
                todo.append((*path, (3, cards[0])))
            continue
        actions = found[1]
        here = NetAgent(net, 0)
        here.new_hand(*deal)
        for kind, amount in [*before, *path]:
            if kind != 3:
                here.observe(NAMES[kind], amount)
        obs = here.env.encode()
        mask = legal_bands(obs)[0]
        for card in cards if dealt else [None]:
            if dealt:
                obs["board"][0, 4] = card
            line = [(3, card) if kind == 3 else (kind, amount) for kind, amount in path]
            solver.set_strategy(line, to_menu(range_policy(net, obs, mask), actions, obs))
        todo += [(*path, tuple(a)) for a in actions]
    return solver.exploitability() / pot


def _work(job: tuple) -> list:
    path, spots, street = job
    torch.set_num_threads(1)
    net = load(path)[0].eval()
    out = []
    for spot in spots:
        try:
            out.append(leak(net, spot, street))
        except ValueError:              # this network could never be here with two compatible ranges
            out.append(np.nan)
    return out


def measure(models: list, spots: list, workers: int = 4, street: int = 3) -> np.ndarray:
    """Leaks as (models, spots), in shares of the pot."""
    os.environ["RAYON_NUM_THREADS"] = "1"
    parts = [spots[k::workers] for k in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        done = pool.map(_work, [(str(m), part, street) for m in models for part in parts], chunksize=1)
    out = np.empty((len(models), len(spots)))
    for k, values in enumerate(done):
        out[k // workers, k % workers::workers] = values
    return out


def main():
    parser = argparse.ArgumentParser(description="What a perfect opponent wins from a network's river play.")
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--spots", default="models/river_spots.json")
    parser.add_argument("--make", nargs="+", metavar="MODEL", help="first create the spots from these networks' play")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--street", choices=("turn", "river"), default="river")
    parser.add_argument("--workers", type=int, default=4)
    opts = parser.parse_args()
    if opts.make:
        Path(opts.spots).write_text(json.dumps(make_spots(opts.make, opts.count)))
    spots = json.loads(Path(opts.spots).read_text())[:opts.count]
    if not opts.models:
        return
    scores = 100 * measure(opts.models, spots, opts.workers, 2 if opts.street == "turn" else 3)
    good = ~np.isnan(scores).any(axis=0)
    scores = scores[:, good]
    print(f"{opts.street} leak in % of the pot, {good.sum()} spots (lower is better); difference from the first network")
    for name, row in zip(opts.models, scores):
        gap = row - scores[0]
        print(f"{Path(name).stem:24} {row.mean():6.2f}   {gap.mean():+6.2f} ± {gap.std(ddof=1) / len(gap) ** 0.5:.2f}", flush=True)


if __name__ == "__main__":
    main()
