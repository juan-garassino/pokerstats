"""
Skills exam: does a network bluff, trap, catch bluffs and fold the way balanced play does?

    python -m pokerStats.learn.skills --models A.pt B.pt [--count 100] [--street turn]

River (or turn) situations with two players left are solved, then every hand the player could hold is put in one of the
situations below, by how much of the opponent's possible hands it beats at that moment. For each: how often the network
does it, how often balanced play does, and what the difference costs against a balanced opponent. No luck is involved.
Playing too much or too little of something can cost little here and still be punished by an opponent who notices:
`leaks.py` measures that.
"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

import pokerengine
from .actions import legal_bands
from .agent import NetAgent
from .leaks import DOUBT, to_menu
from .net import load
from .search import NAMES, SearchAgent, _odds, range_policy

ROUNDS, SLIP, REACHED = {3: 200, 2: 60}, 0.02, 1e-4
DRAW = 8 / 20         # at least eight cards that make a straight or better, as `card_odds` counts them
# name: (bets and raises already made on this street, hands beaten from, to, what is counted)
SKILLS = {
    "bluffs with a weak hand": (0, 0, .35, "raise"),
    "bets a good hand for calls": (0, .6, .85, "raise"),
    "bets a very strong hand (the rest is trapping)": (0, .92, 1.01, "raise"),
    "catches bluffs with a medium hand": (1, .25, .6, "stay"),
    "gives up a weak hand against a bet": (1, 0, .15, "fold"),
    "raises a bet as a bluff": (1, 0, .3, "raise"),
    "raises a bet with a very strong hand": (1, .92, 1.01, "raise"),
    "stands up to a raise with a medium hand": (2, .25, .6, "stay"),
    "re-raises a raise with a very strong hand": (2, .92, 1.01, "raise"),
    "re-raises a raise as a bluff": (2, 0, .3, "raise"),
}
DRAWS = {               # only before the river
    "bets a draw": (0, 0, .5, "raise"),
    "stays in with a draw against a bet": (1, 0, .5, "stay"),
    "raises a bet with a draw": (1, 0, .5, "raise"),
}


def beaten(strength: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """(1326,) share of the opponent's hands, weighted by `reach`, that each hand beats; ties count half."""
    values, place = np.unique(strength, return_inverse=True)
    mass = np.bincount(place, weights=reach, minlength=len(values))
    below = np.cumsum(mass) - mass
    return (below + mass / 2)[place] / max(mass.sum(), 1e-12)


def examine(net, spot: dict, street: int = 3) -> tuple:
    """For one situation: {skill: [weight, network does it, balanced play does it, cost in pots]} (sums), and pairs for how
    well the network picks which weak hands to bluff with: [(weight, network, balanced)] per decision."""
    deal = (spot["stacks"], spot["deck"], spot["button"], 50, 100)
    reader = SearchAgent(net, 0, first_street=9, doubt=DOUBT)
    reader.new_hand(*deal)
    before = []
    for kind, amount in spot["actions"]:
        if reader.game.street == street:
            break
        reader.observe(NAMES[kind], amount)
        before.append((kind, amount))
    if len(reader.live) != 2:
        raise ValueError("more than two players left")
    ranges = reader.ranges[reader.live]
    solver = pokerengine.Solver(reader.root, ranges)
    solver.run(ROUNDS[street], slip=SLIP)
    board = np.full(5, -1, dtype=np.int64)
    board[:len(reader.root.board)] = reader.root.board
    odds = _odds(tuple(int(c) for c in board))[0]
    strength, draw = odds[:, 1], (odds[:, 12] >= DRAW - 1e-6) & (street < 3)
    skills = {**SKILLS, **(DRAWS if street < 3 else {})}
    sums, picks, todo = {name: np.zeros(4) for name in skills}, [], [((), ranges / ranges.sum(axis=1, keepdims=True))]
    while todo:
        path, reach = todo.pop()
        found = solver.strategy(list(path))
        if found is None or reach[0].sum() * reach[1].sum() < REACHED:
            continue
        seat, actions, balanced = found
        me = reader.live.index(seat)
        for k, action in enumerate(actions):
            after = reach.copy()
            after[me] = after[me] * balanced[k]
            todo.append(((*path, tuple(action)), after))
        here = NetAgent(net, 0)
        here.new_hand(*deal)
        for kind, amount in [*before, *path]:
            here.observe(NAMES[kind], amount)
        obs = here.env.encode()
        mine = to_menu(range_policy(net, obs, legal_bands(obs)[0]), actions, obs)
        held = balanced.sum(axis=0) > 0.5
        weight = reach[me] * held * reach[1 - me].sum()
        cost = (solver.action_values(list(path)) * (balanced - mine)).sum(axis=0) / float(obs["pot"][0])
        share, kinds = beaten(strength, reach[1 - me]), np.array([kind for kind, _ in actions])
        raises = sum(kind == 2 for kind, _ in path)
        for name, (made, low, high, what) in skills.items():
            if min(raises, 2) != made or (what == "raise" and not (kinds == 2).any()):
                continue
            does = {"raise": kinds == 2, "fold": kinds == 0, "stay": kinds != 0}[what]
            w = weight * (share >= low) * (share < high) * (draw == (name in DRAWS))
            ours, right = mine[does].sum(axis=0), balanced[does].sum(axis=0)
            sums[name] += [w.sum(), (w * ours).sum(), (w * right).sum(), (w * cost).sum()]
            if what == "raise" and made == 0 and low == 0 and w.sum() > 0:
                picks.append(np.stack([w, ours, right])[:, w > 0])
    return sums, picks


def picking(picks: list) -> float:
    """Do the network and balanced play bluff with the same hands? 1 = yes, 0 = no connection."""
    both, a, b = 0.0, 0.0, 0.0
    for w, ours, right in picks:
        x, y = ours - (w @ ours) / w.sum(), right - (w @ right) / w.sum()
        both, a, b = both + w @ (x * y), a + w @ (x * x), b + w @ (y * y)
    return both / max((a * b) ** 0.5, 1e-12)


def _work(job: tuple) -> list:
    path, spots, street = job
    torch.set_num_threads(1)
    net, out = load(path)[0].eval(), []
    for spot in spots:
        try:
            out.append(examine(net, spot, street))
        except ValueError:                  # this network could never be here with two compatible ranges
            pass
    return out


def exam(model: str, spots: list, workers: int = 3, street: int = 3) -> tuple:
    """({skill: (share of situations, network, balanced, cost in pots, its standard error)}, picking of bluffs)."""
    os.environ["RAYON_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(workers) as pool:
        done = [x for part in pool.map(_work, [(str(model), spots[k::workers], street) for k in range(workers)]) for x in part]
    table = {}
    for name in done[0][0]:
        rows = np.array([sums[name] for sums, _ in done])
        w, ours, right, cost = rows.sum(axis=0) / max(rows[:, 0].sum(), 1e-12)
        spread = ((rows[:, 3] - cost * rows[:, 0]) ** 2).sum() ** 0.5 / max(rows[:, 0].sum(), 1e-12)
        table[name] = (rows[:, 0].mean(), ours, right, cost, spread)
    return table, picking([p for _, picks in done for p in picks])


def main():
    parser = argparse.ArgumentParser(description="Bluffing, trapping, bluff-catching and folding against balanced play.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--spots", default="models/river_spots.json")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--street", choices=("turn", "river"), default="river")
    parser.add_argument("--workers", type=int, default=3)
    opts = parser.parse_args()
    spots = json.loads(Path(opts.spots).read_text())[:opts.count]
    for model in opts.models:
        table, same = exam(model, spots, opts.workers, 2 if opts.street == "turn" else 3)
        print(f"\n{Path(model).stem}, {len(spots)} {opts.street}s{'':25} network  balanced   cost, % of the pot")
        for name, (_, ours, right, cost, spread) in table.items():
            print(f"  {name:48} {100 * ours:5.0f}% {100 * right:8.0f}%   {100 * cost:6.2f} ± {100 * spread:.2f}")
        print(f"  {'picks the right hands to bluff (1 = always)':48} {same:6.2f}", flush=True)


if __name__ == "__main__":
    main()
