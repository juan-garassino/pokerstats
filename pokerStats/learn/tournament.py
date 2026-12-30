"""
Whole single-table tournaments between two networks: rising blinds, players knocked out, prizes.

    python -m pokerStats.learn.tournament --model A --against B --players 9 --games 2000

Half the seats are A and half are B. The score is A's average prize per seat compared with an equal
split: +10% means A's players win a tenth more than their buy-in's worth.
"""

import argparse

import numpy as np
import torch

import pokerengine
from .actions import legal_bands, to_engine
from .net import load
from .selfplay import choose

# (big blind, ante) as shares of the starting stack, one level every `hands` hands.
LEVELS = [(1 / 100, 0), (1 / 75, 0), (1 / 50, 1 / 500), (1 / 35, 1 / 300), (1 / 25, 1 / 200), (1 / 15, 1 / 120),
          (1 / 10, 1 / 80), (1 / 6, 1 / 50), (1 / 4, 1 / 30), (1 / 2, 1 / 15), (1, 1 / 8)]
PRIZES = {2: [1], 3: [1], 4: [0.65, 0.35], 5: [0.65, 0.35], 6: [0.65, 0.35]}
CHIPS = 10_000


def one_hand(nets, owner, stacks, button, bb, ante, prizes, rng, device) -> np.ndarray:
    """Every game's next hand, all with the same number of players; returns the new stacks."""
    games, n = stacks.shape
    env = pokerengine.BatchEnv(games, n, stack=CHIPS, sb=max(bb // 2, 1), bb=bb, seed=int(rng.integers(2 ** 31)))
    env.reset(stacks=stacks, buttons=button, antes=np.full(games, ante, dtype=np.int64),
              payouts=np.tile(prizes, (games, 1)))
    while True:
        obs = env.encode()
        if not obs["active"].any():
            return env.observe()["stack"]
        mask, lo, hi = legal_bands(obs)
        action = np.ones(games, dtype=np.int64)
        for k, net in enumerate(nets):
            rows = np.nonzero(obs["active"] & (owner[np.arange(games), obs["seat"]] == k))[0]
            if len(rows):
                action[rows] = choose(net, obs, mask, rows, device, with_value=False)[0]
        env.step(*to_engine(action, obs, lo, hi, rng))


def play(net_a, net_b, players=9, games=1000, hands=12, device="cpu", seed=1) -> tuple:
    """(A's average prize per seat against an equal split, its standard error, games)."""
    rng = np.random.default_rng(seed)
    prizes = np.zeros(9)
    prizes[:3] = (PRIZES.get(players, [0.5, 0.3, 0.2]) + [0, 0])[:3]
    owner = (np.argsort(rng.random((games, players)), axis=1) >= (players + 1) // 2).astype(np.int64)
    flip = rng.random(games) < 0.5          # with an odd number of seats, both get the extra one equally often
    owner[flip] = 1 - owner[flip]
    stacks = np.full((games, players), CHIPS, dtype=np.int64)
    won = np.zeros((games, players))
    button = rng.integers(players, size=games)
    played = 0
    while (stacks > 0).sum(axis=1).max() > 1:
        share, ante_share = LEVELS[min(played // hands, len(LEVELS) - 1)]
        bb, ante = max(int(CHIPS * share), 2), int(CHIPS * ante_share)
        alive = stacks > 0
        left = alive.sum(axis=1)
        for n in range(2, players + 1):
            rows = np.nonzero(left == n)[0]
            if not len(rows):
                continue
            seats = np.argsort(~alive[rows], axis=1, kind="stable")[:, :n]      # players left, in seat order
            here = rows[:, None]
            # The button goes to the next player still in, counting from the old button.
            place = ((seats - button[rows, None] - 1) % players).argmin(axis=1)
            before = stacks[here, seats]
            level = np.zeros(9)
            level[:n] = prizes[:n]
            after = one_hand((net_a, net_b), owner[here, seats], before, place, bb, ante, level, rng, device)
            button[rows] = seats[np.arange(len(rows)), place]
            stacks[here, seats] = after
            out = after == 0
            for row in np.nonzero(out.any(axis=1))[0]:
                order = sorted(np.nonzero(out[row])[0], key=lambda k: -before[row, k])
                still = n - len(order)
                for k in order:
                    same = [j for j in order if before[row, j] == before[row, k]]
                    first = still + sum(before[row, j] > before[row, k] for j in order)
                    won[rows[row], seats[row, k]] = prizes[first:first + len(same)].mean()
        played += 1
    won[stacks > 0] = prizes[0]
    mine = (won * (owner == 0)).sum(axis=1) - (owner == 0).sum(axis=1) / players
    seats_each = players / 2
    result = 100 * players * mine / seats_each
    return result.mean(), result.std(ddof=1) / np.sqrt(games), games


def main():
    parser = argparse.ArgumentParser(description="Single-table tournaments between two networks.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--against", required=True)
    parser.add_argument("--players", type=int, nargs="+", default=[9], choices=range(2, 10))
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    opts = parser.parse_args()
    nets = [load(path)[0].eval() for path in (opts.model, opts.against)]
    for n in opts.players:
        with torch.no_grad():
            rate, error, games = play(*nets, players=n, games=opts.games, seed=opts.seed)
        print(f"{n} players: {opts.model} wins {rate:+.1f}% ± {error:.1f} prize money per buy-in ({games:,} tournaments)")


if __name__ == "__main__":
    main()
