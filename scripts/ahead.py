"""What thinking ahead (`pokerStats/learn/imagine.py`) is worth: the same cards and seats played with it and without it.

    python -m scripts.ahead --model A.pt --against B.pt --players 6 --minutes 60

Test against the network itself and against a different one: only beating yourself proves little. The solver is switched off here,
so the difference comes from thinking ahead alone. About ±15 BB/100 needs some 9,000 hands.
"""
import argparse
import time
from multiprocessing import get_context

import numpy as np
import torch

from pokerStats.learn.agent import NetAgent
from pokerStats.learn.net import load
from pokerStats.learn.search import SearchAgent, play

NEVER = 4          # first street the solver may play: none


def work(job) -> tuple:
    opts, seed = job
    torch.set_num_threads(1)
    net, other, n = load(opts.model)[0].eval(), load(opts.against)[0].eval(), opts.players
    rng, results, thoughts, seconds = np.random.default_rng([opts.seed, seed]), [], 0, 0.0
    end = time.time() + 60 * opts.minutes
    while time.time() < end:
        deck = [int(c) for c in rng.permutation(52)[:2 * n + 5]]
        button, me, luck = int(rng.integers(n)), int(rng.integers(n)), int(rng.integers(2 ** 31))
        pair = []
        for thinks in (True, False):
            torch.manual_seed(luck)
            agents = [NetAgent(other, k, seed=[luck, k]) for k in range(n)]
            agents[me] = (SearchAgent(net, me, seed=[luck, me], first_street=NEVER, worlds=opts.worlds, firmness=opts.firmness)
                          if thinks else NetAgent(net, me, seed=[luck, me]))
            pair.append(play(agents, deck, button, 100, 100, me))
            if thinks:
                thoughts, seconds = thoughts + agents[me].thoughts, seconds + agents[me].thinking
        results.append(pair)
    return results, thoughts, seconds


def main():
    parser = argparse.ArgumentParser(description="What thinking ahead is worth.")
    parser.add_argument("--model", default="models/quiet_9.pt")
    parser.add_argument("--against", default="models/all_sizes_9.pt")
    parser.add_argument("--players", type=int, default=6)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--worlds", type=int, default=128, help="imagined deals per decision")
    parser.add_argument("--firmness", type=float, default=0.05, help="lower follows the answer more closely")
    parser.add_argument("--seed", type=int, default=77)
    opts = parser.parse_args()
    with get_context("spawn").Pool(opts.workers) as pool:
        parts = pool.map(work, [(opts, seed) for seed in range(opts.workers)])
    x = 100 * np.array([pair for part in parts for pair in part[0]])
    gain, thoughts = x[:, 0] - x[:, 1], max(sum(part[1] for part in parts), 1)
    print(f"{opts.players} players, {len(x):,} hands: thinking ahead is worth {gain.mean():+.0f} ± {gain.std() / len(x) ** 0.5:.0f} BB/100 "
          f"(with {x[:, 0].mean():+.0f}, without {x[:, 1].mean():+.0f}), {sum(part[2] for part in parts) / thoughts:.2f} s per decision")


if __name__ == "__main__":
    main()
