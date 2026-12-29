"""Does one network play every format better than another? Prints one line per check.

    python scripts/exam_formats.py NEW OLD
"""
import sys
from multiprocessing import get_context

import torch

from pokerStats.learn.evaluate import head_to_head, versus_simple
from pokerStats.learn.net import load
from pokerStats.learn.tournament import play

HABITS = {"folds too much": (1.5, 0, 0), "calls too much": (0, 1.5, 0), "raises too much": (0, 0, 1.5)}


def check(job):
    torch.set_num_threads(1)
    kind, n, new, old, extra = job
    a, b = load(new)[0].eval(), load(old)[0].eval()
    if kind == "tournament":
        rate, error, games = play(a, b, players=n, games=2000)
        return f"{n} players, whole tournaments: new wins {rate:+.1f}% ± {error:.1f} prize money per buy-in ({games:,})"
    if kind == "habit":
        with_memory, without = (versus_simple(a, a, n, 1024, 100, lean=HABITS[extra], remember=r) for r in (True, False))
        gain = with_memory[0] - without[0]
        error = (with_memory[1] ** 2 + without[1] ** 2) ** 0.5
        return f"{n} players, opponents who {extra.replace('s too', ' too')}: memory adds {gain:+.1f} ± {error:.1f} BB/100"
    formats = {"cash": {}, "antes": {"ante_share": 1.0}, "5-20 BB": {"stack_range": (500, 2000)},
               "200-300 BB": {"stack_range": (20000, 30000)},
               "prize money": {"prize_share": 1.0, "ante_share": 1.0, "stack_range": (500, 10000)}}[extra]
    x, y = head_to_head(a, b, n, hands_per_table=30, **formats)
    return (f"{n} players, {extra}: new {(x[0] - y[0]) / 2:+.1f} ± {(x[1] ** 2 + y[1] ** 2) ** 0.5 / 2:.1f} BB/100")


def main():
    new, old = sys.argv[1:3]
    jobs = [("match", n, new, old, "cash") for n in range(2, 10)]
    jobs += [("match", n, new, old, f) for f in ("antes", "5-20 BB", "200-300 BB", "prize money") for n in (2, 6, 9)]
    jobs += [("tournament", n, new, old, None) for n in (6, 9)] + [("habit", 2, new, old, h) for h in HABITS]
    with get_context("spawn").Pool(4) as pool:
        for line in pool.imap(check, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
