"""Matches between two networks, for cash and for prize money, at 2, 6 and 9 players. Takes a few minutes.

    python scripts/duel.py NEW.pt OLD.pt
"""
import sys
from multiprocessing import get_context

import torch

from pokerStats.learn.evaluate import head_to_head
from pokerStats.learn.net import load

GAMES = {"cash": {}, "prize": {"prize_share": 1.0, "ante_share": 1.0, "stack_range": (500, 10000)}}


def match(job) -> str:
    torch.set_num_threads(1)
    new, old, players, game = job
    a, b = load(new)[0].eval(), load(old)[0].eval()
    x, y = head_to_head(a, b, players, tables=2048, hands_per_table=60, **GAMES[game])
    return f"{players} players {game:5}: {(x[0] - y[0]) / 2:+.1f} ± {(x[1] ** 2 + y[1] ** 2) ** 0.5 / 2:.1f} BB/100"


if __name__ == "__main__":
    new, old = sys.argv[1:3]
    with get_context("spawn").Pool(4) as pool:
        for line in pool.imap(match, [(new, old, n, game) for game in GAMES for n in (2, 6, 9)]):
            print(line, flush=True)
