"""Watches a training run: scores it against a reference network, keeps the strongest version, and
stops the run if it is clearly losing ground.

    python scripts/referee.py --run checkpoints/x.pt --reference models/all_sizes_9.pt --every 30 --pid 1234
"""
import argparse
import json
import os
import shutil
import signal
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from pokerStats.learn.evaluate import head_to_head
from pokerStats.learn.leaks import measure
from pokerStats.learn.net import load

# Cash heads-up and 6-handed, and 6-handed for prize money with antes and 5-100 BB.
GAMES = [(2, {}), (6, {}), (6, {"prize_share": 1.0, "ante_share": 1.0, "stack_range": (500, 10000)})]


def score(job) -> tuple:
    torch.set_num_threads(1)
    run, reference, (players, formats), tables = job
    a, b = load(run)[0].eval(), load(reference)[0].eval()
    x, y = head_to_head(a, b, players, tables=tables, hands_per_table=60, **formats)
    return (x[0] - y[0]) / 2, (x[1] ** 2 + y[1] ** 2) ** 0.5 / 2


def judge(history: list, floor: float) -> bool:
    """Stop when the last two scores are both below `floor` by more than two standard errors."""
    return len(history) >= 2 and all(mean + 2 * error < floor for mean, error in history[-2:])


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    parser = argparse.ArgumentParser(description="Score a training run against a reference while it trains.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--pid", type=int, required=True, help="the training process")
    parser.add_argument("--every", type=float, default=30, help="minutes between checks")
    parser.add_argument("--floor", type=float, default=-10, help="stop below this average score (BB/100)")
    parser.add_argument("--tables", type=int, default=2048)
    parser.add_argument("--spots", default=None, help="also report the river leak on the first 100 of these spots")
    opts = parser.parse_args()
    run = Path(opts.run)
    snapshot, best_path = run.with_name(f"{run.stem}_checking.pt"), run.with_name(f"{run.stem}_best.pt")
    history, best = [], None
    while True:
        end = time.time() + 60 * opts.every
        while time.time() < end and alive(opts.pid):
            time.sleep(5)
        running = alive(opts.pid)
        shutil.copy(run, snapshot)
        with get_context("spawn").Pool(len(GAMES)) as pool:
            parts = pool.map(score, [(str(snapshot), opts.reference, game, opts.tables) for game in GAMES])
        mean = sum(p[0] for p in parts) / len(parts)
        error = sum(p[1] ** 2 for p in parts) ** 0.5 / len(parts)
        history.append((mean, error))
        note = ""
        if best is None or mean > best:
            best, note = mean, "  best so far, kept"
            shutil.copy(snapshot, best_path)
        each = ", ".join(f"{name} {m:+.1f} ± {e:.1f}" for name, (m, e) in zip(("cash 2", "cash 6", "prize 6"), parts))
        if opts.spots:
            leaks = measure([str(snapshot)], json.loads(Path(opts.spots).read_text())[:100], workers=3)
            note = f" | river leak {100 * np.nanmean(leaks):.1f}% of the pot{note}"
        hands = load(str(snapshot))[1].get("hands", 0) / 1e6
        print(f"{time.strftime('%H:%M')} | {hands:.1f}M hands | average {mean:+.1f} ± {error:.1f} | {each}{note}", flush=True)
        if not running:
            return
        if judge(history, opts.floor):
            print("losing ground twice in a row: stopping the run", flush=True)
            os.kill(opts.pid, signal.SIGTERM)
            return


if __name__ == "__main__":
    main()
