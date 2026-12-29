"""Keeps a running average of a network while it trains. Self-play tends to circle around good play;
the average sits nearer the middle and was stronger than the latest version in tests.

    python scripts/average.py --run checkpoints/x.pt --pid 1234     # writes checkpoints/x_avg.pt
"""
import argparse
import time
from pathlib import Path

import torch

from pokerStats.learn.net import load, save
from referee import alive


@torch.no_grad()
def blend(average, latest, decay: float):
    """Move `average` a little towards `latest`, in place."""
    new = latest.state_dict()
    for key, value in average.state_dict().items():
        value.mul_(decay).add_(new[key].to(value.device), alpha=1 - decay)


def main():
    parser = argparse.ArgumentParser(description="Running average of a network while it trains.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--pid", type=int, required=True, help="the training process")
    parser.add_argument("--start", default=None, help="begin from this network instead of the run's current one")
    parser.add_argument("--every", type=float, default=2, help="minutes between versions")
    parser.add_argument("--decay", type=float, default=0.97, help="0.97 every 2 minutes averages about the last hour")
    opts = parser.parse_args()
    run = Path(opts.run)
    out, seen = run.with_name(f"{run.stem}_avg.pt"), 0.0
    average, info = load(opts.start or str(run))
    save(average, str(out), hands=info.get("hands", 0))
    while True:
        running = alive(opts.pid)
        if run.stat().st_mtime > seen:
            seen = run.stat().st_mtime
            latest, info = load(str(run))
            blend(average, latest, opts.decay)
            save(average, str(out), hands=info.get("hands", 0))
        if not running:
            return
        time.sleep(60 * opts.every)


if __name__ == "__main__":
    main()
