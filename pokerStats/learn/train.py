"""
Train a self-play agent.

    python -m pokerStats.learn.train --players 2 --minutes 10 --out checkpoints/hu_mini.pt
"""

import argparse
import dataclasses
from pathlib import Path

from .evaluate import report
from .net import load, save
from .selfplay import Config, Trainer


def main():
    parser = argparse.ArgumentParser(description="Self-play PPO on the Rust engine.")
    parser.add_argument("--players", type=int, nargs="+", default=[2], choices=range(2, 10),
                        help="table size; several sizes train one network on all of them")
    parser.add_argument("--mix", type=float, nargs="+", default=None,
                        help="share of tables per size, in the order of --players (default: built-in mix)")
    parser.add_argument("--minutes", type=float, default=0.0)
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--tables", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--entropy", type=float, default=0.02, help="exploration bonus at the start")
    parser.add_argument("--entropy-final", type=float, default=0.003, help="exploration bonus at the end")
    parser.add_argument("--pool", type=float, default=0.2,
                        help="share of tables played against a past version of itself (the rest: current vs current)")
    parser.add_argument("--station", type=float, default=0.0,
                        help="share of tables against an always-call player (0 = pure self-play)")
    parser.add_argument("--resume", default=None, metavar="CHECKPOINT", help="continue from saved weights")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=0, help="quick check every N updates (0 = only at the end)")
    parser.add_argument("--out", default="checkpoints/selfplay.pt")
    opts = parser.parse_args()
    if not opts.minutes and not opts.updates:
        parser.error("give --minutes and/or --updates")

    players = sorted(set(opts.players))
    if opts.mix and len(opts.mix) != len(players):
        parser.error("--mix needs one number per table size")
    mix = dict(zip(players, opts.mix)) if opts.mix else None
    cfg = Config(players=players[0] if len(players) == 1 else players, mix=mix, tables=opts.tables, steps=opts.steps, width=opts.width,
                 blocks=opts.blocks, lr=opts.lr, entropy=opts.entropy, entropy_final=opts.entropy_final, pool_fraction=opts.pool, station_fraction=opts.station, device=opts.device, seed=opts.seed)
    if opts.resume:
        saved, extra = load(opts.resume)
        cfg.width, cfg.blocks = saved.config["width"], saved.config["blocks"]
    trainer = Trainer(cfg)
    if opts.resume:
        trainer.net.load_state_dict(saved.state_dict())
        trainer.hands = extra.get("hands", 0)
    params = sum(p.numel() for p in trainer.net.parameters())
    sizes = ", ".join(f"{count} x {n}-handed" for n, count in trainer.table_counts.items())
    print(f"tables: {sizes} | {params / 1e6:.2f}M parameters | device {trainer.device}")

    def checkpoint(t):
        Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
        save(t.net, opts.out, train=dataclasses.asdict(cfg), hands=t.hands, updates=t.updates, players=players)

    def on_log(t):
        checkpoint(t)
        if opts.eval_every and t.updates % opts.eval_every == 0:
            report(t.net, cfg.players, t.device, quick=True)
            t.net.train()

    trainer.train(opts.updates, opts.minutes, on_log=on_log)
    checkpoint(trainer)
    print(f"\ntrained on {trainer.hands:,} hands ({trainer.decisions:,} decisions); saved {opts.out}")
    report(trainer.net, cfg.players, trainer.device)


if __name__ == "__main__":
    main()
