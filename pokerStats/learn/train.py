"""
Train a self-play agent.

    python -m pokerStats.learn.train --players 2 --minutes 10 --out checkpoints/hu_mini.pt
"""

import argparse
import dataclasses
import shutil
from pathlib import Path

from .evaluate import report
from .net import load, save
from .selfplay import INPUTS, Config, Trainer
from .think import Thoughts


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
    parser.add_argument("--lr", type=float, default=3e-4, help="learning rate at the start")
    parser.add_argument("--lr-final", type=float, default=3e-5, help="learning rate at the end")
    parser.add_argument("--entropy", type=float, default=0.05, help="exploration bonus at the start")
    parser.add_argument("--entropy-final", type=float, default=0.01, help="exploration bonus at the end")
    parser.add_argument("--pool", type=float, default=0.0,
                        help="share of tables played against a past version of itself (the rest: current vs current)")
    parser.add_argument("--station", type=float, default=0.0,
                        help="share of tables against an always-call player (0 = pure self-play)")
    parser.add_argument("--resume", default=None, metavar="CHECKPOINT", help="continue a run where it stopped (or start from the weights of an older file)")
    parser.add_argument("--weights-only", action="store_true",
                        help="with --resume: keep the weights but start the schedule again")
    parser.add_argument("--keep-every", type=float, default=0.0, metavar="MINUTES",
                        help="also keep a dated copy of the network this often")
    parser.add_argument("--thoughts", default=None, metavar="FOLDER",
                        help="also learn from solved decisions in this folder (pokerStats.learn.think)")
    parser.add_argument("--thought-coef", type=float, default=0.5)
    parser.add_argument("--other-cards", type=int, default=0, metavar="N",
                        help="take card luck out of the reward by comparing each flop, turn and river with N others")
    parser.add_argument("--preflop-carry", type=float, default=1.0, metavar="SHARE",
                        help="judge play before the flop mostly by the value of the flop it reaches (1 = by the final result)")
    parser.add_argument("--later-carry", type=float, default=1.0, metavar="SHARE", help="the same for the flop and the turn")
    parser.add_argument("--options", type=float, default=0.0, metavar="SHARE",
                        help="before the flop, try every option at least this often; fades out by 60%% of the run")
    parser.add_argument("--reading", type=float, default=0.0, metavar="WEIGHT",
                        help="also learn to guess the opponent's strength from their betting")
    parser.add_argument("--reward-share", type=float, default=1.0,
                        help="weight of won and lost chips on the streets that solved hands teach (1 = as everywhere else)")
    parser.add_argument("--taught-street", type=int, default=2, choices=(1, 2, 3), help="first street solved hands teach")
    parser.add_argument("--judge", action="store_true", help="value every action for every seat, for less noisy lessons")
    parser.add_argument("--anchor", type=float, default=0.0,
                        help="pull towards a slow average of itself, which stops self-play from circling (try 0.2)")
    parser.add_argument("--anchor-decay", type=float, default=0.997)
    parser.add_argument("--clip", type=float, default=0.2, help="how far one update may move an action's odds")
    parser.add_argument("--pot-scale", type=float, default=0.0,
                        help="divide each decision's advantage by its pot to this power (0 = not at all)")
    parser.add_argument("--all-formats", action="store_true",
                        help="antes, 5-300 BB stacks, prize money and opponents with habits")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-report", action="store_true", help="skip the matches against simple bots at the end (over ten minutes for all sizes)")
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
                 blocks=opts.blocks, lr=opts.lr, lr_final=opts.lr_final, entropy=opts.entropy, pot_scale=opts.pot_scale, judge=opts.judge, anchor=opts.anchor, anchor_decay=opts.anchor_decay, clip=opts.clip, thought_coef=opts.thought_coef, reward_share=opts.reward_share, options=opts.options, other_cards=opts.other_cards, reading=opts.reading, preflop_carry=opts.preflop_carry, later_carry=opts.later_carry, taught_street=opts.taught_street, entropy_final=opts.entropy_final, pool_fraction=opts.pool, station_fraction=opts.station, device=opts.device, seed=opts.seed)
    if opts.all_formats:
        cfg.stack_bb, cfg.ante_share, cfg.prize_share, cfg.style_share = (5, 300), 0.5, 0.35, 0.4
    if opts.resume:
        saved, extra = load(opts.resume)
        cfg.seed += extra.get("updates", 0)   # new deals, not the ones already played
        cfg.width, cfg.blocks = saved.config["width"], saved.config["blocks"]
    trainer = Trainer(cfg)
    if opts.resume:
        trainer.net.load_state_dict(saved.state_dict())
        if trainer.judge:
            trainer.judge.start_from(saved)
        if trainer.slow:
            trainer.slow.load_state_dict(saved.state_dict())
        trainer.hands = extra.get("hands", 0)
        fits = extra.get("trainer", {}).get("inputs") == INPUTS
        if fits and not opts.weights_only:
            trainer.restore(extra["trainer"])
            print(f"continuing at update {trainer.updates}, {trainer.minutes:.0f} minutes in")
    if opts.thoughts:
        trainer.thoughts = Thoughts(opts.thoughts)
    params = sum(p.numel() for p in trainer.net.parameters())
    sizes = ", ".join(f"{count} x {n}-handed" for n, count in trainer.table_counts.items())
    print(f"tables: {sizes} | {params / 1e6:.2f}M parameters | device {trainer.device}")

    def checkpoint(t):
        Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
        save(t.net, opts.out, train=dataclasses.asdict(cfg), hands=t.hands, updates=t.updates, players=players,
             trainer=t.state())
        if t.slow:        # the average is the network to keep
            out = Path(opts.out)
            save(t.slow, str(out.with_name(f"{out.stem}_avg{out.suffix}")), hands=t.hands, updates=t.updates, players=players)

    kept = trainer.minutes

    def on_log(t):
        nonlocal kept
        checkpoint(t)
        if opts.keep_every and t.minutes - kept >= opts.keep_every:
            kept = t.minutes
            out = Path(opts.out)
            shutil.copy(out, out.with_name(f"{out.stem}_{t.minutes:04.0f}min{out.suffix}"))
        if opts.eval_every and t.updates % opts.eval_every == 0:
            report(t.net, cfg.players, t.device, quick=True)
            t.net.train()

    trainer.train(opts.updates, opts.minutes, on_log=on_log)
    checkpoint(trainer)
    print(f"\ntrained on {trainer.hands:,} hands ({trainer.decisions:,} decisions); saved {opts.out}")
    if not opts.no_report:
        report(trainer.net, cfg.players, trainer.device)


if __name__ == "__main__":
    main()
