"""
Learning from its own thinking: the network plays itself, solves the turn and river (and the flop,
with `--flop-share` and a `--leaf` network), and is then
trained to play straight away what the solver worked out.

    python -m pokerStats.learn.think --model checkpoints/x.pt --out checkpoints/thoughts --minutes 30 --workers 4
    python -m pokerStats.learn.train ... --thoughts checkpoints/thoughts

One solve gives the balanced play for all hands a player could hold, not just the one dealt, so every
decision yields many lessons. Hands are drawn in proportion to how likely they are to be held there.
"""

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch

import pokerengine

from .actions import N_ACTIONS, legal_bands
from .envs import DEFAULT_MIX
from .net import OBS_KEYS, load
from .leaks import to_menu
from .search import COMBOS, SearchAgent, _leaf, band_of

HANDS = 48          # hands kept per decision
KEYS = [k for k in OBS_KEYS if k != "opp_hole"]


def lessons(agent: SearchAgent, rng) -> dict:
    """What the solver would do at the current decision, for hands drawn from the range of the
    player to act: network inputs and target probabilities over the 14 actions."""
    actions, probs = agent.solve()
    obs = agent.env.encode()
    mask, _, hi = legal_bands(obs)
    target = np.zeros((len(COMBOS), N_ACTIONS), dtype=np.float32)
    for (kind, amount), p in zip(actions, probs):
        target[:, band_of(kind, amount, obs, hi)] += p
    # The range at the start of the street, carried along the actions since.
    reach = agent.ranges[agent.game.to_act].astype(np.float64)
    for k, action in enumerate(agent.path):
        seat, options, chances = agent.solver.strategy(agent.path[:k])
        if seat == agent.game.to_act:
            reach = reach * chances[options.index(action)]
    reach *= probs.sum(axis=0) > 0.5
    # What each of the 14 actions gives up against the best one, in pots. Sizes the solver was not
    # offered count as the nearest one that it was.
    worth = agent.solver.action_values(agent.path)
    nearest = to_menu(np.eye(N_ACTIONS, dtype=np.float32) * mask[0], actions, obs)
    cost = (worth.max(axis=0) - worth).T @ nearest / agent.root.pot
    # Mostly likely hands, some of the others, so the network has an answer for every hand.
    reach = 0.8 * reach / max(reach.sum(), 1e-30) + 0.2 * (probs.sum(axis=0) > 0.5) / max((probs.sum(axis=0) > 0.5).sum(), 1)
    rows = rng.choice(len(COMBOS), HANDS, p=reach / reach.sum())
    # The situation is stored once; the hands (1, HANDS, 2) and answers (1, HANDS, 14) belong to it.
    out = {key: obs[key][:1] for key in KEYS if key != "hole"}
    out["mask"] = mask[:1]
    out["hole"] = COMBOS[rows][None].astype(np.int8)
    out["target"] = (target[rows] / target[rows].sum(axis=1, keepdims=True))[None].astype(np.float16)
    out["cost"] = np.minimum(cost[rows], 20)[None].astype(np.float16)
    return out


def one_hand(net, rng, first_street: int, iterations=None, leaf=None) -> list:
    """Self-play of one cash hand; lessons from every decision that was solved."""
    sizes = list(DEFAULT_MIX)
    n = int(rng.choice(sizes, p=np.array(list(DEFAULT_MIX.values())) / sum(DEFAULT_MIX.values())))
    stack = int(100 * np.exp(rng.uniform(np.log(5), np.log(300))))
    ante = int(rng.integers(5, 26)) if rng.random() < 0.4 else 0
    # One mind plays every seat: it sees no cards in its solving, only both ranges.
    mind = SearchAgent(net, 0, seed=int(rng.integers(2 ** 31)), first_street=first_street, iterations=iterations, leaf=leaf)
    deck = [int(c) for c in rng.permutation(52)[:2 * n + 5]]
    mind.new_hand([stack] * n, deck, int(rng.integers(n)), 50, 100, ante=ante)
    out = []
    while not mind.game.done:
        seat = mind.game.to_act
        mind.seat, mind.hole = seat, deck[2 * seat:2 * seat + 2]
        if mind.thinks:
            out.append(lessons(mind, rng))
        mind.observe(*mind.act())
    return out


def _work(job: tuple) -> int:
    model, folder, seed, minutes, turn_share, flop_share, leaf = job
    torch.set_num_threads(1)
    net, _ = load(model)
    values = _leaf(leaf)
    rng = np.random.default_rng(seed)
    end, total = time.time() + 60 * minutes, 0
    while time.time() < end:
        found, chunk = [], time.time() + 60
        while time.time() < min(chunk, end):
            try:
                draw = rng.random()
                street = 1 if draw < flop_share else 2 if draw < flop_share + turn_share else 3
                found += one_hand(net, rng, street, leaf=values)
            except ValueError:      # the two ranges block each other completely
                continue
        if found:
            name = f"{seed}_{time.time_ns()}"
            partial = Path(folder) / f"{name}.part"
            with open(partial, "wb") as file:
                np.savez_compressed(file, **{k: np.concatenate([f[k] for f in found]) for k in found[0]})
            partial.rename(Path(folder) / f"{name}.npz")
            total += len(found)
    return total


def think(model: str, folder: str, minutes: float, workers: int = 4, seed: int = 0, turn_share: float = 0.15,
          flop_share: float = 0.0, leaf: str = None) -> int:
    """Returns how many decisions were solved."""
    if flop_share and not leaf:
        raise ValueError("solving the flop needs a leaf network")
    os.environ["RAYON_NUM_THREADS"] = "1"
    Path(folder).mkdir(parents=True, exist_ok=True)
    jobs = [(model, folder, seed * 1000 + k, minutes, turn_share, flop_share, leaf) for k in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        return sum(pool.map(_work, jobs))


class Thoughts:
    """The newest `keep` solved decisions in a folder; picks up new files while training runs."""

    def __init__(self, folder: str, keep: int = 400_000, seed: int = 0):
        self.folder, self.keep, self.rng = Path(folder), keep, np.random.default_rng(seed)
        self.parts, self.data = {}, None

    def refresh(self) -> int:
        """Load new files; returns how many lessons are available."""
        new = [p for p in sorted(self.folder.glob("*.npz"), key=lambda p: p.stat().st_mtime) if p not in self.parts]
        for path in new:
            with np.load(path) as file:
                part = self.parts[path] = {k: file[k] for k in file.files}
            part.setdefault("cost", np.zeros_like(part["target"]))      # files from before costs were kept
            if "odds" not in part:
                n, hands = part["hole"].shape[:2]
                odds, _ = pokerengine.card_odds(part["hole"].reshape(-1, 2).astype(np.int64),
                                                np.repeat(part["board"], hands, axis=0).astype(np.int64), None)
                part["odds"] = odds.reshape(n, hands, -1).astype(np.float16)
        if new:
            # Newest first until there are enough; older files are emptied but remembered as read.
            room = self.keep
            for path in reversed(self.parts):
                part = self.parts[path]
                self.parts[path] = {k: v[:max(room, 0)] for k, v in part.items()}
                room -= len(part["target"])
            self.data = {k: np.concatenate([p[k] for p in self.parts.values()]) for k in part}
        return 0 if self.data is None else self.data["target"].shape[0] * self.data["target"].shape[1]

    def batch(self, size: int, device) -> dict:
        rows = self.rng.integers(len(self.data["target"]), size=size)
        hands = self.rng.integers(self.data["target"].shape[1], size=size)
        out = {k: torch.from_numpy(v[rows, hands] if k in ("hole", "target", "cost", "odds") else v[rows]).to(device)
               for k, v in self.data.items()}
        out["target"], out["cost"] = out["target"].float(), out["cost"].float()
        out["target"] = out["target"] / out["target"].sum(dim=1, keepdim=True)
        for key in ("hole", "board", "hist_code"):
            out[key] = out[key].long()
        out["odds"], out["share"] = out["odds"].float(), torch.zeros(size, device=device)
        out["opp_hole"] = torch.full((size, 8, 2), -1, device=device)
        return out


def distance(net, batch: dict) -> tuple:
    """How far the network's play is from the solver's (KL divergence, in nats), and what its play
    gives up in these spots, in pots."""
    logp, _ = net(batch, batch["mask"], with_value=False)
    target = batch["target"]
    gap = (target * (target.clamp(min=1e-8).log() - logp.clamp(min=-30))).sum(dim=1).mean()
    return gap, (logp.exp() * batch["cost"]).sum(dim=1).mean()


def main():
    parser = argparse.ArgumentParser(description="Solve turns and rivers from self-play, as lessons for training.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default="checkpoints/thoughts")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--turn-share", type=float, default=0.15, help="share of hands also solved on the turn (slow)")
    parser.add_argument("--flop-share", type=float, default=0.0, help="share of hands solved from the flop on (slowest)")
    parser.add_argument("--leaf", default=None, help="network from pokerStats.learn.leaf, needed for the flop")
    parser.add_argument("--seed", type=int, default=0, help="use a new one each time you collect more")
    opts = parser.parse_args()
    print(f"{think(opts.model, opts.out, opts.minutes, opts.workers, opts.seed, opts.turn_share, opts.flop_share, opts.leaf):,} decisions solved in {opts.out}")


if __name__ == "__main__":
    main()
