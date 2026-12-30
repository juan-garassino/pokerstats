"""
What each hand is worth when the flop betting ends, learned from solved turns.

    python -m pokerStats.learn.leaf collect --model checkpoints/all_sizes_9.pt --minutes 60 --workers 3
    python -m pokerStats.learn.leaf train --out checkpoints/leaf.pt

Solving the flop all the way to the river is too slow, so flop search stops where the turn is dealt
and asks this network. `collect` lets the policy network play itself up to the turn, solves the turn
for both ranges, and keeps every hand's value. One turn card is solved per spot; the network learns
the average over turn cards because its inputs do not include the card.
"""

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import pokerengine
from .net import load
from .search import COMBOS, SearchAgent

INPUTS = 25   # must match engine/src/flop.rs


class LeafNet(nn.Module):
    def __init__(self, width: int = 64):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(INPUTS, width), nn.Linear(width, width), nn.Linear(width, 1)])
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        """Value in pots; the first input is the hand's all-in odds, from -1 to 1."""
        h = torch.relu(self.layers[1](torch.relu(self.layers[0](x))))
        return x[:, 0] / 2 + self.layers[2](h).squeeze(-1)

    def engine(self):
        """The same network inside the solver."""
        return pokerengine.LeafNet([layer.weight.detach().cpu().numpy().T.astype(np.float32).copy() for layer in self.layers],
                                   [layer.bias.detach().cpu().tolist() for layer in self.layers])


def save_leaf(net: LeafNet, path: str, **extra):
    torch.save({"width": net.layers[0].out_features, "state": net.state_dict(), **extra}, path)


def load_leaf(path: str) -> LeafNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = LeafNet(ckpt["width"])
    net.load_state_dict(ckpt["state"])
    return net


class _Tracker(SearchAgent):
    """Keeps the ranges as they stand when the flop betting ends, before the turn card is known."""

    def _start_street(self):
        self.before_card = self.ranges.copy()
        super()._start_street()


def reshape(ranges: np.ndarray, strength: np.ndarray, rng) -> np.ndarray:
    """Ranges the solver may meet but the policy network would not produce: stronger, weaker,
    middling or split between strong and weak."""
    out = ranges.copy()
    for seat in (0, 1):
        if rng.random() < 0.5:
            slope, bend, centre = rng.normal(0, 4), rng.normal(0, 8), rng.random()
            tilt = slope * strength + bend * (strength - centre) ** 2
            out[seat] *= np.exp(np.clip(tilt - tilt.max(), -12, 0))
    return out / out.sum(axis=1, keepdims=True)


def spot(net, rng, rounds: int):
    """One solved turn, or None if the hand ended before it."""
    deck = [int(c) for c in rng.permutation(52)[:9]]
    stack = int(100 * np.exp(rng.uniform(np.log(20), np.log(200))))
    agents = [_Tracker(net, seat, seed=int(rng.integers(2 ** 31))) for seat in (0, 1)]
    for agent in agents:
        agent.new_hand([stack] * 2, deck, int(rng.integers(2)) if agent is agents[0] else agents[0].game.button, 50, 100)
    game = agents[0].game
    while not game.done and game.street < 2:
        move = agents[game.to_act].act()
        for agent in agents:
            agent.observe(*move)
    if game.done or min(game.stacks) == 0:
        return None
    ranges = agents[0].before_card
    flop = pokerengine.Flop(deck[4:7])
    depth = min(game.stacks) / game.pot
    if rng.random() < 0.7:
        strength = np.zeros(len(COMBOS))
        strength[flop.hands] = flop.inputs(ranges, depth, 0)[0][:flop.equity().shape[0], 2]
        ranges = reshape(ranges, strength, rng).astype(np.float32)
    turn = ranges * ~(COMBOS == deck[7]).any(axis=1)
    if min(turn.sum(axis=1)) <= 1e-6:
        return None
    solver = pokerengine.Solver(game, turn, bets=[0.5, 1.0], raises=[1.0])
    solver.run(rounds)
    return {"flop": deck[4:7], "turn": deck[7], "depth": depth, "first": game.to_act,
            "ranges": ranges.astype(np.float32), "value": (solver.values() / game.pot).astype(np.float16)}


def _collect(job: tuple) -> int:
    model, folder, seed, minutes, rounds = job
    torch.set_num_threads(1)
    net, _ = load(model)
    rng = np.random.default_rng(seed)
    end, total = time.time() + 60 * minutes, 0
    while time.time() < end:
        found = []
        chunk = time.time() + 120
        while time.time() < min(chunk, end):
            try:
                one = spot(net, rng, rounds)
            except ValueError:      # the two ranges block each other completely
                continue
            if one:
                found.append(one)
        if found:
            keys = found[0].keys()
            path = Path(folder) / f"{seed}_{time.time_ns()}.npz"
            np.savez(path, **{k: np.stack([f[k] for f in found]) for k in keys})
            total += len(found)
    return total


def collect(model: str, folder: str, minutes: float, workers: int, seed: int = 0, rounds: int = 40) -> int:
    os.environ["RAYON_NUM_THREADS"] = "1"
    Path(folder).mkdir(parents=True, exist_ok=True)
    jobs = [(model, folder, seed + k, minutes, rounds) for k in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        return sum(pool.map(_collect, jobs))


def read(folder: str) -> list:
    """Every collected spot as (inputs, target, weight), two seats of 1176 hands each."""
    spots = []
    for path in sorted(Path(folder).glob("*.npz")):
        data = np.load(path)
        for k in range(len(data["turn"])):
            flop = pokerengine.Flop(data["flop"][k].tolist())
            hands = np.array(flop.hands)
            ranges = data["ranges"][k]
            x, faced = flop.inputs(ranges, float(data["depth"][k]), int(data["first"][k]))
            ok = ~(COMBOS[hands] == data["turn"][k]).any(axis=1) & (faced > 1e-4)
            likely = ranges[:, hands] * faced
            likely /= np.maximum(likely.sum(axis=1, keepdims=True), 1e-12)
            # Mostly the hands that are really held, but the solver needs a fair value for all.
            weight = (0.6 * likely + 0.4 / len(hands)) * ok
            spots.append((x, data["value"][k][:, hands].astype(np.float32).reshape(-1), weight.reshape(-1).astype(np.float32)))
    return spots


def error(net, spots) -> tuple:
    """Root mean square error per hand in pots: this network, and plain all-in odds."""
    x, y, w = (torch.from_numpy(np.concatenate(part)) for part in zip(*spots))
    with torch.no_grad():
        score = lambda v: float(((w * (v - y) ** 2).sum() / w.sum()).sqrt())
        return score(net(x)), score(x[:, 0] / 2)


def train(folder: str, out: str, epochs: int = 40, width: int = 64, seed: int = 0) -> tuple:
    torch.manual_seed(seed)
    spots = read(folder)
    held = max(len(spots) // 10, 1)
    order = np.random.default_rng(seed).permutation(len(spots))
    test, rest = [spots[k] for k in order[:held]], [spots[k] for k in order[held:]]
    x, y, w = (torch.from_numpy(np.concatenate(part)) for part in zip(*rest))
    w = w / w.mean()
    net = LeafNet(width)
    batch = 8192
    steps = epochs * (len(x) // batch + 1)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        rows = torch.randint(len(x), (batch,))
        loss = (w[rows] * nn.functional.smooth_l1_loss(net(x[rows]), y[rows], reduction="none")).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    ours, odds = error(net, test)
    save_leaf(net, out, spots=len(spots), error=ours)
    print(f"{len(rest):,} spots; on {held:,} unseen spots a hand's value is off by {ours:.3f} pots "
          f"(all-in odds alone: {odds:.3f}); saved {out}")
    return ours, odds


def main():
    parser = argparse.ArgumentParser(description="Learn what hands are worth at the end of the flop.")
    parser.add_argument("step", choices=("collect", "train"))
    parser.add_argument("--model", help="policy network that plays the hands (collect)")
    parser.add_argument("--data", default="checkpoints/leaf_data")
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0, help="use a new one each time you collect more")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--out", default="checkpoints/leaf.pt")
    opts = parser.parse_args()
    if opts.step == "collect":
        if not opts.model:
            parser.error("collect needs --model")
        print(f"{collect(opts.model, opts.data, opts.minutes, opts.workers, opts.seed):,} spots collected in {opts.data}")
    else:
        train(opts.data, opts.out, opts.epochs, opts.width)


if __name__ == "__main__":
    main()
