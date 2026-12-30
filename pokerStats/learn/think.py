"""
Learning from its own thinking: the network plays itself, the solver works out the flop, turn or river of
hands that got down to two players, and the network is then trained to play straight away what the solver
worked out.

    python -m pokerStats.learn.think --model checkpoints/x.pt --leaf models/leaf.pt --out checkpoints/thoughts --minutes 30
    python -m pokerStats.learn.train ... --thoughts checkpoints/thoughts

One solve gives the balanced play for every decision of the street and all hands a player could hold, not
just the line and the cards that came up, so it yields many lessons. Hands are drawn in proportion to how
likely they are to be held there. The flop needs the network from `leaf.py`.
"""

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch

import pokerengine

from .actions import N_ACTIONS, legal_bands, to_engine
from .agent import NetAgent
from .envs import DEFAULT_MIX
from .net import OBS_KEYS, load, to_tensors
from .search import COMBOS, NAMES, SearchAgent, _leaf, band_of
from .search import _odds as search_odds

HANDS = 128         # hands kept per decision; a perfect opponent attacks the ones left out
SLIP = 0.02         # how often players act at random while solving, so odd bets are answered well too
TABLES = 192        # hands played at once when looking for situations to solve
SHARES = {3: 0.2, 2: 0.5, 1: 0.3}        # solving time by street: river, turn, flop
STUDY_ROUNDS = {3: 100, 2: 40, 1: 60}
REACHED = 1e-5      # decisions both players reach less often than this, slips included, are not worth a lesson
MIX = {5: 0.5, 4: 0.25, 3: 0.25}         # share of training lessons by cards on the board: river, turn, flop
KEYS = [k for k in OBS_KEYS if k != "opp_hole"]


@torch.no_grad()
def situations(net, rng, stray: float = 0.02) -> list:
    """Cash hands of self-play, many at once: dicts with the deal and every action. A few actions are
    random, so the lessons also cover play the network rarely chooses."""
    n = int(rng.choice(list(DEFAULT_MIX), p=np.array(list(DEFAULT_MIX.values())) / sum(DEFAULT_MIX.values())))
    stack = (100 * np.exp(rng.uniform(np.log(5), np.log(300), TABLES))).astype(np.int64)
    antes = np.where(rng.random(TABLES) < 0.4, rng.integers(5, 26, TABLES), 0).astype(np.int64)
    decks = np.argsort(rng.random((TABLES, 52)), axis=1)[:, :2 * n + 5].astype(np.int64)
    buttons = rng.integers(n, size=TABLES).astype(np.int64)
    env = pokerengine.BatchEnv(TABLES, n, 10_000, 50, 100, seed=int(rng.integers(2 ** 31)))
    env.reset(stacks=np.repeat(stack[:, None], n, axis=1), decks=decks, buttons=buttons, antes=antes)
    played = [[] for _ in range(TABLES)]
    while True:
        obs = env.encode()
        rows = np.nonzero(obs["active"])[0]
        if not len(rows):
            break
        mask, lo, hi = legal_bands(obs)
        logp, _ = net(to_tensors(obs, "cpu", rows), torch.from_numpy(mask[rows]), with_value=False)
        odd = torch.from_numpy(rng.random(len(rows)) < stray)
        chance = torch.where(odd[:, None], torch.from_numpy(mask[rows]).float(), logp.exp())
        action = np.ones(TABLES, dtype=np.int64)
        action[rows] = torch.multinomial(chance, 1)[:, 0].numpy()
        kind, amount = to_engine(action, obs, lo, hi, rng)
        for t in rows:
            played[t].append((int(kind[t]), int(amount[t]) if kind[t] == 2 else 0))
        env.step(kind, amount, auto_reset=False)
    return [{"stacks": [int(stack[t])] * n, "deck": decks[t].tolist(), "button": int(buttons[t]), "ante": int(antes[t]),
             "actions": played[t]} for t in range(TABLES)]


def start_of(spot: dict, street: int):
    """The actions before `street` if it starts with two players who can still bet, otherwise None."""
    game = pokerengine.Game(spot["stacks"], spot["deck"], spot["button"], 50, 100, spot["ante"])
    for k, (kind, amount) in enumerate(spot["actions"]):
        [game.fold, game.check_call, lambda: game.raise_to(amount)][kind]()
        if game.done:
            return None
        if game.street == street:
            return spot["actions"][:k + 1] if sum(not out for out in game.folded) == 2 else None
    return None


def any_sizes(rng) -> dict:
    """Bet and raise sizes for one solve, in pots: a small, a medium and a large bet, one raise, sometimes a third raise
    before only all-in is left. Different every time, so the network learns to use and to answer any size."""
    draw = lambda low, high: float(np.exp(rng.uniform(np.log(low), np.log(high))))
    return {"bets": [draw(.2, .45), draw(.5, 1), draw(1.1, 2.5)], "raises": [draw(.4, 1.3)], "later_bets": [draw(.4, 1.2)],
            "max_raises": int(rng.choice([2, 3], p=[.7, .3]))}


def study(net, spot: dict, before: list, rng, iterations=None, leaf=None, sizes: dict = None) -> list:
    """Solve a street and return a lesson for every decision in it that balanced play can reach, whether
    or not it was played this time."""
    deal = (spot["stacks"], spot["deck"], spot["button"], 50, 100, spot["ante"])
    reader = SearchAgent(net, 0, first_street=9)         # follows both ranges, never solves
    reader.new_hand(*deal)
    for kind, amount in before:
        reader.observe(NAMES[kind], amount)
    street = reader.game.street
    ranges = reader.ranges[reader.live]
    solver = pokerengine.Solver(reader.root, ranges, leaf=leaf if street == 1 else None, **(sizes or {}))
    solver.run(iterations or STUDY_ROUNDS[street], slip=SLIP)
    ranges = ranges / ranges.sum(axis=1, keepdims=True)
    out, todo = [], [((), ranges)]
    while todo:
        path, reach = todo.pop()
        found = solver.strategy(list(path))
        if found is None:
            continue
        seat, actions, probs = found
        me = reader.live.index(seat)
        for k, action in enumerate(actions):
            after = reach.copy()
            after[me] *= (1 - SLIP) * probs[k] + SLIP / len(actions)
            todo.append(((*path, tuple(action)), after))
        if reach[0].sum() * reach[1].sum() < REACHED:
            continue
        held = probs.sum(axis=0) > 0.5
        weight = reach[me] * held
        if weight.sum() <= 0:
            continue
        here = NetAgent(net, 0)
        here.new_hand(*deal)
        for kind, amount in [*before, *path]:
            here.observe(NAMES[kind], amount)
        out.append(lesson(here.env.encode(), actions, probs, weight, held, rng))
    return out


def lesson(obs: dict, actions: list, probs: np.ndarray, weight: np.ndarray, held: np.ndarray, rng) -> dict:
    """One decision: network inputs, and for some hands the solver's probabilities over the 14 actions."""
    mask, _, hi = legal_bands(obs)
    # Mostly likely hands, some of the others, so the network has an answer for every hand.
    weight = 0.6 * weight.astype(np.float64) / weight.sum() + 0.4 * held / held.sum()
    # Every hand once if they fit; `replace` only when fewer are possible.
    rows = rng.choice(len(COMBOS), HANDS, p=weight / weight.sum(), replace=(weight > 0).sum() < HANDS)
    target = np.zeros((HANDS, N_ACTIONS), dtype=np.float32)
    for (kind, amount), p in zip(actions, probs[:, rows]):
        target[:, band_of(kind, amount, obs, hi)] += p
    # The situation is stored once; the hands (1, HANDS, 2) and answers (1, HANDS, 14) belong to it.
    # Shares are kept in steps of 1/255.
    small = lambda x: np.round(255 * x)[None].astype(np.uint8)
    out = {key: obs[key][:1].astype(np.float16) if obs[key].dtype == np.float32 else obs[key][:1] for key in KEYS if key != "hole"}
    out["mask"] = mask[:1]
    out["hole"] = COMBOS[rows][None].astype(np.int8)
    out["target"] = small(target / target.sum(axis=1, keepdims=True))
    out["odds"] = small(search_odds(tuple(int(c) for c in obs["board"][0]))[0][rows])
    return out


def _work(job: tuple) -> dict:
    model, folder, seed, minutes, shares, leaf, free = job
    torch.set_num_threads(1)
    net = load(model)[0].eval()
    values = _leaf(leaf)
    rng = np.random.default_rng(seed)
    end, total = time.time() + 60 * minutes, {street: 0 for street in shares}
    spent = {street: 0.0 for street in shares}
    waiting = {street: [] for street in shares}
    while time.time() < end:
        found, chunk = [], time.time() + 60
        while time.time() < min(chunk, end):
            street = min(shares, key=lambda s: spent[s] / shares[s])        # the one most behind its share of time
            if not waiting[street]:
                for spot in situations(net, rng):
                    for s in shares:
                        before = start_of(spot, s) if len(waiting[s]) < 200 else None
                        if before is not None:
                            waiting[s].append((spot, before))
                continue
            start = time.time()
            try:
                more = study(net, *waiting[street].pop(), rng, leaf=values, sizes=any_sizes(rng) if rng.random() < free else None)
            except ValueError:      # the two ranges block each other completely
                more = []
            spent[street] += time.time() - start
            total[street] += len(more)
            found += more
        if found:
            name = f"{seed}_{time.time_ns()}"
            partial = Path(folder) / f"{name}.part"
            with open(partial, "wb") as file:
                np.savez_compressed(file, **{k: np.concatenate([f[k] for f in found]) for k in found[0]})
            partial.rename(Path(folder) / f"{name}.npz")
    return total


def think(model: str, folder: str, minutes: float, workers: int = 4, seed: int = 0, shares: dict = None, leaf: str = None,
          free_sizes: float = 0.0) -> dict:
    """Returns how many decisions were solved on each street. `shares` splits the solving time over streets
    (3 river, 2 turn, 1 flop); the flop needs `leaf`. `free_sizes` is the share of solves with other bet sizes."""
    shares = {s: x for s, x in (shares or SHARES).items() if x > 0 and (s > 1 or leaf)}
    os.environ["RAYON_NUM_THREADS"] = "1"
    Path(folder).mkdir(parents=True, exist_ok=True)
    jobs = [(model, folder, seed * 1000 + k, minutes, shares, leaf, free_sizes) for k in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        done = pool.map(_work, jobs)
    return {street: sum(d[street] for d in done) for street in shares}


class Thoughts:
    """The newest `keep` solved decisions in a folder; picks up new files while training runs."""

    def __init__(self, folder: str, keep: int = 600_000, seed: int = 0):
        self.folder, self.keep, self.rng = Path(folder), keep, np.random.default_rng(seed)
        self.seen, self.data = set(), None

    def refresh(self) -> int:
        """Load new files; returns how many lessons are available."""
        new = sorted((p for p in self.folder.glob("*.npz") if p not in self.seen), key=lambda p: -p.stat().st_mtime)
        parts, count = [], 0
        for path in new:                     # newest first, until there are enough
            self.seen.add(path)
            if count < self.keep:
                with np.load(path) as file:
                    parts.append({k: file[k] for k in file.files})
                count += len(parts[-1]["target"])
        if parts:
            parts += [self.data] if self.data else []
            self.data = {k: np.concatenate([p[k] for p in parts])[:self.keep] for k in parts[0]}
        return 0 if self.data is None else self.data["target"].shape[0] * self.data["target"].shape[1]

    def batch(self, size: int, device) -> dict:
        # River solves are quick and would crowd out the other streets.
        cards = (self.data["board"] >= 0).sum(axis=1)
        streets = [(np.nonzero(cards == n)[0], share) for n, share in MIX.items() if (cards == n).any()]
        total = sum(share for _, share in streets)
        counts = [int(size * share / total) for _, share in streets]
        counts[0] += size - sum(counts)
        rows = np.concatenate([self.rng.choice(rows, n) for (rows, _), n in zip(streets, counts)])
        hands = self.rng.integers(self.data["target"].shape[1], size=size)
        out = {k: torch.from_numpy(v[rows, hands] if k in ("hole", "target", "odds") else v[rows]).to(device)
               for k, v in self.data.items()}
        for key in ("target", "odds", "seats", "globals", "hist_f"):
            out[key] = out[key].float()
        out["odds"] /= 255
        out["target"] = out["target"] / out["target"].sum(dim=1, keepdim=True)
        for key in ("hole", "board", "hist_code"):
            out[key] = out[key].long()
        out["share"] = torch.zeros(size, device=device)
        out["opp_hole"] = torch.full((size, 8, 2), -1, device=device)
        return out


def distance(net, batch: dict) -> torch.Tensor:
    """How far the network's play is from the solver's (KL divergence, in nats)."""
    logp, _ = net(batch, batch["mask"], with_value=False)
    target = batch["target"]
    return (target * (target.clamp(min=1e-8).log() - logp.clamp(min=-30))).sum(dim=1).mean()


def main():
    parser = argparse.ArgumentParser(description="Solve turns and rivers from self-play, as lessons for training.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default="checkpoints/thoughts")
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shares", type=float, nargs=3, default=[SHARES[1], SHARES[2], SHARES[3]], metavar=("FLOP", "TURN", "RIVER"),
                        help="how to split the solving time")
    parser.add_argument("--free-sizes", type=float, default=0.0, metavar="SHARE", help="share of solves with bet sizes drawn at random")
    parser.add_argument("--leaf", default=None, help="network from pokerStats.learn.leaf, needed for the flop")
    parser.add_argument("--seed", type=int, default=0, help="use a new one each time you collect more")
    opts = parser.parse_args()
    done = think(opts.model, opts.out, opts.minutes, opts.workers, opts.seed, dict(zip((1, 2, 3), opts.shares)), opts.leaf, opts.free_sizes)
    print(f"decisions solved in {opts.out}: river {done.get(3, 0):,}, turn {done.get(2, 0):,}, flop {done.get(1, 0):,}")


if __name__ == "__main__":
    main()
