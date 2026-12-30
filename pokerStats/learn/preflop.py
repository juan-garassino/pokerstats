"""
Exam for play before the flop: which options would have earned more?

    python -m pokerStats.learn.preflop --models A.pt B.pt [--players 6] [--minutes 1]

Real spots from self-play are played again with every option in place of the network's own choice, on the same cards. Hands
that reach a flop with two players are scored by the value of that flop over several boards, which removes most of the luck. Half
of the spots then say which option looks best in which spot, and the other half, never looked at, says what following
that advice would have earned. So a gain here is real: it is what a better player wins from this network before the flop
(at least; the advice is not perfect). 0 is best.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

import pokerengine
from .actions import legal_bands, to_engine
from .net import VALUE_SCALE, load, to_tensors
from .selfplay import board_values, choose

SPOTS, OTHERS = 320, 5
KINDS = ("nobody has bet yet", "facing one raise", "facing a re-raise or more")
RARE = 0.01           # an option chosen less often than this counts as not tried


@torch.no_grad()
def spots(net, players: int, stack: int, rng) -> dict:
    """One random decision before the flop from each of `SPOTS` hands of self-play."""
    decks = np.argsort(rng.random((SPOTS, 52)), axis=1)[:, :2 * players + 5].astype(np.int64)
    buttons = rng.integers(players, size=SPOTS).astype(np.int64)
    env = pokerengine.BatchEnv(SPOTS, players, stack, 50, 100, seed=int(rng.integers(2 ** 31)))
    env.reset(decks=decks, buttons=buttons)
    env.encode()
    kinds, amounts, steps, raises = [], [], [], np.zeros(SPOTS, dtype=np.int64)
    count, chosen, found = np.zeros(SPOTS, dtype=np.int64), np.full(SPOTS, -1), {}
    while True:
        obs = env.encode()
        here = obs["active"] & (obs["board"] < 0).all(axis=1)
        if not here.any():
            break
        rows = np.nonzero(here)[0]
        mask, lo, hi = legal_bands(obs)
        x = to_tensors(obs, "cpu", rows)
        inner = net.features(x)
        logp, _ = net(x, torch.from_numpy(mask[rows]), with_value=False, inner=inner)
        action = np.ones(SPOTS, dtype=np.int64)
        action[rows] = torch.multinomial(logp.exp(), 1)[:, 0].numpy()
        count[rows] += 1
        take = rng.random(len(rows)) < 1 / count[rows]            # every decision of a hand equally likely
        for i in np.nonzero(take)[0]:
            found[rows[i]] = (len(kinds), inner[i].numpy(), logp[i].exp().numpy(), mask[rows[i]], obs["seat"][rows[i]],
                              min(raises[rows[i]], 2), obs["hole"][rows[i]])
        kind, amount = to_engine(action, obs, lo, hi, rng)
        raises += here & (kind == 2)
        kinds.append(kind)
        amounts.append(amount)
        env.step(kind, amount, auto_reset=False)
    tables = np.array(sorted(found))
    at, inner, policy, mask, seat, raised, hole = (np.array(x) for x in zip(*(found[t] for t in tables)))
    return {"decks": decks[tables], "buttons": buttons[tables], "kinds": np.array(kinds)[:, tables], "amounts": np.array(amounts)[:, tables],
            "at": at, "inner": inner, "policy": policy, "mask": mask, "seat": seat, "raised": raised, "hole": hole, "count": count[tables]}


@torch.no_grad()
def try_all(net, found: dict, players: int, stack: int, rng, to_the_end: bool = False) -> np.ndarray:
    """(spots, 14) result in big blinds of the player who decides, for every option; nan where it is not legal.
    `to_the_end` plays every hand out instead of valuing flops: much more luck, but no estimate involved."""
    spot, option = np.nonzero(found["mask"])
    T, hero = len(spot), found["seat"][spot]
    env = pokerengine.BatchEnv(T, players, stack, 50, 100, seed=int(rng.integers(2 ** 31)), ev_samples=32)
    env.reset(decks=found["decks"][spot], buttons=found["buttons"][spot])
    env.encode()
    score, step, at, rows = np.full(T, np.nan), 0, found["at"][spot], np.arange(T)
    while True:
        obs = env.encode()
        done = np.isnan(score) & obs["finished"]
        score[done] = obs["final_payoff"][rows, hero][done]
        seats, first, open_ = obs["seats"], obs["seat"], np.isnan(score) & obs["active"]
        live = (seats[:, :, 0] > 0) & (seats[:, :, 5] == 0)
        place = (hero - first) % players                          # where the player who decides sits, seen from the one to act
        paid = np.expm1(5 * seats[:, :, 4])
        flop = np.nonzero(open_ & ((obs["board"] >= 0).sum(axis=1) == 3) & (live.sum(axis=1) == 2) & live[rows, place])[0]
        if len(flop) and not to_the_end:
            worth = board_values(net, obs, flop, np.zeros(len(flop), dtype=np.int64), OTHERS, rng, "cpu").mean(axis=1) * VALUE_SCALE
            lost = (paid[flop] * ~live[flop] * (seats[flop, :, 0] > 0)).sum(axis=1)     # left behind by those who folded
            score[flop] = np.where(place[flop] == 0, worth, lost - worth)
            open_[flop] = False
        if not np.isnan(score).any():
            break
        mask, lo, hi = legal_bands(obs)
        action, now = np.ones(T, dtype=np.int64), open_ & (step == at)
        action[now] = option[now]
        play = np.nonzero(open_ & (step > at))[0]
        if len(play):
            action[play] = choose(net, obs, mask, play, "cpu", with_value=False)[0]
        kind, amount = to_engine(action, obs, lo, hi, rng)
        gone = open_ & (step >= at) & (first == hero) & (kind == 0)
        score[gone] = -paid[gone, 0]
        again = obs["active"] & (step < at)
        if again.any():
            kind[again], amount[again] = found["kinds"][step][spot[again]], found["amounts"][step][spot[again]]
        env.step(kind, amount, auto_reset=False)
        step += 1
    out = np.full(found["mask"].shape, np.nan)
    out[spot, option] = score
    return out


def advice(x: np.ndarray, gain: np.ndarray, new: np.ndarray, strength: float = 300.0) -> np.ndarray:
    """For new spots, how much more each option should earn than the network's own play, less twice the uncertainty
    of that estimate; learned from (x, gain)."""
    middle, spread = x.mean(axis=0), x.std(axis=0) + 1e-6
    a, b = (np.c_[np.ones(len(z)), (z - middle) / spread] for z in (x, new))
    out = np.full((len(new), gain.shape[1]), -np.inf)
    for k in range(gain.shape[1]):
        ok = ~np.isnan(gain[:, k])
        if ok.sum() > 50:
            # Every result counts the same: giving big losses less weight would make reckless options look good.
            inverse = np.linalg.inv(a[ok].T @ a[ok] + strength * np.eye(a.shape[1]))
            fit = inverse @ (a[ok].T @ gain[ok, k])
            # Luck differs from spot to spot (big pots), so the uncertainty comes from the errors really made.
            errors = a[ok] * (gain[ok, k] - a[ok] @ fit)[:, None]
            doubt = inverse @ (errors.T @ errors) @ inverse
            out[:, k] = b @ fit - 2 * np.sqrt(np.einsum("ij,jk,ik->i", b, doubt, b))
    return out


def left_behind(data: dict) -> tuple:
    """(gain in big blinds per hand of each spot, whether the better option was one the network does not try)."""
    policy, scores = data["policy"], data["scores"]
    own = np.nansum(np.where(policy > 0, policy * scores, 0), axis=1)
    gain = scores - own[:, None]
    suited, ranks = data["hole"][:, 0] % 4 == data["hole"][:, 1] % 4, np.sort(data["hole"] // 4, axis=1)
    cards = np.c_[np.eye(13)[ranks[:, 0]], np.eye(13)[ranks[:, 1]], suited, ranks[:, 0] == ranks[:, 1], suited * ranks.sum(axis=1)]
    x = np.c_[data["inner"], cards, np.eye(3)[data["raised"]]]
    half, better, rare, rows = np.arange(len(x)) % 2 == 0, np.zeros(len(x)), np.zeros(len(x), dtype=bool), np.arange(len(x))
    for a, b in ((half, ~half), (~half, half)):
        told = np.where(data["mask"][b], advice(x[a], gain[a], x[b]), -np.inf)
        best = told.argmax(axis=1)
        go = told.max(axis=1) > 0                                 # otherwise stay with the network's own play
        better[rows[b][go]] = gain[b][go, best[go]]
        rare[rows[b][go]] = policy[b][go, best[go]] < RARE
    return better * data["count"], rare


def _work(job: tuple) -> dict:
    path, players, stack, minutes, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net, rng, parts, end = load(path)[0].eval(), np.random.default_rng(seed), [], time.time() + 60 * minutes
    while time.time() < end or not parts:
        found = spots(net, players, stack, rng)
        found["scores"] = try_all(net, found, players, stack, rng)
        parts.append({k: found[k] for k in ("inner", "policy", "mask", "raised", "hole", "count", "scores")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def exam(model: str, players: int = 6, stack: int = 10_000, minutes: float = 1.0, workers: int = 4) -> tuple:
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_work, [(str(model), players, stack, minutes, seed) for seed in range(workers)])
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return data, *left_behind(data)


def main():
    parser = argparse.ArgumentParser(description="What a better choice before the flop would have earned.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--players", type=int, default=6)
    parser.add_argument("--minutes", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    opts = parser.parse_args()
    for model in opts.models:
        data, better, rare = exam(model, opts.players, minutes=opts.minutes, workers=opts.workers)
        n = len(better)
        show = lambda x: f"{100 * x.mean():5.1f} ± {100 * x.std() / n ** .5:.1f}"
        print(f"\n{Path(model).stem}, {opts.players} players, {n:,} spots: left behind before the flop {show(better)} BB/100")
        print(f"  by options it does not try (under {100 * RARE:.0f}%)  {show(better * rare)}")
        for k, name in enumerate(KINDS):
            print(f"  {name:42} {show(better * (data['raised'] == k))}")


if __name__ == "__main__":
    main()
