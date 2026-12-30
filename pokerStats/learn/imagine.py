"""
Thinking ahead where the solver cannot go: before the flop, and with three or more players still in.

The player deals its opponents hands they could hold, judged only by how they have played, tries every option against
the same imagined deals and plays each one forward with the network. It then leans from the network's own mix towards what
earned more. It leans rather than always taking the best: the answer is noisy, and a player who is always
certain is easy to read. It never looks at anybody's cards.
"""

import numpy as np
import torch

import pokerengine
from .actions import legal_bands, to_engine
from .net import VALUE_SCALE
from .selfplay import board_values, choose

COMBOS = np.array([(lo, hi) for hi in range(52) for lo in range(hi)], dtype=np.int64)   # solver order


@torch.no_grad()
def play_out(net, decks, buttons, stacks, hero, at, kinds, amounts, option, rng, blinds=(50, 100), ante=0, others=5,
             to_the_end=False) -> np.ndarray:
    """(T,) result in big blinds of seat `hero` at each table: the first `at` actions are repeated from `kinds` and `amounts`
    (steps, T), then `option` is taken and the network plays everybody. When a new street starts with two players, hero among
    them, the hand is valued there over several boards, unless `to_the_end`."""
    T, players = decks.shape[0], stacks.shape[1]
    env = pokerengine.BatchEnv(T, players, int(stacks.max()), *blinds, seed=int(rng.integers(2 ** 31)), ev_samples=32)
    env.reset(stacks=stacks, decks=decks, buttons=buttons, antes=np.full(T, ante, dtype=np.int64))
    env.encode()
    score, step, rows, cards = np.full(T, np.nan), 0, np.arange(T), np.zeros(T, dtype=np.int64)
    while True:
        obs = env.encode()
        done = np.isnan(score) & obs["finished"]
        score[done] = obs["final_payoff"][rows, hero][done]
        seats, first, open_ = obs["seats"], obs["seat"], np.isnan(score) & obs["active"]
        live = (seats[:, :, 0] > 0) & (seats[:, :, 5] == 0)
        place = (hero - first) % players                          # where hero sits, seen from the one to act
        paid = np.expm1(5 * seats[:, :, 4])
        before, cards = cards, (obs["board"] >= 0).sum(axis=1)
        new = np.nonzero(open_ & (step > at) & (cards > before) & (live.sum(axis=1) == 2) & live[rows, place])[0]
        if len(new) and not to_the_end:
            worth = board_values(net, obs, new, before[new], others, rng, "cpu").mean(axis=1) * VALUE_SCALE
            lost = (paid[new] * ~live[new] * (seats[new, :, 0] > 0)).sum(axis=1)        # left behind by those who folded
            score[new] = np.where(place[new] == 0, worth, lost - worth)
            open_[new] = False
        if not np.isnan(score).any():
            return score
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
            kind[again], amount[again] = kinds[step][again], amounts[step][again]
        env.step(kind, amount, auto_reset=False)
        step += 1


def deal(ranges: np.ndarray, hero: int, hole, board, worlds: int, rng) -> np.ndarray:
    """(worlds, 2 * players + 5) decks: hero's own cards and the board as known, everything else drawn, each seat's hand
    by its weight in `ranges` (players, 1326). No card is dealt twice."""
    players, rows = len(ranges), np.arange(worlds)
    decks = np.zeros((worlds, 2 * players + 5), dtype=np.int64)
    used = np.zeros((worlds, 53), dtype=bool)
    decks[:, 2 * hero:2 * hero + 2] = hole
    used[:, [int(c) for c in hole] + [int(c) for c in board]] = True
    for seat in rng.permutation([s for s in range(players) if s != hero]):
        free = ~used[:, COMBOS].any(axis=2)
        weight = ranges[seat][None] * free
        weight = np.where(weight.sum(axis=1, keepdims=True) > 0, weight, free).astype(np.float64).cumsum(axis=1)
        pick = COMBOS[(weight > rng.random((worlds, 1)) * weight[:, -1:]).argmax(axis=1)]
        decks[:, 2 * seat:2 * seat + 2] = pick
        used[rows[:, None], pick] = True
    order = np.where(used[:, :52], 2.0, rng.random((worlds, 52))).argsort(axis=1)[:, :5]
    order[:, :len(board)] = np.array(board, dtype=np.int64)
    decks[:, 2 * players:] = order
    return decks


def lean(policy: np.ndarray, mask: np.ndarray, scores: np.ndarray, pot: float, firmness: float, doubt: float = 0.01) -> np.ndarray:
    """The network's mix, moved towards options that earned more. `scores` (worlds, 14), nan where not tried. A gain counts only
    beyond one standard error; one of `firmness` pots makes an option e times as likely."""
    tried = ~np.isnan(scores).all(axis=0)
    prior = np.where(tried, (1 - doubt) * policy + doubt / mask.sum(), 0.0)
    prior /= prior.sum()
    gain = scores - np.nansum(np.where(tried, prior * np.where(tried, scores, 0), 0), axis=1)[:, None]
    mean, error = np.full(len(policy), -np.inf), np.zeros(len(policy))
    mean[tried] = gain[:, tried].mean(axis=0)
    error[tried] = gain[:, tried].std(axis=0, ddof=1) / len(scores) ** 0.5
    sure = np.sign(mean) * np.maximum(np.abs(mean) - error, 0)
    push = np.where(tried, np.where(tried, sure, 0) / (firmness * pot), -np.inf)
    out = prior * np.exp(push - push.max())
    return out / out.sum()


def consider(net, policy, mask, ranges, hero, hole, board, stacks, button, actions, pot, rng, worlds=128, firmness=0.05,
             blinds=(50, 100), ante=0) -> tuple:
    """(new mix over the 14 options, scores (worlds, 14)) for the decision after `actions`, a list of (kind, amount)."""
    options = np.nonzero(mask)[0]
    decks, k = deal(ranges, hero, hole, board, worlds, rng), len(options)
    T = worlds * k
    kinds, amounts = (np.repeat(np.array([a[i] for a in actions], dtype=np.int64).reshape(-1, 1), T, axis=1) for i in (0, 1))
    got = play_out(net, np.repeat(decks, k, axis=0), np.full(T, button, dtype=np.int64), np.tile(np.array(stacks, dtype=np.int64), (T, 1)),
                   np.full(T, hero), np.full(T, len(actions)), kinds, amounts, np.tile(options, worlds), rng, blinds, ante, others=2)
    scores = np.full((worlds, len(mask)), np.nan)
    scores[:, options] = got.reshape(worlds, k)
    return lean(policy, mask, scores, pot, firmness), scores
