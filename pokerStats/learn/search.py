"""
A trained network that thinks before it acts once a hand is down to two players, at any table size.

    python -m pokerStats.learn.search --model checkpoints/all_sizes_9.pt --decks 2000

Before the flop, and on streets that start with three or more players, the network plays. All along, the agent keeps the hands each side
can hold: every action seen makes the hands that would take it more likely. After the flop it
solves the hand for both ranges at once (`pokerengine.Solver`) and plays the balanced mix. The turn and
river are solved to the end; the flop stops where the turn is dealt and uses the values learned by
`leaf.py`. Without that network (`--leaf`) the policy network also plays the flop.
It never looks at the opponent's cards.

The command plays the agent with search against the same network without it, or, with
`--against-turn`, flop search against turn and river search. Every deck is played
twice with the seats swapped, so luck of the cards cancels.
"""

import argparse
import multiprocessing as mp
import os
import time
from functools import lru_cache

import numpy as np
import torch

import pokerengine
from pokerStats.bots import CALL, FOLD, RAISE
from .actions import ALL_IN, CALL as A_CALL, FOLD as A_FOLD, MIN_RAISE, legal_bands, to_engine
from .agent import KINDS, NetAgent
from .imagine import COMBOS, consider
from .net import OBS_KEYS, load, to_tensors

NAMES = [FOLD, CALL, RAISE]
ROUNDS = {1: 60, 2: 80, 3: 200}   # solver rounds by street


def combo(cards) -> int:
    lo, hi = sorted(cards)
    return hi * (hi - 1) // 2 + lo


@lru_cache(maxsize=128)
def _odds(board: tuple) -> tuple:
    """`net.card_odds` of all 1326 hands on a board."""
    odds, share = pokerengine.card_odds(COMBOS, np.tile(np.array(board, dtype=np.int64), (len(COMBOS), 1)), None)
    return odds, share


@torch.no_grad()
def range_policy(net, obs: dict, mask: np.ndarray, device="cpu") -> np.ndarray:
    """The network's action probabilities (1326, 14) for every hand the player to act could hold."""
    batch = {key: np.repeat(obs[key][:1], len(COMBOS), axis=0) for key in OBS_KEYS if key != "opp_hole"}
    batch["hole"] = COMBOS
    batch["opp_hole"] = np.full((len(COMBOS), *obs["opp_hole"].shape[1:]), -1, dtype=np.int64)
    batch["odds"], batch["share"] = _odds(tuple(int(c) for c in obs["board"][0]))
    logp, _ = net(to_tensors(batch, device), torch.from_numpy(mask[:1]).to(device), with_value=False)
    return logp.exp().cpu().numpy()


def band_of(kind: int, amount: int, obs: dict, hi: np.ndarray) -> int:
    """The network action that an engine action belongs to."""
    if kind < 2:
        return (A_FOLD, A_CALL)[kind]
    if amount >= obs["max_raise_to"][0]:
        return ALL_IN
    if amount <= obs["min_raise_to"][0]:
        return MIN_RAISE
    return 3 + int(np.searchsorted(hi[0], amount))


class SearchAgent(NetAgent):
    """`NetAgent` with a solver after the flop, on streets that begin with two players. `leaf` (`pokerengine.LeafNet`)
    is needed to solve the flop itself.

    `doubt` is the share of play assumed to be random when reading actions, so that one surprising
    action never rules a hand out completely.
    """

    def __init__(self, net, seat: int, device="cpu", seed=None, first_street=None, iterations=None, doubt=0.03,
                 leaf=None, worlds=0, firmness=0.05):
        super().__init__(net, seat, device, seed)
        if first_street == 1 and leaf is None:
            raise ValueError("searching the flop needs a leaf network")
        self.first_street = first_street or (1 if leaf else 2)
        self.iterations, self.doubt, self.leaf = iterations, doubt, leaf
        self.worlds, self.firmness = worlds, firmness     # imagined deals per decision the solver does not cover
        self.thoughts, self.thinking = 0, 0.0
        self.solved = {}
        self.searches, self.seconds, self.slowest, self.fallbacks = 0, 0.0, 0.0, 0

    def new_hand(self, stacks, deck, button, sb, bb, ante=0, payouts=None, same_hand=False):
        """`same_hand` replays the hand in progress with more of the board known; streets already
        solved are not solved again."""
        super().new_hand(stacks, deck, button, sb, bb, ante, payouts)
        self.start = (list(stacks), button, (sb, bb), ante, payouts)
        self.hole = deck[2 * self.seat:2 * self.seat + 2]
        self.game = pokerengine.Game(stacks, deck, button, sb, bb, ante)
        self.ranges = np.ones((len(stacks), len(COMBOS)), dtype=np.float32)
        if not same_hand:
            self.solved = {}
        self.actions = []
        self._start_street()

    def _start_street(self):
        self.root, self.path = self.game.copy(), []
        self.live = [seat for seat, out in enumerate(self.game.folded) if not out]
        self.thinks = self.game.street >= self.first_street and len(self.live) == 2
        self.spot = (tuple(self.actions), tuple(self.game.board))
        self.solver = self.solved.get(self.spot)
        for card in self.game.board:
            self.ranges[:, (COMBOS == card).any(axis=1)] = 0.0

    def _read(self, seat: int, likelihood: np.ndarray, choices: int):
        """Bayes: scale a seat's range by how likely each hand was to take the action seen."""
        updated = self.ranges[seat] * ((1 - self.doubt) * likelihood + self.doubt / choices)
        self.ranges[seat] = updated / max(updated.sum(), 1e-30)

    def observe(self, kind: str, amount: int):
        code = KINDS[kind]
        action = (code, amount if code == 2 else 0)
        thinks = self.thinks
        if not thinks:
            obs = self.env.encode()
            mask, _, hi = legal_bands(obs)
            band = band_of(*action, obs, hi)
            self._read(self.game.to_act, range_policy(self.net, obs, mask, self.device)[:, band], int(mask[0].sum()))
        super().observe(kind, amount)
        street = self.game.street
        if code == 0:
            self.game.fold()
        elif code == 1:
            self.game.check_call()
        else:
            self.game.raise_to(amount)
        self.path.append(action)
        self.actions.append(action)
        if self.game.done or self.game.street == street:
            return
        if thinks:
            self._read_street()
        self._start_street()

    def _read_street(self):
        """Update both ranges for a finished street from its solved strategy."""
        if self.seat not in self.live:       # already folded: nothing left to decide
            return
        for k, action in enumerate(self.path):
            found = self.solver.strategy(self.path[:k]) if self.solver else None
            if found is None or action not in found[1]:
                self.fallbacks += 1
                return
            seat, actions, probs = found
            self._read(seat, probs[actions.index(action)], len(actions))

    def solve(self):
        """The balanced mix at the current decision: (actions, probabilities (actions, 1326))."""
        found = self.solver.strategy(self.path) if self.solver else None
        if found is None:
            start = time.perf_counter()
            self.solver = pokerengine.Solver(self.root, self.ranges[self.live], path=self.path, leaf=self.leaf)
            self.solver.run(self.iterations or ROUNDS[self.game.street])
            self.solved[self.spot] = self.solver
            found = self.solver.strategy(self.path)
            took = time.perf_counter() - start
            self.searches, self.seconds, self.slowest = self.searches + 1, self.seconds + took, max(self.slowest, took)
        return found[1], found[2]

    def imagine(self) -> tuple:
        """Try every option against hands the others could hold (`imagine.py`)."""
        begun = time.perf_counter()
        obs = self.env.encode()
        assert obs["active"][0] and obs["seat"][0] == self.seat, "agent asked to act out of turn"
        mask, lo, hi = legal_bands(obs)
        with torch.no_grad():
            logp, _ = self.net(to_tensors(obs, self.device, np.array([0])), torch.from_numpy(mask).to(self.device), with_value=False)
        stacks, button, blinds, ante, _ = self.start
        pot = float(obs["pot"][0] + obs["to_call"][0]) / blinds[1]
        mix, _ = consider(self.net, logp[0].exp().cpu().numpy(), mask[0], self.ranges, self.seat, self.hole, self.game.board, stacks,
                          button, self.actions, pot, self.rng, self.worlds, self.firmness, blinds, ante)
        kind, amount = to_engine(np.array([self.rng.choice(len(mix), p=mix)]), obs, lo, hi, self.rng)
        self.thoughts, self.thinking = self.thoughts + 1, self.thinking + time.perf_counter() - begun
        return NAMES[int(kind[0])], int(amount[0])

    def act(self, view=None) -> tuple:
        if not self.thinks:
            return self.imagine() if self.worlds and self.start[4] is None else super().act(view)
        assert self.game.to_act == self.seat, "agent asked to act out of turn"
        actions, probs = self.solve()
        p = probs[:, combo(self.hole)].astype(np.float64)
        kind, amount = actions[self.rng.choice(len(actions), p=p / p.sum())]
        return NAMES[kind], amount


def play(agents: list, deck: list, button: int, stack: int, bb: int, hero: int = 0) -> float:
    """One hand; returns the result of seat `hero` in BB (all-ins averaged over runouts)."""
    stacks = [stack * bb] * len(agents)
    game = pokerengine.Game(stacks, deck, button, bb // 2, bb)
    for agent in agents:
        agent.new_hand(stacks, deck, button, bb // 2, bb)
    while not game.done:
        kind, amount = agents[game.to_act].act()
        for agent in agents:
            agent.observe(kind, amount)
        if kind == FOLD:
            game.fold()
        elif kind == CALL:
            game.check_call()
        else:
            game.raise_to(amount)
    return game.expected_payoffs[hero] / bb


def _leaf(path):
    if path is None:
        return None
    from .leaf import load_leaf
    return load_leaf(path).engine()


def _work(job: tuple) -> tuple:
    model, seed, decks, stack, iterations, first_street, leaf, against_turn, players = job
    torch.set_num_threads(1)
    net, _ = load(model)
    values = _leaf(leaf)
    rng = np.random.default_rng(seed)
    pairs, searches, seconds, slowest, fallbacks = [], 0, 0.0, 0.0, 0
    for _ in range(decks):
        deck = [int(c) for c in rng.permutation(52)[:2 * players + 5]]
        button = int(rng.integers(players))
        shared = int(rng.integers(2 ** 31))      # every run of a deck uses the same luck
        total = 0.0
        # The searcher takes each seat in turn and everybody else is the plain network. Without search
        # the same seats and cards add up to zero, so the total is what search is worth.
        for seat in range(players):
            agents = [SearchAgent(net, k, seed=[shared, k], iterations=iterations) if against_turn
                      else NetAgent(net, k, seed=[shared, k]) for k in range(players)]
            thinker = agents[seat] = SearchAgent(net, seat, seed=[shared, seat], iterations=iterations,
                                                 first_street=first_street, leaf=values)
            won = play(agents, deck, button, stack, 100, seat)
            total += won
            searches += thinker.searches
            seconds += thinker.seconds
            slowest = max(slowest, thinker.slowest)
            fallbacks += thinker.fallbacks
        pairs.append(total / players)
    return pairs, searches, seconds, slowest, fallbacks


def match(model: str, decks=1000, workers=8, stack=100, iterations=None, first_street=None, seed=1, log=True,
          leaf=None, against_turn=False, players=2) -> dict:
    """Search against no search (or turn and river search) with the same network, `decks` decks played both ways round."""
    os.environ["RAYON_NUM_THREADS"] = "1"
    chunk = 10
    jobs = [(model, [seed, k], chunk, stack, iterations, first_street, leaf, against_turn, players) for k in range(max(decks // chunk, 1))]
    pairs, searches, seconds, slowest, fallbacks, start = [], 0, 0.0, 0.0, 0, time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for done, part in enumerate(pool.imap_unordered(_work, jobs), 1):
            pairs += part[0]
            searches, seconds, fallbacks = searches + part[1], seconds + part[2], fallbacks + part[4]
            slowest = max(slowest, part[3])
            if log and (done == len(jobs) or done % max(len(jobs) // 10, 1) == 0):
                x = 100 * np.array(pairs)
                print(f"{players * len(x):6,} hands | search {x.mean():+7.1f} BB/100 ± {x.std(ddof=1) / len(x) ** 0.5:.1f} | "
                      f"{searches:,} solves, {seconds / max(searches, 1):.2f}s each, slowest {slowest:.1f}s | "
                      f"{fallbacks} unread streets | {(time.time() - start) / 60:.1f} min", flush=True)
    x = 100 * np.array(pairs)
    return {"rate": x.mean(), "error": x.std(ddof=1) / len(x) ** 0.5, "hands": players * len(x),
            "searches": searches, "seconds": seconds / max(searches, 1), "fallbacks": fallbacks}


def main():
    parser = argparse.ArgumentParser(description="Search against the same network without it.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--decks", type=int, default=1000, help="each is played once from every seat")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stack", type=int, default=100, help="in big blinds")
    parser.add_argument("--iterations", type=int, default=None, help=f"solver rounds; default {ROUNDS} by street")
    parser.add_argument("--first-street", type=int, default=None, choices=(1, 2, 3),
                        help="1 = flop on (needs --leaf), 2 = turn and river, 3 = river only")
    parser.add_argument("--leaf", default=None, help="network from pokerStats.learn.leaf; adds search on the flop")
    parser.add_argument("--against-turn", action="store_true", help="the opponent searches the turn and river too")
    parser.add_argument("--players", type=int, default=2, choices=range(2, 10))
    parser.add_argument("--seed", type=int, default=1)
    opts = parser.parse_args()
    match(opts.model, opts.decks, opts.workers, opts.stack, opts.iterations, opts.first_street, opts.seed,
          leaf=opts.leaf, against_turn=opts.against_turn, players=opts.players)


if __name__ == "__main__":
    main()
