"""Tables of different sizes stepped together, so one network can learn every size at once."""

import numpy as np

import pokerengine

MAX_PLAYERS = 9
# Default share of tables per size: heads-up, six-handed and nine-handed are the formats played
# most; the sizes in between are what those tables look like when they are short.
DEFAULT_MIX = {2: 0.22, 3: 0.08, 4: 0.06, 5: 0.08, 6: 0.22, 7: 0.07, 8: 0.07, 9: 0.20}


def split_tables(tables: int, players, mix=None) -> dict:
    """How many of `tables` go to each table size. `players` is an int or a list of sizes."""
    sizes = [players] if isinstance(players, int) else sorted(set(players))
    weights = np.array([(mix or DEFAULT_MIX).get(n, 1.0) for n in sizes], dtype=np.float64)
    counts = np.maximum(np.floor(tables * weights / weights.sum()).astype(int), 1)
    counts[np.argmax(weights)] += tables - counts.sum()
    return dict(zip(sizes, counts.tolist()))


class MixedEnv:
    """Several `pokerengine.BatchEnv`s of different sizes behind the interface of one.

    Arrays are concatenated table-wise; `final_payoff` is padded to nine seats. `players_of[t]`
    is the number of players at table t.
    """

    def __init__(self, counts: dict, seed: int = 0, **kwargs):
        self.envs = [pokerengine.BatchEnv(count, n, seed=seed + 1000 * n, **kwargs) for n, count in counts.items()]
        self.sizes = list(counts)
        self.players_of = np.concatenate([np.full(count, n, dtype=np.int64) for n, count in counts.items()])
        self.tables = len(self.players_of)
        self.bounds = np.cumsum([0] + list(counts.values()))

    def reset(self):
        for env in self.envs:
            env.reset()

    def forget(self, mask: np.ndarray):
        """New players sit down where `mask` is true: what was seen of the old ones is dropped."""
        for env, lo, hi in zip(self.envs, self.bounds[:-1], self.bounds[1:]):
            env.forget(np.ascontiguousarray(mask[lo:hi]))

    def encode(self) -> dict:
        parts = [env.encode() for env in self.envs]
        if len(parts) == 1 and self.sizes[0] == MAX_PLAYERS:
            return parts[0]
        out = {}
        for key in parts[0]:
            if key == "final_payoff":
                padded = np.zeros((self.tables, MAX_PLAYERS), dtype=np.float32)
                for part, n, lo, hi in zip(parts, self.sizes, self.bounds[:-1], self.bounds[1:]):
                    padded[lo:hi, :n] = part[key]
                out[key] = padded
            else:
                out[key] = np.concatenate([part[key] for part in parts])
        return out

    def step(self, kind: np.ndarray, amount: np.ndarray, auto_reset: bool = False):
        for env, lo, hi in zip(self.envs, self.bounds[:-1], self.bounds[1:]):
            env.step(np.ascontiguousarray(kind[lo:hi]), np.ascontiguousarray(amount[lo:hi]), auto_reset=auto_reset)
