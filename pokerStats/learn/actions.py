"""
The learner's action space: fold, check/call and 12 raise bands.

A raise band is a range of sizes measured as a fraction of the pot after calling. The network
picks a band; the exact chip amount is drawn uniformly inside it, so every legal amount can be
played. Band 2 is exactly the minimum raise and band 13 exactly all-in.
"""

import numpy as np

FOLD, CALL, MIN_RAISE, ALL_IN = 0, 1, 2, 13
N_ACTIONS = 14
# Edges of the ten middle bands (actions 3..12) in pot fractions; the last one is open-ended.
EDGES = np.array([0.0, 0.2, 0.33, 0.5, 0.67, 0.85, 1.1, 1.5, 2.2, 3.5, np.inf])
BAND_NAMES = ["fold", "call", "min-raise"] + [
    f"{lo:.0%}-{hi:.0%} pot" if np.isfinite(hi) else f"over {lo:.0%} pot"
    for lo, hi in zip(EDGES[:-1], EDGES[1:])
] + ["all-in"]


def legal_bands(obs: dict) -> tuple:
    """Returns (mask (T, 14) bool, lo (T, 10) int, hi (T, 10) int): the legal actions and the
    inclusive raise-to range of each middle band on each table."""
    can_raise = obs["can_raise"]
    cur, lo_to, hi_to = obs["cur_bet"], obs["min_raise_to"], obs["max_raise_to"]
    denom = np.maximum(obs["pot"] + obs["to_call"], 1).astype(np.float64)

    edge_to = cur[:, None] + EDGES[None, :-1] * denom[:, None]           # (T, 10) lower edges
    lo = np.maximum(np.ceil(edge_to), lo_to[:, None] + 1).astype(np.int64)
    upper = np.empty_like(lo)
    upper[:, :-1] = np.ceil(edge_to[:, 1:]).astype(np.int64) - 1
    upper[:, -1] = np.iinfo(np.int64).max
    hi = np.minimum(upper, hi_to[:, None] - 1)

    mask = np.zeros((len(cur), N_ACTIONS), dtype=bool)
    mask[:, FOLD] = obs["can_fold"]
    mask[:, CALL] = True
    mask[:, MIN_RAISE] = can_raise & (hi_to > lo_to)
    mask[:, ALL_IN] = can_raise
    mask[:, 3:13] = can_raise[:, None] & (lo <= hi)
    return mask, lo, hi


def to_engine(action: np.ndarray, obs: dict, lo: np.ndarray, hi: np.ndarray,
              rng: np.random.Generator) -> tuple:
    """Turn band choices into engine actions: (kind, amount) int64 arrays."""
    tables = np.arange(len(action))
    kind = np.where(action == FOLD, 0, np.where(action == CALL, 1, 2)).astype(np.int64)
    band = np.clip(action - 3, 0, 9)
    low, high = lo[tables, band], np.maximum(hi[tables, band], lo[tables, band])
    drawn = low + (rng.random(len(action)) * (high - low + 1)).astype(np.int64)
    amount = np.where(action == MIN_RAISE, obs["min_raise_to"],
                      np.where(action == ALL_IN, obs["max_raise_to"], np.minimum(drawn, high)))
    return kind, np.where(kind == 2, amount, 0).astype(np.int64)
