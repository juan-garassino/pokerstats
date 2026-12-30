"""Reading the opponent: in training only, the network also guesses how strong the other player's hand is from what it
sees at the table, and is corrected with the real cards. Its play never gets those cards; it gets a better sense of
when a bet will be called and when the other player clearly has something."""
import numpy as np
import torch
from torch import nn

import pokerengine

BINS = 10


def strengths(batch: dict) -> np.ndarray:
    """(n,) how strong the opponent is, as one of `BINS` steps in the chance to end up best against any hand;
    -1 where more than one opponent is left, or their cards are not known."""
    seats = batch["seats"]
    live = (seats[:, :, 0] > 0) & (seats[:, :, 5] == 0)
    rows = np.nonzero((live.sum(axis=1) == 2) & live[:, 0])[0]
    held = batch["opp_hole"][rows, live[rows, 1:].argmax(axis=1)]
    rows, held = rows[(held >= 0).all(axis=1)], held[(held >= 0).all(axis=1)]
    out = np.full(len(seats), -1, dtype=np.int64)
    if len(rows):
        odds, _ = pokerengine.card_odds(held.astype(np.int64), batch["board"][rows].astype(np.int64), None)
        out[rows] = np.clip(odds[:, 2] * BINS, 0, BINS - 1).astype(np.int64)
    return out


class Reader(nn.Linear):
    """From the network's inner state to the opponent's strength."""

    def __init__(self, width: int):
        super().__init__(width, BINS)

    def error(self, inner: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        """Average surprise at the real strength; 0 when nobody can be read."""
        surprise = nn.functional.cross_entropy(self(inner), strength.clamp(min=0), reduction="none")
        known = (strength >= 0).float()
        return (surprise * known).sum() / known.sum().clamp(min=1)
