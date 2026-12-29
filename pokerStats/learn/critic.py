"""
The judge: what every action would be worth, to every player in the hand.

The usual estimate has one value per situation, so when players mix their actions the luck of which
action came up ends up in every lesson. The judge knows all cards and gives a value for each of the
14 actions and each seat. The luck of later action choices, our own and everybody else's, can then be
subtracted, and what is left is the cards and the judge's own error. Used in training only.
"""

import numpy as np
import torch
import torch.nn as nn

from .net import N_ACTIONS, SEATS, PokerNet


class Critic(nn.Module):
    """Results in big blinds / VALUE_SCALE as (rows, seats after the player to act, actions)."""

    def __init__(self, width: int = 256, blocks: int = 2):
        super().__init__()
        self.body = PokerNet(width, blocks)
        for unused in (self.body.policy, self.body.value):
            for p in unused.parameters():
                p.requires_grad_(False)
        self.join = nn.Sequential(nn.Linear(width + width // 2, width), nn.ReLU())
        self.base, self.extra = nn.Linear(width, SEATS), nn.Linear(width, SEATS * N_ACTIONS)
        for layer in (self.base, self.extra):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def start_from(self, net: PokerNet):
        """Begin with what the playing network already understands about cards and betting."""
        self.body.load_state_dict(net.state_dict())

    def forward(self, obs: dict) -> torch.Tensor:
        others = torch.relu(self.body.opp_in(self.body._cards(obs["opp_hole"]).flatten(1)))
        x = self.join(torch.cat([self.body.features(obs), others], dim=-1))
        return self.base(x).unsqueeze(-1) + self.extra(x).view(-1, SEATS, N_ACTIONS)


def by_seat(values: np.ndarray, seat: np.ndarray, players: np.ndarray) -> np.ndarray:
    """(rows, SEATS) counted from the player to act -> counted from seat 0."""
    order = (np.arange(SEATS)[None] - seat[:, None]) % players[:, None]
    return np.take_along_axis(values, order, axis=1)


def from_actor(values: np.ndarray, seat: np.ndarray, players: np.ndarray) -> np.ndarray:
    """The reverse of `by_seat`."""
    order = (np.arange(SEATS)[None] + seat[:, None]) % players[:, None]
    return np.take_along_axis(values, order, axis=1)


def targets(chosen: np.ndarray, expected: np.ndarray, finished: np.ndarray, payoff: np.ndarray, lam: float) -> np.ndarray:
    """What each action taken turned out to be worth, for every seat.

    chosen, expected (steps, tables, seats): the judge's value of the action taken, and its average over
    the player's own mix. finished (steps + 1, tables), payoff (steps + 1, tables, seats): hands that had
    ended when a step began. Later steps only count by how much they surprised the judge.
    """
    out = np.zeros_like(chosen)
    for s in range(len(chosen) - 1, -1, -1):
        if s + 1 < len(chosen):
            ahead = expected[s + 1] + lam * (out[s + 1] - chosen[s + 1])
        else:
            ahead = np.zeros_like(chosen[s])
        out[s] = np.where(finished[s + 1][:, None], payoff[s + 1], ahead)
    return out
