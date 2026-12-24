"""
Policy and value network for the self-play learner.

The policy sees only what a player sees. The value estimate additionally sees the other players'
hole cards; it is used during training only, to make the learning signal less noisy.
"""

import numpy as np
import torch
import torch.nn as nn

from .actions import N_ACTIONS

SEAT_DIM, GLOBAL_DIM, HIST_LEN, HIST_VOCAB = 6 * 11, 19, 40, 25
VALUE_SCALE = 20.0   # value output and targets are payoffs in big blinds divided by this
OBS_KEYS = ("hole", "board", "opp_hole", "seats", "globals", "hist_code", "hist_f")


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_tensors(obs: dict, device, rows=None) -> dict:
    """NumPy observation arrays (optionally a subset of rows) as tensors on `device`."""
    out = {}
    for key in OBS_KEYS:
        value = obs[key] if rows is None else obs[key][rows]
        tensor = torch.from_numpy(np.ascontiguousarray(value)).to(device)
        out[key] = tensor.long() if key in ("hole", "board", "opp_hole", "hist_code") else tensor
    return out


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + self.net(x))


class PokerNet(nn.Module):
    def __init__(self, width: int = 256, blocks: int = 2, card_dim: int = 64):
        super().__init__()
        self.config = {"width": width, "blocks": blocks, "card_dim": card_dim}
        self.card = nn.Embedding(52, card_dim)
        self.rank = nn.Embedding(13, card_dim)
        self.suit = nn.Embedding(4, card_dim)
        self.cards_in = nn.Linear(4 * card_dim, width)
        self.hist_emb = nn.Embedding(HIST_VOCAB, 24)
        self.hist_tok = nn.Linear(24 + 3, 32)
        self.hist_in = nn.Linear(HIST_LEN * 32, width)
        self.table_in = nn.Linear(SEAT_DIM + GLOBAL_DIM, width)
        self.trunk = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(),
                                   *[Block(width) for _ in range(blocks)])
        self.policy = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, N_ACTIONS))
        self.opp_in = nn.Linear(5 * card_dim, width // 2)
        self.value = nn.Sequential(nn.Linear(width + width // 2, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)

    def _cards(self, cards: torch.Tensor) -> torch.Tensor:
        """Sum of card embeddings over the last axis; -1 entries contribute nothing."""
        present = (cards >= 0).unsqueeze(-1).float()
        idx = cards.clamp(min=0)
        emb = self.card(idx) + self.rank(idx // 4) + self.suit(idx % 4)
        return (emb * present).sum(dim=-2)

    def features(self, obs: dict) -> torch.Tensor:
        board = obs["board"]
        cards = torch.cat([self._cards(obs["hole"]), self._cards(board[:, :3]),
                           self._cards(board[:, 3:4]), self._cards(board[:, 4:5])], dim=-1)
        hist = torch.cat([self.hist_emb(obs["hist_code"]), obs["hist_f"]], dim=-1)
        hist = torch.relu(self.hist_tok(hist)).flatten(1)
        table = torch.cat([obs["seats"].flatten(1), obs["globals"]], dim=-1)
        x = torch.cat([torch.relu(self.cards_in(cards)), torch.relu(self.hist_in(hist)),
                       torch.relu(self.table_in(table))], dim=-1)
        return self.trunk(x)

    def forward(self, obs: dict, mask: torch.Tensor, with_value: bool = True) -> tuple:
        """Returns (log-probabilities over the 14 actions with illegal ones at -inf, value or None)."""
        x = self.features(obs)
        logits = self.policy(x).masked_fill(~mask, -1e9)
        logp = torch.log_softmax(logits, dim=-1)
        if not with_value:
            return logp, None
        opp = torch.relu(self.opp_in(self._cards(obs["opp_hole"]).flatten(1)))
        return logp, self.value(torch.cat([x, opp], dim=-1)).squeeze(-1)


def save(net: PokerNet, path: str, **extra):
    torch.save({"config": net.config, "state": net.state_dict(), **extra}, path)


def load(path: str, device="cpu") -> tuple:
    """Returns (net, everything else stored in the checkpoint)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = PokerNet(**ckpt.pop("config")).to(device)
    net.load_state_dict(ckpt.pop("state"))
    return net, ckpt
