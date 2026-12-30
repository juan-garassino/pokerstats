"""
Policy and value network for the self-play learner.

The policy sees only what a player sees. The value estimate additionally sees the other players'
hole cards; it is used during training only, to make the learning signal less noisy.
"""

import os

import numpy as np
import torch
import torch.nn as nn

import pokerengine
from .actions import N_ACTIONS

SEATS, SEAT_F, GLOBAL_DIM, SLOTS, HIST_VOCAB = 9, 20, 34, 12, 37   # must match engine/src/python.rs
SEAT_DIM, HIST_LEN = SEATS * SEAT_F, 4 * SLOTS
VALUE_SCALE = 20.0   # value output and targets are payoffs in big blinds divided by this
OBS_KEYS = ("hole", "board", "opp_hole", "seats", "globals", "hist_code", "hist_f")
HABITS = 8           # the last seat features: how that player has played so far; zero for a stranger
ODDS = 13            # must match engine/src/odds.rs
STEPS = (0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, .99, 1)   # finer near the best hands, where it matters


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
    if "odds" in obs:
        odds, share = (obs[key] if rows is None else obs[key][rows] for key in ("odds", "share"))
    else:
        odds, share = card_odds(obs, rows)
    out["odds"], out["share"] = torch.from_numpy(odds).to(device), torch.from_numpy(share).to(device)
    return out


def card_odds(obs: dict, rows=None) -> tuple:
    """(n, 13) what the player to act can know about their cards: hands beaten now, chance to end up
    best, the hand's name, cards that improve it. And (n,) the share of the pot against the hands
    really still in, for the training-only value estimate (0 where those are hidden)."""
    hole, board, others, seats = (obs[key] if rows is None else obs[key][rows] for key in ("hole", "board", "opp_hole", "seats"))
    others = np.where((seats[:, 1:, 5] > 0)[..., None], -1, others)      # folded hands do not count
    return pokerengine.card_odds(*(np.ascontiguousarray(x, dtype=np.int64) for x in (hole, board, others)))


def steps(x: torch.Tensor) -> torch.Tensor:
    """A share from 0 to 1 as how far it fills each of the steps between STEPS."""
    edge = torch.tensor(STEPS, device=x.device, dtype=x.dtype)
    return ((x.unsqueeze(-1) - edge[:-1]) / (edge[1:] - edge[:-1])).clamp(0, 1)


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
        self.opp_in = nn.Linear((SEATS - 1) * card_dim, width // 2)
        self.value = nn.Sequential(nn.Linear(width + width // 2, width), nn.ReLU(), nn.Linear(width, 1))
        # Hand strength and odds are worked out exactly, so the network need not learn what beats what.
        # They start with no influence: older networks play as before until trained.
        self.odds_in = nn.Linear(ODDS + 2 * (len(STEPS) - 1), width, bias=False)
        self.share_in = nn.Linear(len(STEPS) + 2, width, bias=False)
        nn.init.zeros_(self.odds_in.weight)
        nn.init.zeros_(self.share_in.weight)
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
        odds = obs["odds"]
        odds = torch.cat([odds, steps(odds[:, 1]), steps(odds[:, 2])], dim=-1)
        return self.trunk[1:](self.trunk[0](x) + self.odds_in(odds))

    def forward(self, obs: dict, mask: torch.Tensor, with_value: bool = True, inner=None) -> tuple:
        """Returns (log-probabilities over the 14 actions with illegal ones at -inf, value or None).
        `inner` is `features(obs)` if already worked out."""
        x = self.features(obs) if inner is None else inner
        logits = self.policy(x).masked_fill(~mask, -1e9)
        logp = torch.log_softmax(logits, dim=-1)
        if not with_value:
            return logp, None
        opp = torch.relu(self.opp_in(self._cards(obs["opp_hole"]).flatten(1)))
        # What the hand would be worth if the betting stopped here: our share of the pot, less what we put in.
        share, pot = obs["share"], 5 * obs["globals"][:, 1]
        paid = (torch.exp(5 * obs["seats"][:, 0, 4]) - 1) / VALUE_SCALE
        now = torch.stack([share, share * pot, share * pot - paid], dim=-1)
        h = self.value[0](torch.cat([x, opp], dim=-1)) + self.share_in(torch.cat([steps(share), now], dim=-1))
        return logp, self.value[1:](h).squeeze(-1)


def upgrade_six_seat_state(old: dict, new: dict) -> dict:
    """Fit weights saved when the engine had six seats (10 history slots per street, 19 globals)
    into the nine-seat layout. Inputs that did not exist get zero weights, so the network plays
    2-6 players exactly as before."""
    if "odds_in.weight" not in old:        # saved before card odds were inputs
        old = {**old, **{k: torch.zeros_like(new[k]) for k in ("odds_in.weight", "share_in.weight")}}
    if old["table_in.weight"].shape == new["table_in.weight"].shape:
        return old
    if old["table_in.weight"].shape[1] == 9 * 11 + 22:
        return add_format_inputs(old, new)
    out = {k: v.clone() for k, v in old.items()}
    width = old["table_in.weight"].shape[0]
    dev = old["table_in.weight"].device

    table = torch.zeros(width, 9 * 11 + 22, device=dev)
    seats = 9 * 11
    w = old["table_in.weight"]
    table[:, :66] = w[:, :66]
    table[:, 7:66:11] *= 8 / 5                       # seats-after-button was divided by 5, now by 8
    table[:, seats:seats + 15] = w[:, 66:81]       # pot, call, street, player count (2-6)
    table[:, seats + 18:seats + 20] = w[:, 81:83] * 9 / 6   # players in hand / able to act
    table[:, seats + 20:seats + 22] = w[:, 83:85]
    out["table_in.weight"] = table

    hist = torch.zeros(width, 4, SLOTS, 32, device=dev)
    hist[:, :, :10] = old["hist_in.weight"].view(width, 4, 10, 32)
    out["hist_in.weight"] = hist.reshape(width, HIST_LEN * 32)

    emb = new["hist_emb.weight"].clone().to(dev)
    emb[:25] = old["hist_emb.weight"]
    out["hist_emb.weight"] = emb

    opp = torch.zeros_like(new["opp_in.weight"]).to(dev)
    opp[:, :old["opp_in.weight"].shape[1]] = old["opp_in.weight"]
    out["opp_in.weight"] = opp
    return add_format_inputs(out, new)


def add_format_inputs(old: dict, new: dict) -> dict:
    """Fit weights saved before antes, prizes and player memory were inputs. The new inputs start
    with zero weights, so the network plays exactly as before until it is trained on them."""
    out = dict(old)
    w = old["table_in.weight"]
    table = torch.zeros(new["table_in.weight"].shape, device=w.device)
    for seat in range(SEATS):
        table[:, seat * SEAT_F:seat * SEAT_F + 11] = w[:, seat * 11:seat * 11 + 11]
    table[:, SEAT_DIM:SEAT_DIM + 22] = w[:, 99:121]
    out["table_in.weight"] = table
    return out


def save(net: PokerNet, path: str, **extra):
    # Written beside the target and swapped in, so a crash mid-save never destroys the last checkpoint.
    torch.save({"config": net.config, "state": net.state_dict(), **extra}, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def load(path: str, device="cpu") -> tuple:
    """Returns (net, everything else stored in the checkpoint)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = PokerNet(**ckpt.pop("config")).to(device)
    net.load_state_dict(upgrade_six_seat_state(ckpt.pop("state"), net.state_dict()))
    return net, ckpt
