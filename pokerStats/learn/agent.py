"""A trained network as a seat at a single table (for the viewer and for matches against bots)."""

import numpy as np

import pokerengine
from pokerStats.bots import CALL, FOLD, RAISE
from .actions import legal_bands, to_engine
from .selfplay import choose

KINDS = {FOLD: 0, CALL: 1, RAISE: 2}


class NetAgent:
    """Mirrors the hand on a one-table engine of its own so it can build the network's input.

    The table driver must call `new_hand` at the start of each hand and `observe` after every
    action by any player (including this one).
    """

    def __init__(self, net, seat: int, device="cpu", seed=None):
        self.net = net.to(device).eval()
        self.seat = seat
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.env = None
        self.last_probs = None

    def new_hand(self, stacks: list, deck: list, button: int, sb: int, bb: int, ante: int = 0, payouts=None):
        """`payouts` lists the prizes from first place down for the players left; None is a cash game.
        The agent remembers how each seat has played for as long as it stays at the same table."""
        n = len(stacks)
        blinds = (n, sb, bb)
        if self.env is None or self.blinds != blinds:
            self.env, self.blinds = pokerengine.BatchEnv(1, n, sb=sb, bb=bb), blinds
        prizes = np.zeros((1, 9))
        if payouts is not None:
            prizes[0, :n] = payouts
        self.env.reset(stacks=np.array([stacks], dtype=np.int64), decks=np.array([deck], dtype=np.int64),
                       buttons=np.array([button], dtype=np.int64), antes=np.array([ante], dtype=np.int64),
                       payouts=prizes)

    def forget(self):
        """New opponents sat down."""
        if self.env is not None:
            self.env.forget()

    def observe(self, kind: str, amount: int):
        self.env.step(np.array([KINDS[kind]], dtype=np.int64), np.array([amount], dtype=np.int64))

    def act(self, view=None) -> tuple:
        obs = self.env.encode()
        assert obs["active"][0] and obs["seat"][0] == self.seat, "agent asked to act out of turn"
        mask, lo, hi = legal_bands(obs)
        action, logp, _ = choose(self.net, obs, mask, np.array([0]), self.device, with_value=False)
        kind, amount = to_engine(action, obs, lo, hi, self.rng)
        return [FOLD, CALL, RAISE][int(kind[0])], int(amount[0])
