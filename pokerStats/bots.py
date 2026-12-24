"""
Baseline bots: hand-written players with different temperaments.

They estimate equity, compare it with the price they are getting, and choose their own bet
sizes from the pot. They are fixed opponents for watching and for measuring trained agents,
not strong players.
"""

import random
from dataclasses import dataclass

from pokerStats.equity import PREFLOP_EQUITIES, monte_carlo_equity, two_card_notation
from pokerStats.sizing import raise_to_for_pot_fraction

FOLD, CALL, RAISE = "fold", "call", "raise"


@dataclass
class View:
    """What one player can see when it is their turn. Chip amounts are integers."""
    hole: list            # ["Ah", "Ks"]
    board: list           # 0, 3, 4 or 5 cards
    street: int           # 0 preflop .. 3 river
    pot: int              # all chips in the middle, this street's bets included
    my_bet: int           # chips this player has put in on this street
    cur_bet: int          # street bet to match
    to_call: int
    stack: int
    can_fold: bool
    can_raise: bool
    min_raise_to: int
    max_raise_to: int
    bb: int
    opponents: int        # players still in the hand, not counting this one
    raises_this_street: int


@dataclass
class Style:
    label: str
    open_equity: float     # preflop hands at least this strong come in for a raise
    call_margin: float     # extra equity over the price needed to continue
    aggression: float      # how often a strong hand bets or raises instead of calling
    bluff: float           # how often a weak hand bets anyway
    size: float            # typical bet as a fraction of the pot


STYLES = {
    "tight": Style("tight-aggressive", 0.58, 0.04, 0.80, 0.08, 0.66),
    "loose": Style("loose-aggressive", 0.48, 0.00, 0.85, 0.22, 0.80),
    "station": Style("calling station", 0.62, -0.10, 0.25, 0.03, 0.50),
    "nit": Style("nit", 0.66, 0.10, 0.55, 0.02, 0.50),
    "maniac": Style("maniac", 0.42, -0.06, 0.95, 0.40, 1.10),
}


class HeuristicBot:
    def __init__(self, style: str = "tight", seed=None):
        self.style = STYLES[style]
        self.rng = random.Random(seed)

    def equity(self, view: View) -> float:
        opponents = max(1, min(view.opponents, 3))
        if not view.board:
            heads_up = PREFLOP_EQUITIES[two_card_notation(view.hole)]
            return heads_up ** (1 + 0.45 * (opponents - 1))
        return monte_carlo_equity(
            view.hole, view.board, num_opponents=opponents, iterations=250,
            seed=self.rng.getrandbits(32),
        ).equity

    def _size(self, view: View, strength: float) -> int:
        fraction = self.style.size * self.rng.uniform(0.7, 1.35) * (0.75 + 0.6 * strength)
        to = raise_to_for_pot_fraction(
            fraction, view.pot, view.cur_bet, view.my_bet, view.min_raise_to, view.max_raise_to)
        if to >= 0.7 * view.max_raise_to:
            return view.max_raise_to
        return to

    def _open_size(self, view: View) -> int:
        limpers = max(0, (view.pot - view.bb - view.bb // 2) // view.bb)
        to = round(view.bb * (self.rng.choice([2.2, 2.5, 2.5, 3.0]) + limpers))
        return int(min(max(to, view.min_raise_to), view.max_raise_to))

    def act(self, view: View) -> tuple:
        s, rng = self.style, self.rng
        eq = self.equity(view)
        price = view.to_call / (view.pot + view.to_call) if view.to_call else 0.0
        committed = view.to_call >= 0.5 * view.stack

        if view.street == 0:
            return self._preflop(view, eq, price)

        strong = eq > 0.68 + 0.05 * view.raises_this_street
        if view.to_call == 0:
            if view.can_raise and (
                (strong and rng.random() < s.aggression)
                or (eq > 0.55 and rng.random() < s.aggression * 0.45)
                or (eq < 0.35 and rng.random() < s.bluff)
            ):
                return RAISE, self._size(view, eq)
            return CALL, 0

        if view.can_raise and not committed and (
            (eq > 0.80 and rng.random() < s.aggression)
            or (eq < 0.30 and view.raises_this_street <= 1 and rng.random() < s.bluff * 0.5)
        ):
            return RAISE, self._size(view, eq)
        if eq >= price + s.call_margin:
            return CALL, 0
        return (FOLD, 0) if view.can_fold else (CALL, 0)

    def _preflop(self, view: View, eq: float, price: float) -> tuple:
        s, rng = self.style, self.rng
        raised = view.cur_bet > view.bb
        if not raised:
            if view.can_raise and (eq >= s.open_equity or rng.random() < s.bluff * 0.5):
                return RAISE, self._open_size(view)
            if view.to_call == 0 or eq >= s.open_equity - 0.10:
                return CALL, 0
            return (FOLD, 0) if view.can_fold else (CALL, 0)

        premium = eq >= 0.72 + 0.03 * (view.raises_this_street - 1)
        if view.can_raise and (
            (premium and rng.random() < s.aggression) or rng.random() < s.bluff * 0.25
        ):
            to = round(view.cur_bet * rng.uniform(2.8, 3.6))
            to = int(min(max(to, view.min_raise_to), view.max_raise_to))
            if to >= 0.5 * view.max_raise_to:
                to = view.max_raise_to
            return RAISE, to
        needed = max(price + s.call_margin, s.open_equity - 0.08 + 0.04 * (view.raises_this_street - 1))
        if eq >= needed or (premium and view.to_call > 0):
            return CALL, 0
        return (FOLD, 0) if view.can_fold else (CALL, 0)
