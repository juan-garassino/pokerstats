"""
Bet sizing helpers shared by bots, the trainer and the viewer.

Sizes are expressed the way players think about them: as a fraction of the pot after calling.
The engine itself accepts any legal raise-to amount; these helpers only translate.
"""

POSTFLOP_POT_FRACTIONS = (0.25, 0.33, 0.5, 0.75, 1.0, 1.5, 2.0)
PREFLOP_RAISE_MULTIPLES = (2.2, 2.5, 3.0, 4.0)


def raise_to_for_pot_fraction(fraction: float, pot: int, cur_bet: int, my_bet: int,
                              min_to: int, max_to: int) -> int:
    """Raise-to amount that bets `fraction` of the pot (after calling), clamped to the legal range.

    `pot` is every chip already in the middle, including bets on this street.
    """
    to_call = max(cur_bet - my_bet, 0)
    target = cur_bet + fraction * (pot + to_call)
    return int(min(max(round(target), min_to), max_to))


def raise_to_for_multiple(multiple: float, cur_bet: int, min_to: int, max_to: int) -> int:
    """Raise to `multiple` times the bet being faced (3.0 = "three-x"), clamped to the legal range."""
    return int(min(max(round(multiple * cur_bet), min_to), max_to))


def pot_fraction_of(raise_to: int, pot: int, cur_bet: int, my_bet: int) -> float:
    """Inverse of `raise_to_for_pot_fraction`: how big a raise is relative to the pot."""
    to_call = max(cur_bet - my_bet, 0)
    return (raise_to - cur_bet) / max(pot + to_call, 1)
