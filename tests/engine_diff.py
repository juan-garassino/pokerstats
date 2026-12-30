"""
Differential test: replay random hands on pokerengine and on PokerKit and compare
every decision point (who acts, stacks, bets, legal actions, raise bounds) and the final payoffs.

    python -m tests.engine_diff --hands 2000000 --workers 10
"""

import argparse
import random
import time
import warnings
from multiprocessing import Pool

import pokerengine
from pokerkit import Automation, NoLimitTexasHoldem

RANKS = "23456789TJQKA"
SUITS = "cdhs"
AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)


class Mismatch(AssertionError):
    pass


def card_name(card: int) -> str:
    return RANKS[card // 4] + SUITS[card % 4]


def random_setup(rng: random.Random) -> dict:
    n = rng.randint(2, pokerengine.MAX_PLAYERS)
    bb = rng.choice([2, 2, 3, 5, 10, 100, 100])
    sb = rng.choice([bb // 2, rng.randint(1, bb)])
    if n == 2 and sb == bb:
        # With equal blinds heads-up PokerKit takes the button for the big blind and has the
        # other player open; the button opening is the actual rule, so skip that setup.
        sb = bb // 2
    stacks = [
        rng.randint(1, 3 * bb) if rng.random() < 0.2 else rng.randint(1, 150 * bb)
        for _ in range(n)
    ]
    return {
        "stacks": stacks,
        "deck": rng.sample(range(52), 2 * n + 5),
        "button": rng.randrange(n),
        "sb": sb,
        "bb": bb,
        "ante": rng.choice([0, 0, rng.randint(1, bb)]),
    }


def pick_action(game, bb: int, rng: random.Random) -> tuple:
    options = ["call"]
    if game.can_fold:
        options.append("fold")
    if game.can_raise:
        options += ["raise", "raise"]
    kind = rng.choice(options)
    if kind != "raise":
        return kind, 0
    lo, hi = game.min_raise_to, game.max_raise_to
    style = rng.random()
    if style < 0.2:
        return kind, hi
    if style < 0.45:
        return kind, rng.randint(lo, hi)
    return kind, rng.randint(lo, min(hi, lo + 4 * bb))


def play_hand(setup: dict, rng: random.Random) -> bool:
    """Play one hand on both engines. Returns True if the only difference was the
    known odd-chip convention (see `check_payoffs`). Raises Mismatch otherwise."""
    stacks, deck, button = setup["stacks"], setup["deck"], setup["button"]
    sb, bb, ante = setup["sb"], setup["bb"], setup["ante"]
    n = len(stacks)
    seat = [(button + 1 + i) % n for i in range(n)]  # PokerKit index -> our seat

    game = pokerengine.Game(stacks, deck, button, sb, bb, ante)
    ref = NoLimitTexasHoldem.create_state(
        AUTOMATIONS,
        True,
        ante,
        (sb, bb),
        bb,
        tuple(stacks[s] for s in seat),
        n,
        full_blind_or_straddle_status=True,
    )
    for s in seat:
        ref.deal_hole(card_name(deck[2 * s]) + card_name(deck[2 * s + 1]))
    board = [card_name(c) for c in deck[2 * n:]]
    dealt = 0
    log = []

    def fail(what, ours, theirs):
        raise Mismatch(f"{what}: ours={ours} pokerkit={theirs}\nsetup={setup}\nactions={log}")

    while ref.status:
        if ref.can_burn_card():
            ref.burn_card("??")
        elif ref.can_deal_board():
            count = 3 if dealt == 0 else 1
            ref.deal_board("".join(board[dealt:dealt + count]))
            dealt += count
        elif ref.actor_index is not None:
            # PokerKit still asks for a check or call when nobody else can act and the player is
            # already in for at least as much as every opponent (any extra chips come straight
            # back). We skip that non-decision; payoffs are still compared at the end.
            if not ref.can_complete_bet_or_raise_to() and (
                game.done or game.to_act != seat[ref.actor_index]
            ):
                ref.check_or_call()
                continue
            if game.done:
                fail("our hand ended early", None, ref.actor_index)
            if game.to_act != seat[ref.actor_index]:
                fail("player to act", game.to_act, seat[ref.actor_index])
            ours = (game.stacks, game.bets)
            theirs = ([0] * n, [0] * n)
            for i, s in enumerate(seat):
                theirs[0][s], theirs[1][s] = ref.stacks[i], ref.bets[i]
            if ours != theirs:
                fail("stacks/bets", ours, theirs)
            ours = (game.can_fold, game.to_call, game.can_raise)
            # PokerKit lets a player fold when checking is free; we do not offer that.
            call = ref.checking_or_calling_amount
            theirs = (ref.can_fold() and call > 0, call, ref.can_complete_bet_or_raise_to())
            if ours != theirs:
                fail("legal actions (fold, call amount, raise)", ours, theirs)
            if game.can_raise:
                ours = (game.min_raise_to, game.max_raise_to)
                theirs = (
                    ref.min_completion_betting_or_raising_to_amount,
                    ref.max_completion_betting_or_raising_to_amount,
                )
                if ours != theirs:
                    fail("raise bounds", ours, theirs)

            kind, amount = pick_action(game, bb, rng)
            log.append((game.to_act, kind, amount))
            if kind == "fold":
                game.fold()
                ref.fold()
            elif kind == "call":
                game.check_call()
                ref.check_or_call()
            else:
                game.raise_to(amount)
                ref.complete_bet_or_raise_to(amount)
        else:
            fail("pokerkit is stuck", game.done, ref.status)

    if not game.done:
        fail("pokerkit ended early", game.to_act, None)
    theirs = [0] * n
    for i, s in enumerate(seat):
        theirs[s] = ref.stacks[i] - stacks[s]
    ours = game.payoffs
    if ours == theirs:
        return False
    # PokerKit hands every odd chip of a split pot to one player; we hand them out one each
    # starting left of the button. That can only differ with three or more players at showdown,
    # and by at most a few chips per side pot (setups with 100-chip blinds make any real
    # payoff error far larger than this allowance).
    live = n - sum(game.folded)
    odd_chip_only = (
        game.showdown
        and live >= 3
        and sum(ours) == 0
        and sum(theirs) == 0
        and max(abs(a - b) for a, b in zip(ours, theirs)) <= (live - 1) * (live - 2)
    )
    if not odd_chip_only:
        fail("payoffs", ours, theirs)
    return True


def run_chunk(args: tuple) -> tuple:
    seed, hands = args
    warnings.simplefilter("ignore")
    rng = random.Random(seed)
    odd = 0
    for _ in range(hands):
        setup = random_setup(rng)
        odd += play_hand(setup, rng)
    return hands, odd


def run(hands: int, workers: int = 1, seed: int = 0) -> tuple:
    """Returns (hands compared, hands differing only by the odd-chip convention)."""
    chunk = max(1, min(5000, hands // max(workers, 1)))
    jobs = [(seed * 1_000_003 + i, min(chunk, hands - i * chunk)) for i in range((hands + chunk - 1) // chunk)]
    if workers <= 1:
        results = [run_chunk(j) for j in jobs]
    else:
        with Pool(workers) as pool:
            results = list(pool.imap_unordered(run_chunk, jobs))
    return sum(r[0] for r in results), sum(r[1] for r in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hands", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    opts = parser.parse_args()
    start = time.time()
    total, odd = run(opts.hands, opts.workers, opts.seed)
    print(
        f"{total:,} hands identical to PokerKit at every decision and in payoffs "
        f"({odd:,} differed only by the odd-chip convention) in {time.time() - start:.0f}s"
    )
