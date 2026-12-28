"""
Watch hands play out in the terminal.

    python -m pokerStats.viewer                       # 6-max, baseline bots
    python -m pokerStats.viewer --players 2 --delay 0.4
    python -m pokerStats.viewer --hero-view           # hide other players' cards until showdown

Any object with `act(view) -> ("fold" | "call" | "raise", raise_to)` can sit at the table.
"""

import argparse
from itertools import combinations
import random
import time
from dataclasses import dataclass, field

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

import pokerengine
from pokerStats.bots import CALL, FOLD, RAISE, STYLES, HeuristicBot, View
from pokerStats.equity import hand_name, score_hand
from pokerStats.sizing import pot_fraction_of

RANKS = "23456789TJQKA"
SUITS = "cdhs"
SUIT_GLYPH = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}
STREET_NAMES = ["PREFLOP", "FLOP", "TURN", "RIVER"]
POSITIONS = {
    2: ["BTN", "BB"],
    3: ["BTN", "SB", "BB"],
    4: ["BTN", "SB", "BB", "CO"],
    5: ["BTN", "SB", "BB", "UTG", "CO"],
    6: ["BTN", "SB", "BB", "UTG", "HJ", "CO"],
    7: ["BTN", "SB", "BB", "UTG", "LJ", "HJ", "CO"],
    8: ["BTN", "SB", "BB", "UTG", "UTG1", "LJ", "HJ", "CO"],
    9: ["BTN", "SB", "BB", "UTG", "UTG1", "MP", "LJ", "HJ", "CO"],
}
# One name per hand, short enough for a seat, used in the seat, on the felt and in the feed.
HAND_LABEL = {
    "HighCard": "high card", "Pair": "pair", "TwoPair": "two pair", "ThreeOfAKind": "trips",
    "Straight": "straight", "Flush": "flush", "FullHouse": "full house", "FourOfAKind": "quads",
    "StraightFlush": "str. flush",
}
NAMES = ["Hero", "Ada", "Boole", "Curie", "Dirac", "Euler", "Fermi", "Gauss", "Hertz"]
DEFAULT_STYLES = ["tight", "loose", "station", "nit", "maniac", "tight"]

# Palette. Hex colours; rich maps them to the nearest of 256 when truecolor is missing.
# Filled backgrounds are kept for the felt, card faces and three seat states: to act, winner, all-in.
FELT, BETLINE, SLOT, RAIL = "#0e5f3c", "#0c5435", "#0a4a2e", "#a8834a"
PLATE, INK, DARK, CARD, BUTTON = "#23252c", "#e8e6df", "#16161a", "#f5f2e9", "#d9d4c4"
GOLD, MINT, WIN, RED = "#f2c14e", "#8fd3a8", "#3ddc84", "#d7263d"
SKY, ORANGE, UP, DOWN = "#7cc4f5", "#f59a4a", "#5fae7c", "#c46a70"
EDGE, EDGE_OUT = "#6b6257", "grey27"                                          # a seat's outline; folded
SUIT_COLOR = {"c": "#0f8a4b", "d": "#1b65d6", "h": "#d7263d", "s": DARK}      # on a card face
LOG_COLOR = {"c": "#3ddc84", "d": "#5aa2ff", "h": "#ff5f6b", "s": INK}        # on the terminal background
DIM_CARD = "#9c998f on #b8b4a8"                                               # a card that lost
BADGE = {"BTN": f"bold {DARK} on {BUTTON}", "SB": f"bold {SKY} on grey23", "BB": f"bold {ORANGE} on grey23"}

# Geometry, in terminal cells. Up to six players: table + gap + feed = 100 columns.
TABLE_W, POD_W, FEED_W, GAP = 67, 19, 31, 2
BOARD_COL = 21                      # pot tile, board and status are centred as one group
POD_COLS = {1: [24], 2: [8, 40], 3: [1, 24, 47]}
# Seven to nine players: the table takes the full width and the feed moves underneath it.
BIG_W, BIG_BOARD_COL = 99, 32
BIG_POD_COLS = {3: [20, 40, 60], 4: [10, 30, 50, 70], 5: [0, 20, 40, 60, 80]}
FEED_COLUMNS, FEED_LINES = 3, 3     # the feed under a big table
# Seats as (top row, bottom row), each left to right, so play runs clockwise from the hero at the bottom.
SEATING = {
    2: ([1], [0]),
    3: ([1, 2], [0]),
    4: ([1, 2], [0, 3]),
    5: ([2, 3], [1, 0, 4]),
    6: ([2, 3, 4], [1, 0, 5]),
    7: ([2, 3, 4, 5], [1, 0, 6]),
    8: ([3, 4, 5, 6], [2, 1, 0, 7]),
    9: ([3, 4, 5, 6], [2, 1, 0, 8, 7]),
}


def card_name(card: int) -> str:
    return RANKS[card // 4] + SUITS[card % 4]


GLYPH_BASE = {"s": 0x1F0A0, "h": 0x1F0B0, "d": 0x1F0C0, "c": 0x1F0D0}
GLYPH_RANK = {"A": 1, "T": 10, "J": 11, "Q": 13, "K": 14}
DECK = "tiles"   # "tiles": rank + suit on a card face; "glyphs": one playing-card character


def card_tile(card: str, dim: bool = False) -> Text:
    """One card, four cells wide: a cream face with the rank and suit in the suit's colour."""
    style = DIM_CARD if dim else f"bold {SUIT_COLOR[card[1]]} on {CARD}"
    if DECK == "glyphs":
        rank = GLYPH_RANK.get(card[0]) or int(card[0])
        return Text(f" {chr(GLYPH_BASE[card[1]] + rank)}  ", style=style)
    return Text(f" {card[0]}{SUIT_GLYPH[card[1]]} ", style=style)


def hidden_tile() -> Text:
    if DECK == "glyphs":
        return Text(" \U0001F0A0  ", style="#b5525c on #7a1f2b")
    return Text(" ╳╳ ", style="#b5525c on #7a1f2b")


def log_cards(cards: list) -> Text:
    """Cards without a face behind them, for the action feed."""
    out = Text()
    for card in cards:
        out.append(f"{card[0]}{SUIT_GLYPH[card[1]]} ", style=LOG_COLOR[card[1]])
    out.rstrip()
    return out


def put(row: Text, col: int, piece: Text, bg: str = "") -> Text:
    """`row` with `piece` drawn over it from cell `col`; `bg` fills the piece's unstyled background."""
    piece = Text().append_text(piece)       # the piece's own style becomes a span, so it outranks `bg`
    if bg:
        piece.stylize_before(f"on {bg}")
    return Text.assemble(row[:col], piece, row[col + piece.cell_len:])


def felt_rows(width: int = TABLE_W) -> list:
    """The table: a thin rounded brass rail around solid green felt. The felt's outer ring (the top and
    bottom rows, where bets sit, and two cells at each end) is a shade darker than its centre."""
    inner = width - 2
    ring = Text.assemble(("│", RAIL), (" " * inner, f"on {BETLINE}"), ("│", RAIL))
    centre = Text.assemble(("│", RAIL), ("  ", f"on {BETLINE}"), (" " * (inner - 4), f"on {FELT}"),
                           ("  ", f"on {BETLINE}"), ("│", RAIL))
    return [
        Text("╭" + "─" * inner + "╮", style=RAIL),
        ring.copy(), centre.copy(), centre.copy(), centre.copy(), ring.copy(),
        Text("╰" + "─" * inner + "╯", style=RAIL),
    ]


def slab(face: Text, colour: str) -> list:
    """A flat rectangle three rows tall: `face` between two blank rows of the same background colour."""
    blank = Text(" " * face.cell_len, style=f"on {colour}")
    return [blank, face, blank.copy()]


def board_rows(board: list, winning: set) -> list:
    """Five card slots, three rows tall: solid cream cards; undealt slots are darker patches of felt.
    When `winning` is not empty, cards outside it are greyed so the winning hand stands out."""
    rows = [Text(), Text(), Text()]
    for k in range(5):
        if k < len(board):
            dim = bool(winning) and board[k] not in winning
            card = slab(card_tile(board[k], dim), DIM_CARD.split(" on ")[1] if dim else CARD)
        else:
            card = slab(Text(" ·· ", style=f"#2f7d58 on {SLOT}"), SLOT)
        for row, piece in zip(rows, card):
            if k:
                row.append(" ")
            row.append_text(piece)
    return rows


def short(value: float, width: int = 4) -> str:
    """A non-negative amount in at most `width` (3 or 4) characters."""
    if value < (9.95 if width == 3 else 99.95):
        return f"{value:.1f}"
    if value < 999.5:
        return f"{value:.0f}"
    return f"{value / 1000:.0f}k" if width == 3 else f"{value / 1000:.1f}k"


def best_five(cards: list) -> set:
    """The five cards out of seven that make the hand."""
    return set(max(combinations(cards, 5), key=score_hand))


@dataclass
class Seat:
    name: str
    agent: object
    style: str
    stack: int
    net: int = 0
    hands: int = 0
    rebuys: int = 0
    note: Text = field(default_factory=Text)


class TableView:
    """Plays hands on one table and draws every step."""

    def __init__(self, seats: list, bb: int = 100, buy_in_bb: int = 100, hero_view: bool = False,
                 delay: float = 0.9, seed=None, console: Console = None):
        self.seats = seats
        self.n = len(seats)
        self.bb, self.sb = bb, bb // 2
        self.buy_in = buy_in_bb * bb
        self.hero_view = hero_view
        self.delay = delay
        self.rng = random.Random(seed)
        self.console = console or Console()
        self.button = self.rng.randrange(self.n)
        self.hand_no = 0
        self.log: list = []
        self.game = None
        self.holes: list = []
        self.winners: set = set()
        self.winning_cards: set = set()   # at showdown: the winners' best five
        self.split = False
        self.announced = 0                # board cards already named in the feed
        self.raises = 0

    # ── formatting ────────────────────────────────────────────────────────
    def num(self, amount: int) -> str:
        value = amount / self.bb
        return f"{value:.0f}" if abs(value - round(value)) < 0.05 else f"{value:.1f}"

    def position(self, seat: int) -> str:
        return POSITIONS[self.n][(seat - self.button) % self.n]

    def board_cards(self) -> list:
        return [card_name(c) for c in self.game.board]

    # ── drawing ───────────────────────────────────────────────────────────
    def pod(self, i: int) -> list:
        """A seat: a box four rows tall and POD_W cells wide, outlined like the rail. The position sits on the
        top border and what the seat is doing (its action and size, what it owes, or its hand at showdown) on
        the bottom one. Inside: a plate (name, stack, session winnings or this hand's result), then the hole
        cards. The outline is gold for the seat to act, green for a winner, red when all-in, dim when folded."""
        seat, game = self.seats[i], self.game
        folded, done = game.folded[i], game.done
        acting = not done and game.to_act == i
        winner = i in self.winners
        all_in = not folded and not done and game.stacks[i] == 0
        showdown = done and game.showdown
        show = i == 0 or not self.hero_view or (showdown and not folded)
        pos = self.position(i)

        if winner:
            mark, ink, bg = "★", DARK, WIN
        elif acting:
            mark, ink, bg = "▶", DARK, GOLD
        elif all_in:
            mark, ink, bg = " ", INK, RED
        else:
            mark, ink, bg = " ", "grey42" if folded else INK, PLATE
        plain = bg == PLATE
        net = seat.net / self.bb
        if all_in:
            money = [(f"{'ALL-IN':^9}", f"bold {ink} on {bg}")]
        else:
            if done and not folded:         # this hand's result, signed
                won = game.payoffs[i] / self.bb
                tail = ("+" if won > 0 else "-" if won < 0 else "") + short(abs(won), 3)
                tail_style = f"bold {(UP if won > 0 else DOWN if won < 0 else ink) if plain else ink}"
            elif abs(net) < 0.05:           # the session so far, as an arrow
                tail, tail_style = "", ink
            else:
                tail = ("▲" if net > 0 else "▼") + short(abs(net), 3)
                tail_style = "grey42" if folded else (UP if net > 0 else DOWN) if plain else ink
            money = [(f"{short(game.stacks[i] / self.bb):>4} ", f"{ink} on {bg}"), (f"{tail:<4.4}", f"{tail_style} on {bg}")]
        badge = (f"{pos:^5}", "grey50 on grey19" if folded else BADGE.get(pos, "bold grey70 on grey23"))
        name = (f"{mark}{seat.name:<5.5}", f"bold {ink} on {bg}")
        pad = (" ", f"on {bg}")
        edge = EDGE_OUT if folded else EDGE if plain else bg
        side = ("│", edge)

        if folded:
            cards, doing = Text(" " * (POD_W - 2)), Text("folded", style="grey35")
        else:
            lost = showdown and not winner
            if show:
                first, second = (card_tile(c, lost or (winner and showdown and c not in self.winning_cards))
                                 for c in self.holes[i])
            else:
                first, second = hidden_tile(), hidden_tile()
            cards = Text.assemble(" ", first, " ", second, " " * (POD_W - 12))
            if acting:
                doing = Text(f"{self.num(game.to_call)} to call" if game.to_call else "to act", style=GOLD)
            elif seat.note.plain:
                doing = seat.note
            elif not done and game.street == 0 and game.bets[i]:
                doing = Text(f"post {self.num(game.bets[i])}", style="grey50")
            else:
                doing = Text()
        label = doing.plain[:POD_W - 4]
        caption = [(f" {label} ", doing.style), ("─" * (POD_W - 4 - len(label)), edge)] if label \
            else [("─" * (POD_W - 2), edge)]
        return [
            Text.assemble(("╭", edge), badge, ("─" * (POD_W - 7), edge), ("╮", edge)),
            Text.assemble(side, name, pad, *money, pad, side),
            Text.assemble(side, cards, side),
            Text.assemble(("╰", edge), *caption, ("╯", edge)),
        ]

    def chips(self, i: int) -> tuple:
        """What a seat has on the betting line in front of it: the dealer button, then its bet this street."""
        game = self.game
        button = Text()
        if self.position(i) == "BTN":
            button = Text("(D)", style=f"bold {BUTTON}")
        bet = Text()
        if game.bets[i] and not game.done:
            bet = Text(f"● {self.num(game.bets[i])}", style=f"bold {GOLD}")
        return button, bet

    def status(self) -> list:
        """Three lines beside the board: the street and who is to act, or how the hand ended."""
        game, width = self.game, 18
        if not game.done:
            return [Text(STREET_NAMES[game.street], style=f"bold {MINT}"),
                    Text(f"▶ {self.seats[game.to_act].name}", style=f"bold {INK}"), Text()]
        winners = sorted(self.winners)
        names = " & ".join(self.seats[i].name for i in winners)
        pot = self.num(game.pot)
        if len(winners) == 1:
            who = f"★ {names} wins {pot}"
            how = self.seats[winners[0]].note.plain if game.showdown else "everyone folded"
        elif self.split:
            who = next(t for t in (f"★ split · {names}", f"★ {names} split", f"★ {names}", f"★ {len(winners)}-way split")
                       if len(t) <= width)
            each = f"{self.num(game.pot // len(winners))} each"
            how = next(t for t in (f"{self.seats[winners[0]].note.plain} · {each}", each) if len(t) <= width)
        else:
            who = next(t for t in (f"★ {names}", f"★ {len(winners)} winners") if len(t) <= width)
            how = "main and side pot"
        title = "SPLIT POT" if self.split else "SHOWDOWN" if game.showdown else STREET_NAMES[game.street]
        return [Text(title, style=f"bold {MINT}"),
                Text(who[:width], style=f"bold {WIN}"), Text(how[:width], style="#cfe8d8")]

    def table_rows(self) -> list:
        """The table as fifteen fixed-width rows: boxed seats above and below the felt; pot, board and status
        on it."""
        game, big = self.game, self.n > 6
        width, board_col, pod_cols = (BIG_W, BIG_BOARD_COL, BIG_POD_COLS) if big else (TABLE_W, BOARD_COL, POD_COLS)
        top, bottom = SEATING[self.n]
        blank = Text(" " * width)
        rows = [*[blank.copy() for _ in range(4)], *felt_rows(width), *[blank.copy() for _ in range(4)]]
        first, last = 3, width - 3          # the felt inside its darker ring

        for seats, box_row, bet_row in ((top, 0, 5), (bottom, 11, 9)):
            for col, i in zip(pod_cols[len(seats)], seats):
                for k, piece in enumerate(self.pod(i)):
                    rows[box_row + k] = put(rows[box_row + k], col, piece)
                button, bet = self.chips(i)
                at = min(max(col + 4, first), last - 11)
                rows[bet_row] = put(rows[bet_row], at, button, BETLINE)
                rows[bet_row] = put(rows[bet_row], at + 4, bet, BETLINE)

        label = f"POT {self.num(game.pot)}"
        tile_w = max(9, len(label) + 2)
        tile = slab(Text(f"{label:^{tile_w}}", style=f"bold {CARD} on {SLOT}"), SLOT)
        board = board_rows(self.board_cards(), self.winning_cards if game.done else set())
        status = self.status()
        for k in range(3):
            rows[6 + k] = put(rows[6 + k], board_col - 2 - tile_w, tile[k], FELT)
            rows[6 + k] = put(rows[6 + k], board_col, board[k], FELT)
            rows[6 + k] = put(rows[6 + k], board_col + 27, status[k], FELT)
        return rows

    def feed_header(self) -> Text:
        return Text.assemble(("♠", INK), ("♥", LOG_COLOR["h"]), ("♦", LOG_COLOR["d"]), ("♣", LOG_COLOR["c"]),
                             (f" HAND {self.hand_no}", f"bold {INK}"),
                             (f" · blinds {self.num(self.sb)}/{self.num(self.bb)}", "grey50"))

    def feed_entries(self, count: int) -> list:
        """The latest `count` actions, oldest first; the newest is the only bold line, older ones fade."""
        lines = self.log[-count:]
        if lines and lines[0].plain.startswith("── hand"):
            lines = lines[1:]               # no rule as the very first line
        rows = []
        for k, line in enumerate(lines):
            age = len(lines) - 1 - k
            entry = line.copy() if age < 4 else Text(line.plain, style="grey42")
            if age == 0:
                entry.stylize("bold")
            rows.append(Text.assemble(("│", GOLD if age == 0 else "grey30"), entry))
        return rows + [Text("│", style="grey19") for _ in range(count - len(rows))]

    def feed_rows(self, height: int, width: int) -> list:
        """The feed beside a table: a header, then the latest actions with the newest at the bottom."""
        rows = [self.feed_header(), *self.feed_entries(height - 1)]
        for row in rows:
            row.truncate(width, overflow="crop")
        return rows

    def feed_block(self) -> list:
        """The feed under a big table: a header, then the latest actions in columns, read down each column."""
        entries = self.feed_entries(FEED_COLUMNS * FEED_LINES)
        column = (BIG_W + 1) // FEED_COLUMNS
        for entry in entries:
            entry.truncate(column, overflow="crop", pad=True)
        return [self.feed_header()] + [Text.assemble(*entries[k::FEED_LINES]) for k in range(FEED_LINES)]

    def render(self) -> Group:
        """One frame. Every frame has the same height, so a Live display never jumps."""
        if self.game is None:
            return Group()
        rows = self.table_rows()
        feed_width = min(FEED_W, self.console.width - TABLE_W - GAP)
        if self.n > 6:
            rows += self.feed_block()
        elif feed_width >= 16:
            rows = [Text.assemble(row, " " * GAP, entry)
                    for row, entry in zip(rows, self.feed_rows(len(rows), feed_width))]
        for row in rows:
            row.no_wrap, row.overflow = True, "crop"
        return Group(*rows)

    # ── play ──────────────────────────────────────────────────────────────
    def say(self, *parts):
        self.log.append(Text.assemble(*parts))

    def view_for(self, i: int) -> View:
        game = self.game
        return View(
            hole=self.holes[i], board=self.board_cards(), street=game.street, pot=game.pot,
            my_bet=game.bets[i], cur_bet=max(game.bets), to_call=game.to_call, stack=game.stacks[i],
            can_fold=game.can_fold, can_raise=game.can_raise, min_raise_to=game.min_raise_to,
            max_raise_to=game.max_raise_to, bb=self.bb,
            opponents=self.n - sum(game.folded) - 1, raises_this_street=self.raises,
        )

    def apply(self, i: int, kind: str, amount: int):
        game, seat = self.game, self.seats[i]
        name = (f"{seat.name:<6}", INK)
        if kind == RAISE and not game.can_raise:
            kind = CALL
        if kind == FOLD and not game.can_fold:
            kind = CALL
        if kind == FOLD:
            game.fold()
            seat.note = Text("folded", style="grey35")
            self.say(name, (" folds", "grey50"))
        elif kind == CALL:
            to_call = game.to_call
            all_in = to_call >= game.stacks[i]
            game.check_call()
            if to_call == 0:
                seat.note = Text("check", style="grey70")
                self.say(name, (" checks", "grey70"))
            else:
                suffix = " all-in" if all_in else ""
                seat.note = Text(f"call {self.num(to_call)}", style=SKY)
                self.say(name, (f" calls {self.num(to_call)}{suffix}", SKY))
        else:
            amount = min(max(amount, game.min_raise_to), game.max_raise_to)
            cur_bet = max(game.bets)
            fraction = pot_fraction_of(amount, game.pot, cur_bet, game.bets[i])
            all_in = amount == game.max_raise_to
            verb = "bets" if cur_bet == 0 else "raises"
            game.raise_to(amount)
            self.raises += 1
            if all_in:
                verb = "shoves"
            seat.note = Text(f"{verb[:-1]} {self.num(amount)}", style=ORANGE)
            action = f" {verb} {self.num(amount)}"
            size = f" · {fraction:.1f}× pot" if round(fraction * 100) > 100 else f" · {fraction:.0%} pot"
            if 6 + len(action) + len(size) >= FEED_W:
                size = ""                   # never clip a line mid-word
            self.say(name, (action, ORANGE), (size, "grey50"))
        return kind, amount if kind == RAISE else 0

    def play_hand(self, live: Live, deck: list = None, button: int = None, title: str = None):
        """Plays one hand. `deck` and `button` fix the deal (for replays); `title` names it in the feed."""
        self.hand_no += 1
        self.button = (self.button + 1) % self.n if button is None else button
        for seat in self.seats:
            seat.note = Text()
            if seat.stack < 10 * self.bb:
                seat.stack = self.buy_in
                seat.rebuys += 1
        deck = deck or self.rng.sample(range(52), 2 * self.n + 5)
        self.holes = [[card_name(deck[2 * i]), card_name(deck[2 * i + 1])] for i in range(self.n)]
        self.game = pokerengine.Game([s.stack for s in self.seats], deck, self.button, self.sb, self.bb)
        self.winners, self.winning_cards, self.split, self.announced = set(), set(), False, 0
        self.raises = 0
        # Agents that keep their own copy of the hand (trained networks) follow every action.
        followers = [s.agent for s in self.seats if hasattr(s.agent, "observe")]
        for agent in followers:
            agent.new_hand([s.stack for s in self.seats], deck, self.button, self.sb, self.bb)
        self.say((f"── {title or f'hand {self.hand_no}'} ", "grey50"), ("─" * 14, "grey30"))
        street = 0
        self.show(live, 0.6)

        game = self.game
        while not game.done:
            i = game.to_act
            kind, amount = self.seats[i].agent.act(self.view_for(i))
            kind, amount = self.apply(i, kind, amount)
            for agent in followers:
                agent.observe(kind, amount)
            if not game.done and game.street != street:
                street = game.street
                self.raises = 0
                for seat in self.seats:
                    seat.note = Text()
                self.say((f"── {STREET_NAMES[street].lower()} ", MINT),
                         log_cards(self.board_cards()[self.announced:]))
                self.announced = len(game.board)
            if not game.done:
                self.show(live, 1.0)

        self.finish(live)

    def finish(self, live: Live):
        game = self.game
        board = self.board_cards()
        scores = {}
        if game.showdown:
            self.say(("── showdown", MINT), " ", log_cards(board[self.announced:]))
            scores = {i: score_hand(self.holes[i] + board) for i in range(self.n) if not game.folded[i]}
        for i, seat in enumerate(self.seats):
            payoff = game.payoffs[i]
            seat.stack = game.stacks[i]
            seat.net += payoff
            seat.hands += 1
            if payoff > 0 and not game.folded[i]:
                self.winners.add(i)
        if scores and not self.winners:     # a chop that only hands everyone their own chips back
            self.winners = {i for i in scores if scores[i] == max(scores.values())}
        winners = sorted(self.winners)
        self.split = len(winners) > 1 and len({scores.get(i) for i in winners}) == 1
        for i in scores:
            seat, won = self.seats[i], i in self.winners
            label = HAND_LABEL[hand_name(scores[i])]
            seat.note = Text(label, style=f"bold {WIN}" if won else "grey62")
            self.say((f"{seat.name:<6}", INK), (f" shows {label}", "grey62"))
            if won:
                self.winning_cards |= best_five(self.holes[i] + board)
        if not scores:
            for i in winners:
                self.seats[i].note = Text("wins", style=f"bold {WIN}")
        if self.split:
            names = " & ".join(self.seats[i].name for i in winners)
            line = f"{names} split {self.num(game.pot)}"
            self.say((line if len(line) < FEED_W else f"split pot · {self.num(game.pot // len(winners))} each", WIN))
        elif len(winners) == 1:
            self.say((f"{self.seats[winners[0]].name:<6}", WIN), (f" wins {self.num(game.pot)}", WIN))
        else:
            for i in winners:
                self.say((f"{self.seats[i].name:<6}", WIN), (f" wins +{self.num(game.payoffs[i])}", WIN))
        self.show(live, 2.6)

    def show(self, live: Live, beats: float):
        live.update(self.render(), refresh=True)
        if self.delay > 0:
            time.sleep(self.delay * beats)

    def run(self, hands: int, screen: bool = False):
        with Live(console=self.console, screen=screen, auto_refresh=False) as live:
            for _ in range(hands):
                self.play_hand(live)


def baseline_seats(players: int, styles: list, bb: int, buy_in_bb: int, seed=None) -> list:
    rng = random.Random(seed)
    return [
        Seat(NAMES[i], HeuristicBot(styles[i % len(styles)], seed=rng.getrandbits(32)),
             styles[i % len(styles)], buy_in_bb * bb)
        for i in range(players)
    ]


def main():
    parser = argparse.ArgumentParser(description="Watch poker hands play out in the terminal.")
    parser.add_argument("--players", type=int, default=6, choices=range(2, 10))
    parser.add_argument("--hands", type=int, default=20)
    parser.add_argument("--delay", type=float, default=0.9, help="seconds per action (0 = as fast as possible)")
    parser.add_argument("--styles", nargs="+", default=DEFAULT_STYLES, choices=sorted(STYLES),
                        help="temperament of each seat, in seat order")
    parser.add_argument("--hero-view", action="store_true", help="hide other players' cards until showdown")
    parser.add_argument("--buy-in", type=int, default=100, help="starting stack in big blinds")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--deck", choices=["tiles", "glyphs"], default="tiles",
                        help="tiles: A♠ on a white tile; glyphs: single playing-card characters")
    parser.add_argument("--fullscreen", action="store_true", help="take over the whole terminal")
    parser.add_argument("--agent", default=None, metavar="CHECKPOINT",
                        help="seat a trained network (from pokerStats.learn.train) as Hero in seat 0")
    parser.add_argument("--agent-seats", type=int, default=1,
                        help="how many seats the trained network takes (seat 0 upward)")
    opts = parser.parse_args()

    global DECK
    DECK = opts.deck
    seats = baseline_seats(opts.players, opts.styles, 100, opts.buy_in, opts.seed)
    if opts.agent:
        from pokerStats.learn.agent import NetAgent
        from pokerStats.learn.net import load
        net, _ = load(opts.agent)
        for i in range(min(opts.agent_seats, opts.players)):
            seats[i].agent, seats[i].style = NetAgent(net, i, seed=opts.seed), "net"
            if i:
                seats[i].name = f"Net{i + 1}"
    view = TableView(seats, bb=100, buy_in_bb=opts.buy_in, hero_view=opts.hero_view,
                     delay=opts.delay, seed=opts.seed)
    try:
        view.run(opts.hands, screen=opts.fullscreen)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
