# Rebuild report — 24 Dec 2026

Branch `engine-rewrite`, nothing committed. The plan this follows is
`~/.claude/plans/32223a65-aaf1-4e02-9ab5-9a6af7ea65d0-drafts/plan-for-review.md`.

## Where it stands

The simulator is now exact and fast, raises can be any size, and a new self-play learner beats
every baseline bot after one night on the Mac. It is not yet at expert
level: against Slumbot, the public heads-up reference bot, it loses 40 BB/100 (± 24, 4,500 hands).

## Done

### 1. Rules-exact simulator in Rust (`engine/`, Python module `pokerengine`)
- No-Limit Hold'em for 2-6 players with integer chips: correct turn order (including heads-up),
  big-blind option, minimum raise, short all-ins that do not reopen betting, side pots, uncalled
  bets returned, odd chips.
- The old Python environment was wrong in ways that mattered: a street ended on the first check,
  the big blind never got to act after limps, heads-up order was reversed, and a raise size was
  not tied to the pot.
- Proof: 18 rule tests, a 300,000-hand chip-conservation test, and **2,000,000 hands identical to
  PokerKit at every decision and in payoffs** (1,619 differed only by PokerKit's odd-chip
  convention).
- Speed on one core: about 4.5M random hands/s heads-up and 1.05M six-handed (old environment:
  about 9,000).

### 2. Flexible raising
- The engine accepts any amount between the minimum raise and all-in.
- The learner chooses among fold, call, min-raise, ten pot-fraction bands and all-in; the exact
  chip amount is drawn inside the chosen band.

### 3. Terminal table (`pokerStats/viewer.py`)
- Rich viewer, 11 lines for any table size: rounded rail, felt, card tiles in four suit colours,
  gold plate on the player to act, green plate on the winner, action feed with sizes as a share of
  the pot.
- Went through a designer and critic loop (three passes).
- `make watch PLAYERS=6`, or with a trained agent as Hero:
  `uv run python -m pokerStats.viewer --players 2 --agent checkpoints/hu_night.pt --styles tight`

### 4. Self-play learner (`pokerStats/learn/`)
- AlphaHoldem-style: one network with a policy and a value output, trained only by playing itself
  on thousands of tables at once.
- Input: cards as learned embeddings, the full betting history with sizes, seats relative to the
  player, stacks 20-200 BB.
- Reward: the real result of the hand in big blinds, nothing hand-written. All-in hands are scored
  by their average over runouts. The value output sees all hole cards during training only.
- Opponents: itself, a pool of its own past versions, and a small share of always-call players.
- Speed on the Mac: about 10,000 hands/s heads-up, 1,800 six-handed.

### 5. Results so far (heads-up, `checkpoints/hu_night.pt`, 147M hands, 4 hours)

| Opponent | Win rate (BB/100) | Hands |
|---|---|---|
| always-call | +876 ± 10 | 102,400 |
| random | +258 ± 7 | 102,400 |
| first mini run (1.8M hands) | +113 ± 6 | 61,440 |
| station bot | +130 ± 33 | 3,000 |
| maniac bot | +65 ± 45 | 3,000 |
| loose bot | +62 ± 38 | 3,000 |
| tight bot | +61 ± 33 | 3,000 |
| nit bot | +57 ± 23 | 3,000 |
| **Slumbot** (public reference bot, 200 BB deep) | **−40 ± 24** | 4,500 |

Known weaknesses seen in its play: it limps 85% of buttons and almost never opens with a raise,
and it folds A-K offsuit to a 100 BB shove 96% of the time.

The first 35-minute mini run (1.8M hands) lost to every bot; the fix was a decaying exploration
bonus, always-call opponents in the mix, and 80 times more hands.

### 6. Tests and docs
- `cargo test --release` in `engine/`: 21 tests. `tests/test_engine.py` and `tests/test_learn.py`:
  17 tests, including a 5-second training run from scratch that must beat random play.
- `CLAUDE.md`, `pokerStats/CLAUDE.md`, `README.md` and the `Makefile` describe the engine, the
  viewer and the learner (`make engine-test`, `make engine-diff`, `make watch`, `make train-mini`,
  `make learn-test`).

### 7. One network for every table size (2-6 players)
- The network's input has the same shape at any table size (six seat slots, positions, who has
  folded, player count), so one network can play them all. `pokerStats/learn/envs.py` steps tables
  of different sizes in one batch; `--players 2 3 4 5 6` trains on all of them
  (`make train-all`). Default share of tables: 30% heads-up, 15% three-handed, 10% four-handed,
  15% five-handed, 30% six-handed.
- Why one network: card, board and bet-sizing knowledge is shared; most six-handed pots are
  heads-up after the flop; and a six-seat table is often short-handed, which separate networks
  would not cover.
- The first all-sizes run starts from the heads-up agent's weights and is queued after the
  six-player run. It is accepted only if it holds its own against the specialists at their own
  table size.

## To do, in order

1. **All-sizes agent.** Run queued (`checkpoints/all_sizes.pt`). Then compare it against the
   heads-up specialist (`hu_147M.pt`) and the six-player specialist (`six_first.pt`, 3-hour run in
   progress) at their own table sizes, and against the baseline bots at every size.
2. **Long heads-up run on a rented GPU.** The Mac run saw 147M hands; published agents of this kind
   train on billions. Same script: `python -m pokerStats.learn.train --players 2 --minutes N
   --tables 16384 --device cuda`. Likely also a larger network. Not started.
3. **Exploitability check.** A local best-response test, so strength is not judged only by who it
   happens to beat. Not started.
4. **Search at decision time** (the other half of an "Alpha" agent): track the range of hands each
   player can hold and solve the rest of the hand from the turn onward, then extend to the flop
   with the network's value estimates. Not started; it is the largest remaining piece.
5. **Opponent memory** across hands, to adapt to player types. Not started.
6. **Cleanup.** `pokerStats/rl/` and `pokerStats/cfr/` (old trainers on the wrong rules), their
   tests and old scripts are still in the repo. One old test already fails
   (`tests/test_renderer.py::test_render_table_output`). Delete once you agree the new learner
   replaces them; `equity/` and `reference/` stay.
7. **Commit.** Everything is uncommitted on `engine-rewrite`.

## Not part of this work

Reading or operating real PokerStars tables. The engine, training and evaluation are in scope; the
part that drives a live site is not something I will build.

## Things to know

- Running the old test suite overwrites the tracked `checkpoints/final.pt`; I restored it from git.
- `cargo build --features python` on its own fails at link time; build through `make engine` or
  `uv sync`.
- The Slumbot client (`python -m pokerStats.learn.slumbot`) sends only game actions to
  slumbot.com, anonymously.
