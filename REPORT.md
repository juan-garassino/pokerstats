# Report: how the player got here (24 to 30 December 2026)

Everything is on `main`. To continue the work, read `HANDOFF.md`; the plan and all measurements are in `docs/PLAN.md`. Sections 1 to 10 were written as the work
went on, so their "still to do" remarks are history; section 11 is the latest.

## Where it stands

The simulator is exact and fast, one network plays 2 to 9 players with any bet size, and it learns from self-play and from hands it solved itself. It is clearly better than
every earlier version, and close to balanced play on the river. **It is not proven to be at professional level**: with search it is about level with Slumbot, the public two-player
reference bot, and it has not played strong humans.

## Done

### 1. Rules-exact simulator in Rust (`engine/`, Python module `pokerengine`)
- No-Limit Hold'em for 2-9 players with integer chips: correct turn order (including heads-up),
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

### 7. One network for every table size (2-9 players)
- The network's input has the same shape at any table size (nine seat slots, positions, who has
  folded, player count), so one network can play them all. `pokerStats/learn/envs.py` steps tables
  of different sizes in one batch; `--players 2 3 4 5 6 7 8 9` trains on all of them
  (`make train-all`). Default share of tables: 22% heads-up, 22% six-handed, 20% nine-handed,
  and 6-8% for each size in between. Checkpoints saved before the nine-seat change still load
  (their weights are converted on loading).
- Why one network: card, board and bet-sizing knowledge is shared; most six-handed pots are
  heads-up after the flop; and a six-seat table is often short-handed, which separate networks
  would not cover.
- The all-sizes run starts from the heads-up agent's weights.

### 8. All-sizes network, first results (24 Dec, about 13M hands of mixed-table self-play)
Training is pure self-play: 70% of tables are the current network in every seat, 30% are the
current network against an earlier version of itself. Bots and always-call players are used only
to measure.

Current network against the heads-up specialist `hu_147M.pt` (51,200 hands per match, BB/100):

| Table | Current among specialists | Specialist among current |
|---|---|---|
| Heads-up | +7.5 ± 5.4 | +1.2 ± 5.4 |
| 3 players | +28.5 ± 5.7 | −19.1 ± 6.0 |
| 6 players | +56.5 ± 5.5 | −82.3 ± 7.4 |

It also beats its own version from 80 minutes earlier at every size (+11 to +24 BB/100).

Six-handed, first to enter the pot, it raises 19% from UTG, 23% HJ, 25% CO and 55% on the button:
it has learned position without being told.

Hourly readings are appended to `checkpoints/progress.log` while a run is tracked.

## Not part of this work

Reading or operating real PokerStars tables. The engine, training and evaluation are in scope; the
part that drives a live site is not something I will build.

## Things to know

- Running the old test suite overwrites the tracked `checkpoints/final.pt`; I restored it from git.
- `cargo build --features python` on its own fails at link time; build through `make engine` or
  `uv sync`.
- The Slumbot client (`python -m pokerStats.learn.slumbot`) sends only game actions to
  slumbot.com, anonymously.

### 9. Second day of self-play (24 Dec) and nine-seat tables
- **Exploitability fell.** A network trained for 40 minutes only to beat a frozen snapshot
  (`pokerStats/learn/exploit.py`) won +54.3 BB/100 (± 5.1) heads-up from the ~160M-hand snapshot and
  lost −13.9 (± 3.3) to the ~185M-hand one. One run each; a 40-minute exploiter is a weak attacker.
- **Old yardsticks went flat.** Against the heads-up specialist and the baseline bots the hourly
  readings did not move after ~158M hands, so those no longer measure progress.
- **Slumbot:** −31.8 BB/100 (± 26.8) over 4,500 hands at ~160M hands, against −40.3 before. Not a
  measurable change; a ~25,000-hand match is needed to see 10 points.
- **Style (heads-up river, 185M hands):** bets 40% of no-pair hands, 30% of one-pair, 51% of two pair
  or better. Known leak: bluffs are sized at about 122% of the pot, value bets at about 65%.
- **Nine seats.** Engine, encoder, network and viewer handle 2-9 players. 300,000 random hands with
  2-9 players match PokerKit at every decision and in payoffs. Six-seat checkpoints load into the
  nine-seat layout and play 2-6 players identically. Training continues from those weights on all
  sizes (`checkpoints/all_sizes_9.pt`).
- **Viewer:** every seat in its own box; 15 lines for 2-6 players, 19 for 7-9.

Still to do: long Slumbot match, larger network on a GPU, search at decision time, opponent memory.

### 10. Search, and a better trainer (28-29 Dec)
- **Search works heads-up.** The agent solves the river and turn instead of trusting the network's first
  answer. Against the same network without search (`all_sizes_9.pt`, 335.6M hands): river only +15.3 ± 4.1 BB/100
  over 40,000 hands; turn and river +22.0 ± 7.7 over 12,000.
- **Slumbot with search:** +13.3 ± 26.2 BB/100 over 3,999 hands. Better than the two earlier losses, but too few
  hands to claim a win.
- **Trainer fixed.** Exploration bonus 0.05 falling to 0.01 (it was 0.008 to 0.002), a learning rate that falls
  tenfold, no past versions as opponents, and checkpoints that continue exactly after a restart. A 10-hour run at
  all table sizes started on 29 Dec (`checkpoints/self1.pt`); no strength result yet.

### 11. Finding out what held it back (29-30 Dec)
- **Self-play went in circles.** Fixed by pulling every update towards a slow average of the network (`anchor.py`).
- **Matches between our own networks misled us**, so there are now tests that do not depend on who it plays: the river and turn leak (`leaks.py`), the skills exam (`skills.py`) and
  the exam for play before the flop (`preflop.py`).
- **Learning from solved hands** (`think.py`) cut the river leak from 17.3% to 10.5% of the pot and the turn leak from 35.5% to 23.3% in one night.
- **The reward was mostly card luck.** Comparing each flop, turn and river with others that could have come, and judging play before the flop mostly by the flop it reaches, made
  decisions about five times clearer to learn from. Same start, same 100 minutes: it gained more than the old reward in all five matches.
- **Options had died out.** The network almost never re-raised a re-raise, and learning from play alone cannot bring back something it never tries. That cost about 200 BB/100 at 6 players.
  A push that keeps every option tried, and fades out during the run, brought them back.
- **Thinking ahead before the flop and with three or more players** (`imagine.py`) is built and wins +62 ± 15 BB/100 at 6 players against its own network; not yet tested against a different one.
