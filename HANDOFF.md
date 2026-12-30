# Handoff: continue on the new computer

Written 30 December 2026. **Goal:** a No-Limit Texas Hold'em player that is superhuman at every table size from 2 to 9 players, learning by playing itself and from its own thinking.
It is not there yet. This page says how to start, what we have, what we learned, and what to do next.

## Start here

1. Install [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/), then:
   ```bash
   git clone https://github.com/juan-garassino/pokerstats.git && cd pokerstats
   uv sync
   uv run --no-sync pytest tests/test_engine.py tests/test_learn.py tests/test_search.py tests/test_think.py tests/test_imagine.py tests/test_preflop.py -q
   ```
2. Measure the computer before planning around it: `make speed`, then `make speed TABLES=8192` and `TABLES=16384`. Keep the fastest that fits in memory. The old computer (M4 Pro, 24 GB) showed about 750 to 1,400 hands per second with 4,096 tables, always while busy with other work; `make speed` itself gave 743.
3. Start the three jobs, each in its own terminal. The lessons come first because they are not in git and training needs them:
   ```bash
   make lessons MINUTES=600        # solves hands all the time
   make train-more TOTAL=600       # start this about 40 minutes later; it learns from the lessons if there are any when it starts
   make referee                    # scores it every 30 minutes and keeps the strongest version
   ```
4. Open Claude Code in the folder and say: *"Read HANDOFF.md, docs/PLAN.md and CLAUDE.md, then continue towards the goal."*

Keep the computer plugged in and awake (`caffeinate -is`). To stop a run, stop the program; `make train-more` goes on from its last save.

## The networks in `models/`

| File | What it is |
|---|---|
| **`quiet_9.pt`** | **The best so far, and the default everywhere.** The third run of 30 December (63.0M hands): `taught_9` plus 100 minutes with the quieter reward |
| `taught_9.pt` | The night of 29 to 30 December: the first one taught with solved hands |
| `all_sizes_9.pt` | The old best (335.6M hands of plain self-play). The fixed yardstick: every run is scored against it |
| `leaf.pt` | Values hands at the end of the flop; search on the flop needs it (`--leaf models/leaf.pt`) |

## Where it stands

`quiet_9.pt`, measured on 30 December. BB/100 is big blinds won per 100 hands; ± is one standard error.

| Question | Result | Target |
|---|---|---|
| Against the old best, cash, 2 to 9 players | +13.1, +8.5, +8.7, +8.6, +9.8, +4.9, +4.3, +3.3 (± 3.6 falling to ± 2.2) | keeps growing |
| Against the old best, prize money, 2 / 6 / 9 players | +13.1 ± 1.8 / +5.8 ± 1.0 / +6.2 ± 0.9 | keeps growing |
| Whole tournaments against the old best, 6 / 9 players | +3.2% ± 1.5 / +7.8% ± 1.2 of a buy-in | keeps growing |
| Left behind before the flop, 2 / 6 / 9 players | 18 ± 2 / 51 ± 13 / 25 ± 19 BB/100 (`taught_9` at 6: 202 ± 15) | under 20 |
| Thinking ahead before the flop and with 3+ players, 6 players, against its own network | **+62 ± 15 BB/100** over 6,349 hands | also against a different network |
| River leak (perfect opponent, 200 spots) | 10.2% of the pot (`taught_9`: 10.5%) | under 10% |
| Turn leak (48 spots) | not measured yet (`taught_9`: 23.3%) | under 25% and falling |
| Slumbot, 2 players, with search (network `taught_9`) | +16.5 ± 29.6 less card luck, −28.9 ± 28.9 raw, 3,827 hands: about level | clear win over 25,000 hands |
| Strong human players | not tried | clear win at 2, 6 and 9 players |

On the river its habits are close to balanced play: it bluffs weak hands 37% of the time (balanced 29%), catches bluffs 42% (43%), and re-raises a raise with a very strong hand 90% (100%).
**So: clearly better than everything before it, about level with Slumbot, and nothing yet that proves professional or superhuman play.**

## What was holding it back, and what fixed it

1. **Self-play went in circles.** It kept beating its last version without getting better. Every update is now pulled towards a slow average of the network (`--anchor 0.2 --anchor-decay 0.99 --clip 0.05`).
   The average (`*_avg.pt`) is the network to keep.
2. **The reward was mostly card luck.** The decision itself explains 2.3% of the result on the river and 0.02% on the flop.
   - `--other-cards 4`: each flop, turn and river is compared with four others that could have come. This takes out luck and moves no average.
   - `--preflop-carry 0.3`: play before the flop is judged mostly by the value of the flop it reaches. Proven: more than the old reward in all five matches. `--later-carry 0.3` does the same for the flop and turn, not yet proven.
   - The value estimate always learns from real results, never from the quieter reward, so it cannot come to believe itself.
3. **Options had died out.** It almost never re-raised a re-raise, and its opponents (itself) never learned to defend. An exploration bonus cannot bring back an option whose chance is near zero.
   The quieter reward alone brought most of it back (202 to 51 BB/100). `--options 0.005` goes further: it pushes every legal option before the flop back above 0.5% and fades to nothing by 60% of the
   run, a bonus that goes away once it has done its work. It is not yet proven to help overall (see next steps).
4. **Learning from solved hands works, but only beside self-play.** Many different situations with 128 hands each, and answers to actions that "should never come", matter more than long solves.

### The reward, in one paragraph
The reward is what the hand wins or loses, in big blinds or prize money. Nothing is paid for bluffing, aggression or any other style: a flat bonus for bluffing teaches bad bluffs. Changes are allowed if
they only remove luck (average zero over a hand) or if they fade out. Behaviour has to emerge, and the skills exam shows whether it does.

## Tried and dropped (do not repeat without a new reason)
- More exploration everywhere: 0.035 ruins a strong network within minutes, 0.015 within half an hour.
- A value for every action (`--judge`): the noise comes from the cards, not from the choices. Worth one more try only with a much bigger network.
- Teaching the network to guess the opponent's strength (`--reading`): stops at about 10% explained, whatever the number of hands. Exact tracking reaches 18%.
- Explaining wrong bluffs by blocking cards (1 to 4%) or by unstable solver answers (they agree 94 to 99%). What is off is how much it bluffs in each situation.
- Random bet sizes in the lessons (`think --free-sizes`): it already answers sizes it was never taught almost as well (0.186 against 0.174).
- A bigger network on the same lessons (it memorised more), swapping suits, weight decay.

## Next steps, most important first
1. **The options push, tried properly.** The fourth run had three changes at once (`--options 0.005`, `--later-carry 0.3`, more exploration: 0.01 falling to 0.005) and was stopped at 65 of 320 minutes.
   It then left less behind before the flop (36 ± 12) and leaked less on the river (9.1%), but lost all six matches against `quiet_9` (−2.9 ± 2.3, −4.1 ± 1.7, −7.1 ± 1.4 in cash at 2 / 6 / 9 players).
   Whether that was the passing cost of exploring or a bad recipe is not known. So: `make train-more EXTRA="--options 0.005"` with the usual low exploration, to the end, against the same run without it;
   then `--later-carry 0.3` on its own. Goal: under 20 BB/100 in the preflop exam at 6 players without losing matches. Check 2 and 9 players too.
2. **Turn leak:** more and more varied solved turns. The turn is the weakest street that we can measure.
3. **Learn from thinking ahead: the AlphaZero loop for full tables.** `imagine.py` wins +62 ± 15 BB/100 at 6 players against its own network (0.5 s per decision). First repeat it against a different network
   (`uv run --no-sync python -m scripts.ahead --minutes 60`, which plays `all_sizes_9`) and at 2 and 9 players: part of the gain may be that it knows exactly how its opponents, copies of itself, will answer. If it wins against itself **and** a different network, turn its answers into lessons as `think.py` does with the solver's. That is the AlphaZero loop for
   play before the flop and for full tables. If it does not, look first at `firmness` and the number of imagined deals.
4. **Ranges as inputs:** telling the network what both sides can hold brought it 17% closer to balanced play on new rivers. It needs exact tracking during training, about half the speed: now affordable.
5. **A bigger network** once there are several times more lessons.
6. **Proof:** 25,000 hands against Slumbot with search (`--search --leaf models/leaf.pt --record FILE.csv` keeps every hand), then strong human players at 2, 6 and 9 players.

## How to judge a network
- Take every exam in `README.md`. Matches between our own networks misled us more than once.
- Compare averaged networks with averaged ones. The raw network of a run that explores looks much worse than it is.
- ± is one standard error; believe a difference from about two. Slumbot results are "less card luck": our result minus Slumbot's own on the same cards.
- Score long runs against `all_sizes_9.pt`, never against their own recent versions.
- Try a change against the same run without it, from the same start and for the same time.
- `taught_9` and `all_sizes_9` leak tests use fixed spots (`models/river_spots.json`); never train on them.

## Rules agreed for this project
- The player never sees other players' cards. Only the value estimate does, and only in training.
- Training is self-play. Bots, Slumbot, older versions and people are tests.
- It should understand the game, not fit one opponent or one test. Our own code; papers are for understanding.
- Finished networks go in `models/` (small, without trainer state); work in progress stays in `checkpoints/`.
- Never delete networks, data, logs or branches until the owner says what and when. Ask before spending money on machines.
- Every new piece of training code comes with a small test that runs on a processor.
- Reading or operating tables on real poker sites is not part of this work.

## Good to know
- Apple graphics chips keep compiled code for every batch size, which once filled 16 GB in two hours. Batches now come in a few sizes; keep it that way.
- Tests, lessons and training fight for the same processor. With two computers, train on the fast one and solve lessons and play Slumbot on the other (copy `checkpoints/solved/*.npz` across; the training picks up new files).
- Lesson files must be made again if the network's inputs change.
- Run `make engine` after editing `engine/src`, but not while a training run uses the same environment.
