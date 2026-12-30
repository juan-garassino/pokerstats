# PokerStats

A No-Limit Texas Hold'em player that learns by playing against itself and thinks ahead before it acts. One network plays every table size
from 2 to 9 players, for cash or for prize money, with any bet size.

**Picking this up on another computer? Start with [HANDOFF.md](HANDOFF.md).** Results and next steps are in [docs/PLAN.md](docs/PLAN.md), the longer story is in
[REPORT.md](REPORT.md).

## How it works

1. **The game** (`engine/`, Rust): exact rules for 2 to 9 players. 2,000,000 hands matched PokerKit at every decision.
2. **Self-play** (`pokerStats/learn/selfplay.py`): thousands of tables at once, all seats played by the same network. The reward is what the hand wins or loses,
   with most of the card luck taken out.
3. **Learning from its own thinking** (`think.py`): hands from self-play that get down to two players are solved for both sides at once, and the network learns the answers.
4. **Thinking at the table** (`search.py`): it keeps track of the hands each player can hold, judged only by how they have played, and solves the rest of the hand before it acts.
   `imagine.py` does this before the flop and with three or more players; it is new, and so far tested only against its own network.

The player never sees anybody else's cards. Bots, older versions and [Slumbot](https://www.slumbot.com) are only used as tests, never for training.

## Set up

Needs [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                         # installs everything and builds the engine
uv run --no-sync pytest tests/test_engine.py tests/test_learn.py tests/test_search.py -q
```

## Watch it play

```bash
make highlights PLAYERS=6                       # its most notable hands, replayed at the table
uv run --no-sync python -m pokerStats.viewer --players 6 --agent models/quiet_9.pt --agent-seats 6
make watch PLAYERS=6                            # simple bots, no network
```

## Train it

```bash
make speed                                      # hands per second on this computer (3 minutes)
make lessons MINUTES=600                        # solve hands to learn from; leave it running beside the training
make train-more TOTAL=600                       # train every table size; run it again to continue after a stop
make referee                                    # beside it: scores the run every 30 minutes and keeps its strongest version
```

Networks in progress go to `checkpoints/` (not in git). The one to keep is `*_avg.pt`, a running average of the run. Finished networks go in `models/`.

## Test it

Every new network takes all of these. Beating our own older networks is not enough: it has misled us before.

| Command | Question |
|---|---|
| `make duel MODEL=new.pt AGAINST=old.pt` | Does it win against another network, at 2, 6 and 9 players? |
| `make preflop MODEL=new.pt` | What would better choices before the flop have earned? |
| `uv run --no-sync python -m pokerStats.learn.leaks --models new.pt old.pt` | How much of the pot does a perfect opponent win on the river? Add `--street turn --count 48` for the turn |
| `make skills MODEL=new.pt` | Does it bluff, trap, catch bluffs and fold as balanced play would? |
| `uv run --no-sync python -m scripts.exam_formats new.pt old.pt` | Every table size and format, and whole tournaments |
| `uv run --no-sync python -m scripts.ahead --model new.pt` | What is thinking ahead before the flop and with 3+ players worth? |
| `uv run --no-sync python -m pokerStats.learn.slumbot --model new.pt --hands 2000 --search --leaf models/leaf.pt` | How does it do against Slumbot, with 2 players? Needs internet |

## Layout

```
engine/              rules, solver and hand evaluator (Rust); `make engine` after editing
pokerStats/learn/    the network, self-play, lessons, search and the exams
pokerStats/viewer.py the table in the terminal
models/              finished networks
scripts/             matches, referee, and training on a Linux GPU machine (`gpu_train.sh`)
tests/
```

`pokerStats/rl`, `pokerStats/cfr` and the `train-*`, `ppo-*`, `cfr-*` and `demo*` commands in the Makefile are the first version of this project. They run on an old
simulator with wrong betting rules and are kept only for reference, as are `reference/` and `pokerStats/vision/`.

## Not part of this project

Reading or operating tables on real poker sites.
