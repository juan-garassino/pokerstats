# PokerStars AI — CLAUDE.md

A No-Limit Hold'em player for 2 to 9 players that learns by self-play and from hands it solved itself. **Read `HANDOFF.md` first**: goal, state, what was learned, next steps and the
rules agreed for the project. The live work is `engine/` and `pokerStats/learn/`, described under "Rust engine" below.

Everything from "Key data types" on, and the `reference/` files, describe the first version (screen reading and the old trainers). It is kept for reference and is not being worked on;
reading or operating tables on real poker sites is out of scope.

---

## Project structure

```
POKERSTATS/
├── pokerStats/               # main package — legacy code lives here
├── reference/                # modern reference implementations (read-only source of truth)
│   ├── pokerstars_capture.py     Screen capture + ROI pixel map (1920x1080 6-max)
│   ├── pokerstars_detector.py    YOLO inference -> GameState dataclass
│   ├── dataset_builder.py        Synthetic card dataset generator (52 classes)
│   ├── train_yolo.py             YOLOv8s training + validation + ONNX export
│   ├── opponent_tracker.py       OCR seat names, poll actions, detect bluffs
│   ├── hand_history_db.py        SQLite: hands / actions / opponents / showdowns
│   ├── decision_engine.py        GTO rule engine (equity + pot odds + exploit)
│   ├── action_executor.py        pyautogui UI controller with jitter timing
│   ├── autonomous_agent.py       Main self-playing loop
│   ├── poker_env.py              NLHE Gym environment (core RL training env)
│   ├── ppo_agent.py              PPO actor-critic with action masking
│   ├── self_play_trainer.py      3-phase curriculum: self-play -> league -> archetypes
│   ├── ascii_renderer.py         Terminal card/table renderer
│   ├── rl_live_bridge.py         Loads PPO checkpoint, hot-swaps into live agent
│   └── main.py                   Entry point for detection-only / calibration mode
├── notebooks/                # exploratory work and experiments
├── scripts/                  # one-off utility scripts
├── tests/                    # test suite
├── CLAUDE.md
├── Makefile
├── requirements.txt
└── setup.py
```

### Rust engine (`engine/`, Python module `pokerengine`)
The source of truth for game rules. Exact No-Limit Hold'em for 2-9 players, integer chips
(`MAX_PLAYERS` in `game.rs`; the encoder widths in `python.rs` and the sizes at the top of
`pokerStats/learn/net.py` follow it).

- `engine/src/game.rs` — `State`: blinds, turn order, min-raise, reopening, side pots, payoffs.
- `engine/src/table.rs` — prize money (independent chip model), random prize structures, and each seat's
  remembered habits. Results in prize-money hands are scaled so that winner-takes-all equals chips.
- `engine/src/eval.rs` — 5-7 card evaluator. Cards are `0..52`, `rank = c // 4`, `suit = c % 4`
  in `"23456789TJQKA"` x `"cdhs"` order.
- `engine/src/python.rs` — `Game(stacks, deck, button, sb, bb)` for one table with an explicit
  deck; `BatchEnv(tables, players, stack, sb, bb, seed, stack_range, ev_samples)` for many
  tables as NumPy arrays: `reset(stacks, mask, decks, buttons)`, `step(kind, amount, auto_reset)`,
  `encode()` (the learner's input, relative to the player to act: cards, seats, betting history
  with sizes, legal range, plus `finished` / `final_payoff` in BB for hands that just ended),
  `observe`; `random_playouts` for benchmarking.
- Actions: `0` fold, `1` check/call, `2` raise-to `amount` (total street commitment). Any amount
  between `min_raise_to` and `max_raise_to` is legal; sizing menus live in `pokerStats/sizing.py`.
- `engine/src/solve.rs` — `Solver`: solves the turn/river for whole ranges once two players are left, at any table size
  (discounted regret minimisation). With a `LeafNet` it also solves the flop, stopping where the turn is dealt
  (`engine/src/flop.rs`). From Python: `Solver(game, ranges, path)`, `.run(n)`, `.strategy(path)`,
  `.exploitability()`. Checked in `engine/tests/solver.rs`, including a spot with an exact answer;
  `cargo run --release --bin solve_bench` prints turn solve times and accuracy.
- `engine/src/odds.rs` — hand strength, chance to end up best and outs, given to the network by `net.to_tensors`
  (`pokerengine.card_odds`). The share against the real opposing hands goes only to the value estimate, never to the policy.
- `engine/tests/rules.rs` — one test per rule. `tests/engine_diff.py` replays random hands
  against PokerKit. Run both after any change to `game.rs`.
- After editing `engine/src`, run `make engine` to rebuild it into the environment.

New Python code on top of the engine: `pokerStats/sizing.py` (pot-fraction sizing),
`pokerStats/bots.py` (baseline bots), `pokerStats/viewer.py` (Rich terminal table,
`make watch`), and the self-play learner `pokerStats/learn/`:

- `actions.py` — 14 actions: fold, call, min-raise, ten pot-fraction raise bands (exact amount
  drawn inside the band), all-in. `legal_bands(obs)` and `to_engine(...)`.
- `net.py` — `PokerNet`: card embeddings + betting-history tokens + seat features. The policy
  sees only the acting player's view; the value head also gets opponents' hole cards and is
  used in training only. The layout of `BatchEnv.encode()` and the sizes at the top of `net.py`
  must stay in sync.
- `selfplay.py` — `Config`, `Trainer`: PPO over thousands of tables, reward = the seat's hand
  result in BB (all-ins scored by average over runouts), no shaping. Every seat is the current network
  (`pool_fraction` > 0 would add past versions; off by default). Exploration and learning rate fall over the run.
  `--all-formats` adds antes, 5-300 BB stacks, prize money, and tables where some seats are the current network
  with a habit (`style_share`); their play is not learned from.
  Too much exploration makes a strong network worse: 0.035 within minutes, 0.015 within half an hour; `--pot-scale 0.5` helped (see `docs/PLAN.md`).
- `envs.py` — `MixedEnv`: tables of different sizes (2-9 players) stepped in one batch, so one
  network trains on every size. `Config.players` is an int or a list; `DEFAULT_MIX` sets the shares.
- `evaluate.py` — `versus_simple` (always-call, random, another net), `versus_bots`, `probe`, `report`.
  CLI: `python -m pokerStats.learn.evaluate --model A [--against B] --players 2 6`.
- `exploit.py` — trains a fresh network against a frozen checkpoint to measure how exploitable it is:
  `python -m pokerStats.learn.exploit --model CHECKPOINT --players 2 --minutes 30`.
- `agent.py` — `NetAgent`, a trained net as one seat at a `Game` table. The viewer seats it with
  `--agent CHECKPOINT [--agent-seats N]`; any agent with `new_hand`/`observe` is told every action.
- `highlights.py` — searches self-play for a checkpoint's most notable hands (biggest pots, bluffs
  that worked, light calls, big folds), saves them as JSON and replays them in the viewer:
  `python -m pokerStats.learn.highlights --model CHECKPOINT --players 6` (`--text` prints them,
  `--replay FILE` shows saved ones). `TableView.play_hand(deck=, button=, title=)` fixes the deal.
- `search.py` — `SearchAgent`: the network plays preflop and flop while both sides' ranges are tracked;
  streets that begin with two players are solved from the turn on (from the flop with `--leaf`). The CLI plays it against the same network without search:
  `python -m pokerStats.learn.search --model CHECKPOINT --decks 2000 [--players 6] [--first-street 3]`.
- `leaks.py` — river leak test: what a perfect opponent wins from a network's river play on the fixed spots in
  `models/river_spots.json`, with no card luck. Judge networks by this and by matches; matches alone misled us.
  `python -m pokerStats.learn.leaks --models A.pt B.pt` (add `--street turn --count 40` for the turn and river; slow).
- `skills.py` — skills exam (`make skills MODEL=...`): how often a network bluffs, traps, catches bluffs and folds on the river,
  how often balanced play does, and what the difference costs. Every new network takes it, with `leaks.py` and matches.
- `imagine.py` — thinking ahead where the solver cannot go (before the flop, three or more players): deals the others hands from how they
  played, tries every option, leans towards what earned more. `SearchAgent(worlds=128)`; cash games only, off by default. +62 ± 15 BB/100 at 6 players against its own network.
- `preflop.py` — exam for play before the flop (`make preflop MODEL=...`): real spots replayed with every option on the same cards; says what
  better choices would have earned and whether the network ever tries them. `train --options 0.005` keeps every option tried, fading out.
- `critic.py` — the judge (`train --judge`): a value for every action and seat, for less noisy lessons.
- `reading.py` — training only: the network also guesses the opponent's strength from their betting (`train --reading 0.1`).
- `train --other-cards 4 --preflop-carry 0.3` — the reward without card luck: each flop, turn and river is compared with
  others that could have come, and play before the flop is judged mostly by the value of the flop it reaches.
  `--later-carry 0.3` does the same for the flop and turn. The value estimate always learns from real results, never from the quieter reward.
- `anchor.py` — stops self-play from circling: updates are pulled towards a slow average of the network (`--anchor 0.2`),
  saved beside the run as `*_avg.pt`, which is the network to keep.
- `think.py` — learning from its own thinking: hands of self-play that get down to two players are solved from the
  flop, turn or river, and every decision of the solve becomes a lesson for 128 hands (`make lessons MODEL=...`; the flop needs
  a `--leaf` network). `train --thoughts FOLDER` copies them beside self-play and picks up new files as they arrive;
  `--reward-share` lowers the weight of chips won and lost on the streets they teach. Lesson files hold card odds and
  must be made again when the network inputs change.
- `leaf.py` — the small network that values hands at the end of the flop, learned from solved turns (`collect`, `train`).
- `tournament.py` — whole single-table tournaments between two networks. `scripts/exam_formats.py NEW OLD` compares
  two networks at every table size and format.
- `scripts/average.py` — keeps a running average of a network while it trains (`*_avg.pt`), stronger than the latest
  version when self-play circles.
- `scripts/duel.py NEW OLD` (`make duel`) — cash and prize matches at 2, 6 and 9 players. `scripts/ahead.py` — what thinking ahead (`imagine.py`) is worth on the
  same cards. `make speed` — training speed of this computer.
- `scripts/referee.py` — scores a run against a reference network while it trains, keeps the strongest version
  (`*_best.pt`) and stops the run after two clear losses in a row. Use it for every long run. The training log's
  `explained` (share of results the value estimate predicts), `change` (KL per update) and `clipped` show its health.
- `slumbot.py` — heads-up match against Slumbot's public API:
  `python -m pokerStats.learn.slumbot --model CHECKPOINT --hands 2000 [--search]`.
- `train.py` — CLI: `make train-mini`, or `python -m pokerStats.learn.train --players 2 --minutes 30`.
  `--players 2 3 4 5 6 7 8 9` (`make train-all`) trains one network for all table sizes; `--resume` continues
  a run exactly where it stopped (checkpoints hold the optimiser and schedule); `--weights-only` starts a new
  schedule from its weights. `make train-more` starts or continues the long run (`checkpoints/next.pt`).

`scripts/gpu_train.sh MINUTES [CHECKPOINT]` sets up a fresh Linux GPU machine and trains all table
sizes with a larger network. Finished networks go in `models/` (in git, under 50 MB each); work in
progress stays in `checkpoints/`, which is gitignored. Only add a network once it is finished: every version stays
in the history. `models/all_sizes_9.pt` is the reference (335.6M hands, all table sizes). `models/quiet_9.pt` is the best so far (`taught_9.pt` is the one before it);
`models/leaf.pt` values hands at the end of the flop for search.

Tests: `tests/test_learn.py`, `tests/test_search.py`. `pokerStats/rl` and `pokerStats/cfr` still use the old
`pokerStats/rl/poker_env.py`, whose betting rules are wrong; do not build new work on it.

How to resume on another computer is in `HANDOFF.md`, the plan and all measurements in `docs/PLAN.md`; keep both up to date.

### Reference folder policy
`reference/` is the target architecture — read-only source of truth. When modifying code in `pokerStats/`, use reference files for data types, interfaces, and patterns. Do not copy them directly — adapt their logic to the existing `pokerStats/` structure. Example: `"refactor pokerStats/detector.py to use the GameState interface from reference/pokerstars_detector.py"`

---

## Key data types

### `GameState` (pokerstars_detector.py)
The central data object passed between all modules.
```python
@dataclass
class GameState:
    hole_cards:        list   # ["Ah", "Ks"]
    community_cards:   list   # up to 5, in deal order [flop1, flop2, flop3, turn, river]
    pot:               float
    hero_stack:        float
    hero_bet:          float
    players:           dict   # seat_num -> PlayerState
    street:            str    # "preflop" | "flop" | "turn" | "river"
    dealer_seat:       int
    hero_position:     str    # "btn" | "co" | "hj" | "mp" | "ep" | "sb" | "bb"
    available_actions: list   # ["fold", "call", "raise"]
    call_amount:       float
    min_raise:         float
    confidence:        float  # 0–1, ratio of cards successfully detected
    timestamp:         float
```

### `Decision` (decision_engine.py)
Output of both the rule engine and RL bridge.
```python
@dataclass
class Decision:
    action:     str    # "fold" | "call" | "check" | "raise" | "allin"
    amount:     float  # absolute raise size; 0 for fold/call/check
    reasoning:  str    # human-readable explanation
    confidence: float
```

### `OpponentProfile` (hand_history_db.py)
Built from SQLite hand history, queried per hand.
```python
@dataclass
class OpponentProfile:
    name:             str
    hands_played:     int
    vpip:             float   # voluntarily put $ in pot %
    pfr:              float   # preflop raise %
    three_bet:        float
    fold_to_3bet:     float
    cbet_flop:        float
    fold_to_cbet:     float
    bluffs_seen:      int
    bluffs_caught:    int
    total_showdowns:  int
    avg_bluff_size:   float   # as fraction of pot
    avg_value_size:   float
    # Computed properties: bluff_frequency, wtsd, player_type, exploit_note()
```

### `Action` enum (poker_env.py)
Used throughout the RL environment and PPO agent.
```python
class Action(IntEnum):
    FOLD       = 0
    CHECK      = 1
    CALL       = 2
    RAISE_25   = 3   # 25% of pot
    RAISE_50   = 4   # 50% of pot
    RAISE_100  = 5   # pot-sized
    ALL_IN     = 6
```

---

## ROI coordinates (pokerstars_capture.py)

All screen regions are `(left, top, width, height)` in pixels, relative to the primary monitor, for the **default PokerStars 6-max table at 1920×1080**.

If you change resolution or table skin, update `POKERSTARS_ROIS` and `SEAT_NAME_ROIS` / `SEAT_ACTION_ROIS` / `SEAT_CARD_ROIS` in `opponent_tracker.py`.

Run `python main.py --calibrate` to get a screenshot with all ROIs drawn — use this to verify alignment before any live run.

---

## Observation vector layout (poker_env.py)

The 143-dim obs vector fed to the PPO network:

| Slice     | Content                                 |
|-----------|-----------------------------------------|
| `[0:52]`  | Hero hole cards (one-hot, 52 cards)     |
| `[52:104]`| Community cards (one-hot)               |
| `[104:110]`| Per-player stacks, normalized           |
| `[110:116]`| Per-player current bets, normalized     |
| `[116:122]`| Per-player active flags                 |
| `[122:128]`| Per-player seat positions, normalized   |
| `[128:132]`| Pot, call amount, min raise, n_active   |
| `[132:136]`| Street one-hot [pre, flop, turn, river] |
| `[136:143]`| Last 7 actions (action_id / NUM_ACTIONS)|

**This layout must stay in sync between `poker_env.py` and `rl_live_bridge.py`.**
If you change obs dimensions, update `OBS_DIM` in both files.

---

## Database schema (hand_history_db.py)

SQLite at `data/hand_history.db`. Four tables:

- `hands` — one row per hand: hole cards, final board, pot, hero P&L, position
- `actions` — one row per action: hand_id, street, actor name, action type, amount, pot before
- `opponents` — one row per player name, running stats (VPIP/PFR/bluff freq etc.)
- `showdowns` — one row per showdown: was_bluff flag, bet sizing, opponent name

All stat columns in `opponents` are raw counts, **not percentages** — they get normalized in `OpponentProfile` computed properties. When updating stats, use `db.increment_stat(name, stat)`.

---

## Training curriculum (self_play_trainer.py)

Three phases configured in the `CFG` dict at the top of the file:

| Phase | Hands   | Opponents                        | Goal                              |
|-------|---------|----------------------------------|-----------------------------------|
| 1     | 50,000  | Copies of current agent          | Learn basic strategy              |
| 2     | 200,000 | League pool (frozen checkpoints) | Robustness, prevent collapse      |
| 3     | 50,000  | Scripted archetypes (nit/fish/maniac/tag) | Generalize to real humans |

League members are added every 2,000 hands if ELO improves by ≥10 points. Pool capped at 8 members (weakest evicted). Checkpoints saved to `checkpoints/` every 5,000 hands.

---

## How to run

```bash
# Verify ROI alignment (always do this first)
python main.py --calibrate

# Generate dataset + train YOLO
python train_yolo.py --mode train
python train_yolo.py --mode validate

# Run RL training
python self_play_trainer.py
python self_play_trainer.py --render      # with ASCII visualization
python self_play_trainer.py --resume checkpoints/ckpt_hand_00050000.pt

# Live agent — rule-based engine
python autonomous_agent.py --dry-run     # no clicks, safe test
python autonomous_agent.py               # live

# Live agent — trained RL policy
python rl_live_bridge.py --model checkpoints/best.pt --dry-run
python rl_live_bridge.py --model checkpoints/best.pt

# Opponent stats dashboard
python autonomous_agent.py --stats
```

---

## Common changes

### Swap to a different screen resolution
Edit `POKERSTARS_ROIS` in `pokerstars_capture.py` and the three `SEAT_*_ROIS` dicts in `opponent_tracker.py`. Run `--calibrate` to verify.

### Change number of table seats (2-max, 9-max)
Change `num_players` in `PokerEnv(...)` in `self_play_trainer.py`. Update seat ROI maps for the new layout. The obs vector seat slots `[104:128]` support up to 6 players — extend those slices if going to 9-max and update `OBS_DIM`.

### Tune the decision engine without retraining
Edit `GTO_THRESHOLDS` and `BET_SIZES` dicts in `decision_engine.py`. These are the equity thresholds and bet sizing fractions per street and position.

### Change bet sizing granularity
Edit the `Action` enum and `RAISE_FRACS` dict in `poker_env.py`, then update `NUM_ACTIONS` (currently 7). The PPO network output layer size in `ppo_agent.py` (`PokerNet.__init__`) must match `NUM_ACTIONS`.

### Add a new opponent stat
1. Add the column to `SCHEMA` in `hand_history_db.py`
2. Add the field to `OpponentProfile`
3. Increment it in `OpponentTracker._update_live_stats()`
4. Use it in `DecisionEngine.decide()` exploit overlay

### Adjust training speed / phases
Edit the `CFG` dict at the top of `self_play_trainer.py`. Key knobs: `phase1_hands`, `phase2_hands`, `phase3_hands`, `rollout_steps`, `lr`.

### Replace PPO with a different RL algorithm
Implement a class with `.get_action(obs, legal_mask)` and `.update(buffer)` matching the interface in `ppo_agent.py:PPOAgent`. Swap it in `self_play_trainer.py:SelfPlayTrainer.__init__`.

### Use the RL agent in dry-run (no clicks)
```bash
python rl_live_bridge.py --model checkpoints/best.pt --dry-run
```

---

## Conventions

- Card strings are always `"{rank}{suit}"` lowercase suit: `"Ah"`, `"Tc"`, `"2s"`
- Ranks: `2 3 4 5 6 7 8 9 T J Q K A` — `T` for ten, never `10`
- Suits: `c d h s` (clubs, diamonds, hearts, spades)
- Money is always in float dollars; pot/stack/bet are never normalized outside the obs vector
- All DB stats are **raw counts**, normalized at read time in `OpponentProfile`
- `dry_run=True` on `ActionExecutor` prints decisions without touching the mouse
- `render_mode="ascii"` on `PokerEnv` prints the full table to stdout each step