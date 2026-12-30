# Alpha poker player: status and next steps (30 December 2026)

To continue on another computer, start with `HANDOFF.md`: it has the short version of everything here.

## The night of 29 to 30 December: what holds the network back
Everything here is about the leak tests (share of the pot a perfect opponent wins; lower is better).
- **The main run got worse after 22:41.** River leak 17.3% then, 21.4% at 00:14 (+4.1 ± 0.6); turn leak 36.2%, then 43.7% (+7.5 ± 1.5). Its version of 22:41 (`main_avg_best.pt`) was kept and the run stopped at 183 minutes.
- **The reward is mostly luck.** The same spot replayed 256 times for every action: the decision explains 2.3% of the variation in the result on the river, 0.8% on the turn and 0.02% on the flop.
- **Card odds as inputs** (`engine/src/odds.rs`): hands beaten now, chance to end up best, the hand's name, outs. They help the training-only value estimate (river results explained on unseen hands: 37% to 48-50%) but barely help copying the solver (0.658 against 0.662).
- **Lessons were too few and too thin.** Making them is now about 12 times faster on the river and keeps every decision of a solve. Taught the test's own river spots (a diagnosis, not a score): 16 hands per decision still leaks 13.8%, 128 hands 6.5-6.7%, 128 hands plus answers to actions that should never come (`SLIP`) 5.3%.
- On spots never studied, 25 minutes of self-play with the new lessons: 17.3% to 15.3% (-2.0 ± 0.7), matches level with the start. Counting the reward for 10% where lessons teach made no difference to the leak.
- Did not help: swapping suits, a bigger network (it memorised more), weight decay, adding what each action gives up to the loss, and copying the solver without self-play around it.
- **Slumbot with flop search** (network from before the lessons): +7.6 ± 20.6 BB/100 compared with Slumbot's own result on the same cards, +5.6 ± 26.6 raw, 4,000 hands. A draw.
- **The long run (03:18 to 08:42) kept improving instead of circling.** Its last average is `models/taught_9.pt`, 55.4M hands, trained from the
  network of 22:41 with solved flops, turns and rivers made all night by its newest version. Against that network: river leak
  17.3% to 10.5% (-6.9 ± 0.8, 200 spots), turn leak 35.5% to 23.3% (-12.2 ± 2.8, 47 spots).
- **Exam against `all_sizes_9.pt`:** ahead in all 20 matches. Cash, BB/100: 2 players +14.8 ± 3.6, 3 +7.8 ± 3.1, 4 +5.8 ± 3.0, 5 +14.1 ± 2.7,
  6 +9.1 ± 2.6, 7 +7.3 ± 2.3, 8 +3.1 ± 2.2, 9 +3.6 ± 2.2 (8 and 9 players are not certain yet). Prize money +14.5 ± 1.7 / +6.5 ± 1.0 / +6.1 ± 0.8 at
  2 / 6 / 9 players; whole tournaments +1.9% ± 1.5 at 6 players, +5.2% ± 1.2 at 9.
- **Remembering how opponents play is worth** +16 ± 8 (raise too much), +12 ± 5 (fold too much) with 2 players, +10 ± 5 (raise too much) with 6.
  The habit test used to let the opponent remember as well, which hid this; earlier habit numbers are not comparable.
- **Apple GPUs keep compiled code for every batch size**, which filled 16 GB in two hours; batches now come in few sizes.
- **The second run went flat** (same recipe from `taught_9.pt`, 100 minutes): +3.1 ± 2.3 / +3.9 ± 1.6 / +0.8 ± 1.3 BB/100 against its start at 2 / 6 / 9 players.
- **Where the money is:** pots with three or more players after the flop are 1% of its play. Before the flop is 40% (6 players) to 55%
  (9 players) of decisions times pot, and only the reward teaches there. So before the flop comes before three-player solving.
- **The reward without card luck** (`--other-cards`, `--preflop-carry`): noise of decisions before the flop 0.235 to 0.102 in real training batches,
  worth about five times more hands. Taking out card luck shifts no average; valuing at the flop is off by about 0.25 BB per starting hand.
- **Reading the opponent:** exact tracking explains 17.7% of the opponent's strength, the network's inner state about 10%. `--reading` trains this; not yet tried in a long run.
- **The biggest hole found so far: options that died out before the flop** (`preflop.py`). Replaying `taught_9`'s own spots with every option,
  better choices would have earned it 201 ± 16 BB/100 at 6 players, nearly all by re-raising a re-raise, which it does 0.4% of the time and which works because
  its opponents (itself) never learned to defend. Played to the end without any value estimate the gain is still there: +4.5 ± 0.6 BB per such spot.
  `all_sizes_9`, trained with more exploration, does not have it. An entropy bonus cannot revive such options (its push shrinks with their chance), so
  `--options` pushes every option back above a floor and fades out.
- **Checks on the quieter reward:** the value estimate explains real results as well as before (15.1% against 15.2% before the flop). The training log's
  "explained" is higher only because its targets hold less luck. Flop and turn decisions valued at the next street need 7.1x and 3.7x fewer hands.
- **Did not help:** a learned guess of the opponent's strength stops at 10.5% whatever the number of hands (exact tracking 18.4%); blocking cards explain
  only 1-4% of which hands to bluff with; the solver's answers are stable (94-99%). Telling the network both sides' ranges brings it 17% closer to balanced play
  on new rivers, but needs exact tracking during training (about half the speed): a job for the new computer.
- **Skills exam** (`skills.py`, 60 rivers; network / balanced play, cost in % of the pot): `taught_9` bluffs weak hands 35 / 29 (2.8), bets very strong hands
  77 / 80 (1.9), catches bluffs 43 / 42 (1.5), folds weak hands to a bet 79 / 86 (1.2), raises very strong hands 92 / 99 (2.3). `all_sizes_9` paid 6.6, 1.0, 3.0, 6.5 and 5.8.
  Choosing *which* weak hands to bluff with: 0.52 (0.16 before; 1 is balanced play). This is the biggest gap left on the river.
- **River bluffs** in self-play are close to balanced at every size (16-29% of bets, textbook 18-40%); the old best was erratic (13-51%).
  It folds to river bets more than the simple textbook share, but the skills exam shows it catches bluffs about as often as balanced play.
- **The quieter reward won.** `third.pt` against `second.pt`: same start, same 100 minutes, only the reward changed. Gain over that start (`taught_9`): +8.3 ± 2.3 / +4.2 ± 1.6 /
  +2.8 ± 1.3 BB/100 in cash at 2 / 6 / 9 players and +2.7 ± 1.1 / +1.9 ± 0.7 for prize money at 2 / 6; the second run gained +3.1, +3.9, +0.8, +1.3 and +0.3.
- Re-raising after the flop is close to balanced on the river (very strong hands 90%, balanced 100%, cost 3.3% of the pot; `all_sizes_9` 61%, 23%).
- Bet sizes: lessons offer few (raises of 0.75 pot, all-in from the third raise on), yet the network answers sizes it was never taught almost as well
  (distance to balanced fold/call/raise 0.186 against 0.174). `think --free-sizes SHARE` draws other sizes for each solve; off, because it would gain little now.
- Preflop exam, 6 players, averaged networks: `taught_9` 202 ± 15, third run 51 ± 13, fourth run after 50 minutes 36 ± 12 (nothing measurable left in untried options). Compare averaged
  networks only: the raw network of the fourth run gives 128, because it is being pushed to explore.
- **`models/quiet_9.pt` is the third run after 100 minutes, the best network.** Exam against `all_sizes_9.pt`: cash +13.1 ± 3.6, +8.5 ± 3.2, +8.7 ± 3.1, +8.6 ± 2.8, +9.8 ± 2.6, +4.9 ± 2.4, +4.3 ± 2.2,
  +3.3 ± 2.3 at 2 to 9 players; 5-20 BB stacks +10.8 ± 0.8 / +1.6 ± 0.5 / +1.0 ± 0.5 and 200-300 BB +20.6 ± 5.4 / +8.6 ± 3.6 / +9.4 ± 3.3 at 2 / 6 / 9; prize money +13.1 ± 1.8 / +5.8 ± 1.0 / +6.2 ± 0.9 at 2 / 6 / 9;
  whole tournaments +3.2% ± 1.5 at 6 players and +7.8% ± 1.2 at 9. Preflop exam: 18 ± 2 / 51 ± 13 / 25 ± 19 BB/100 left behind at 2 / 6 / 9 players.
  Remembering opponents adds +6.5 ± 5.3 (fold too much), +47.7 ± 6.3 (call too much), +14.3 ± 8.1 (raise too much) with 2 players.
- River leak on 200 spots: `taught_9` 10.5%, `quiet_9` 10.2% (-0.3 ± 0.2), fourth run 9.1% (-1.4 ± 0.3). Turn leak on 48 spots: not measured yet (`taught_9`: 23.3%).
- **The fourth run** (12:18 to 13:25, from `quiet_9`: `--later-carry 0.3`, `--options 0.005`, entropy 0.01 to 0.005) was stopped at 65 of 320 minutes to change computers, before the push had faded.
  Its average lost every match against `quiet_9`: cash -2.9 ± 2.3 / -4.1 ± 1.7 / -7.1 ± 1.4, prize money -0.8 ± 1.2 / -2.6 ± 0.7 / -2.5 ± 0.6 at 2 / 6 / 9 players. It was not kept in `models/`.
- **Slumbot with flop search** (`taught_9`): +16.5 ± 29.6 BB/100 less card luck, -28.9 ± 28.9 raw, 3,827 hands. A draw.
- Thinking ahead before the flop and with 3+ players (`imagine.py`): built and tested, 0.5 s per decision. Against its own network at 6 players it is worth **+62 ± 15 BB/100**
  over 6,349 hands. Not yet tested against a different network, where the gain may be smaller, because here it knows exactly how the others answer.

## Where we are
- Search on the turn and river works: +22.0 ± 7.7 BB/100 against the same network without it.
- Against Slumbot with search: +13.3 ± 26.2 over 3,999 hands. Promising, not proven.
- A cash-only run with more exploration (`checkpoints/self1.pt`, 27M hands) was behind the old network after 3 hours: -23 BB/100 heads-up, -21 at 6 players. It was stopped to train every format instead.
- That first all-formats run was stopped after 46 minutes: too much exploration made it worse. Four short trials (1.3M hands each, from `all_sizes_9.pt`) showed it. Scores against `all_sizes_9.pt` in BB/100, for cash heads-up / cash 6 players / prize money 6 players:
  - exploration 0.035: -11.0 ± 3.0 / -7.8 ± 2.2 / -8.7 ± 0.9
  - exploration 0.005: +8.5 ± 2.6 / +3.5 ± 1.8 / +1.0 ± 0.8
  - exploration 0.005, advantages divided by the root of the pot: +8.6 ± 2.5 / +3.5 ± 1.9 / +2.2 ± 0.7
  - **exploration 0.015, same division: +10.3 ± 2.5 / +3.2 ± 1.8 / +3.6 ± 0.7** (chosen)
- The first long run with those settings (`checkpoints/healthy.pt`) was stopped after 31 minutes: the network's play kept getting more random (entropy 0.32 to 0.64) and its lead over `all_sizes_9.pt` fell to +1.0 ± 1.1 on average, then +2.8 ± 1.1 at the last save. A 6-minute trial was too short to show this.
- The second long run (`checkpoints/steady.pt`, exploration 0.004, 16:53 to about 19:30) went in circles: it kept beating its own recent versions while its lead over `all_sizes_9.pt` fell from +7.8 to about +4.
- The fix, our own code (`pokerStats/learn/anchor.py`): every update is pulled towards a slow average of the network itself, and updates are smaller (`--anchor 0.2 --clip 0.05 --lr 1e-4`). In rock, paper, scissors plain self-play circles and the anchored version settles (`tests/test_anchor.py`). The idea is known from regularised Nash dynamics (arXiv 2206.15378) and magnetic mirror descent (arXiv 2206.05825).
- Next if needed: a value estimate per action (arXiv 2605.19235 found that the usual estimate adds noise when play is mixed; that network beat Slumbot without search after 63 hours on four RTX 5090 cards).
- The anchored run (`checkpoints/anchored.pt`, 19:27 to 21:37) stopped the circling: its lead over `all_sizes_9.pt` stayed between +6.6 and +10.0 (last +9.9 ± 1.0), and it was +1.6 ± 0.9 ahead of its own start. Steady, but climbing slowly, and its river leak did not shrink (37%).
- **Second solved-hands trial, passed:** 300 updates with the anchor and about 31,000 solved decisions, against the same training without them: river leak 24.0% instead of 37.0% (-13.0 ± 1.7), matches level (-2.5 ± 2.3 heads-up, +0.3 ± 1.5 at 6 players, +0.9 ± 0.7 for prizes), and it copies the solver nearly as well on new spots (0.68) as on ones it trained on (0.62).
- **River leak test** (`pokerStats/learn/leaks.py`, 200 fixed spots in `models/river_spots.json`): the share of the pot a perfect opponent wins from a network's river play, without card luck. Difference from `all_sizes_9.pt` (39.6%):
  - exploration 0.035: +22.3 ± 4.3; 0.005: +1.0 ± 1.5; 0.015 with pot division: +6.5 ± 1.6
  - `steady_best` -3.2 ± 2.0; the end of that run +6.9 ± 2.9; average of three versions (`anchored_start`) -2.6 ± 1.8
  - **taught with solved hands: -16.0 ± 1.7** (23.6% of the pot)
- **Learning from solved hands** (`pokerStats/learn/think.py`): the first trial used about 9,000 solved decisions (an earlier version of this file said 14,000). It lost matches against the same training without them (-18.7 ± 2.6 BB/100 heads-up, -15.0 ± 2.0 at 6 players), yet it is by far the hardest to beat on the river. Matches between our own networks misled us here. The test uses the solver's own bet sizes, which favours it somewhat.
- **The judge** (`pokerStats/learn/critic.py`, `--judge`): a value for every action and seat. It failed its first real trial: after 190 updates lessons were as noisy as before (0.395 against 0.388) and training ran at about half speed. Most of the noise in hold'em seems to be the cards, not the choices. Off by default; worth another look on a faster computer with a bigger judge.
- **Turn leak test** (`leaks --street turn`, 40 spots, turn and river play together): without solved hands 67.9% of the pot, `all_sizes_9.pt` 66.7%, the main run after 20 minutes 48.3% (-19.6 ± 3.9). The turn is now the largest known weakness, so from 23:00 on 60% of the hands are solved from the turn (before: 15%).
- Built and tested: antes (60,000 hands identical to PokerKit), prize money, memory of players, tournaments, flop search, and search at any table size once two players are left.
- Search at 6 players, river only, once two are left: +10.1 ± 4.2 BB/100 against no search over 24,000 hands.
- Flop search against turn and river search: +23.7 ± 9.1 BB/100 over 10,000 hands, about 7 s per decision.
- Turn and river search at 6 players, once two are left: +13.1 ± 4.7 BB/100 against no search over 18,000 hands.
- The long run's lead over `all_sizes_9.pt` levelled off, then slid (+7.8, +6.5, +5.6, +3.9). The average of three of its versions scored about +8, so `scripts/average.py` now keeps a running average (`checkpoints/steady_avg.pt`).

## Next steps
In order, with the reasons, in `HANDOFF.md`: finish a run with the options push (hole before the flop under 20 BB/100), the turn leak, prove thinking ahead before the flop and with
three or more players and then learn from it, ranges as inputs, a bigger network, 25,000 hands against Slumbot, strong human players.

Also open: faster search, 5 seconds on average and never above 15 (flop search takes about 7, at worst 53; the turn at 6 players 13, at worst 84). Rent a machine only after asking,
with the price.

## Docs to update
- With each step: `HANDOFF.md`, `docs/PLAN.md`, `CLAUDE.md`, `REPORT.md`, and `README.md` and `Makefile` when commands change.

## Results so far
- River search against the same network without it: **+15.3 ± 4.1 BB/100** over 40,000 hands.
- Turn solve: about 1.7 s at 80 rounds on 8 quiet cores, 0.6% of the pot left to gain.
- Tried and dropped: visiting only some river cards each round. It was no more accurate for the same time.
- Turn and river search against no search: +22.0 ± 7.7 BB/100 over 12,000 hands (5.4 s per solve on a crowded machine, slowest 38 s).
- Slumbot with turn and river search: +13.3 ± 26.2 BB/100 over 3,999 hands. Without search it was −40.3 ± 23.6 and −31.8 ± 26.8 over 4,500 hands each. Better, but too few hands to prove it.

## Background
- [Pluribus](https://ai.meta.com/blog/pluribus-first-ai-to-beat-pros-in-6-player-poker/) beat professionals at 6 players with self-play plus search. Its base strategy took 8 days on a 64-core server, under $150.
- [ReBeL](https://ar5iv.labs.arxiv.org/html/2007.13544) put search inside self-play and was superhuman heads-up (4.5 BB/100 against Slumbot), on up to 90 eight-GPU machines.
- We use Pluribus-style search with one network as the instinct, then ReBeL's idea of learning from the search, at a size we can afford. We may not reach their level on our budget.
