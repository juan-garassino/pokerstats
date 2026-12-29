# Alpha poker player: status and next steps (29 December 2026)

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
- Running now, 6 hours from 21:37: `checkpoints/main.pt` from that network, anchor plus solved hands (`--thoughts checkpoints/lessons`), while new hands are solved with its newest version every hour. Scores and river leak: `main_referee.log`. The network to keep: `main_avg.pt`.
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
- Being measured: 4,000 hands against Slumbot with flop search (`checkpoints/slumbot_flop.log`).
- The long run's lead over `all_sizes_9.pt` levelled off, then slid (+7.8, +6.5, +5.6, +3.9). The average of three of its versions scored about +8, so `scripts/average.py` now keeps a running average (`checkpoints/steady_avg.pt`).

## 1. Read the new run
- Continue it after a stop: `make train-more RUN=checkpoints/main.pt`. Progress: `checkpoints/main.log`.
- Compare old and new in every format: `python scripts/exam_formats.py checkpoints/main_avg.pt models/all_sizes_9.pt`.
- **Pass:** it clearly beats the old network and is harder to exploit. If not, keep the old one and change the exploration, not the hours.

## 2. Finish search, heads-up
- Add the flop, using the network's value estimates instead of playing every turn and river out.
- Keep each decision under 5 seconds. Turn solves averaged 5.4 s with two matches running at once.
- **Pass:** beats turn and river search alone. Then stop and review with you.

## 3. Learn from its own thinking
- Self-play with search on; the network copies what the search chose, and the loop repeats.
- **Pass:** each round improves the network alone and with search. If it goes in circles, switch to Pluribus's regret method.

## 4. Remove the limits
All built except search with three or more players still in. Only Texas Hold'em: other games are out of scope. What is left is training and passing the tests.
- **Even strength at every size:** test 2 to 9 players separately, find the weakest sizes and give them more tables. **Pass:** at every size it beats the old network, and a network trained only to exploit it wins less than before.
- **Antes and stack depth:** antes in the engine (checked against PokerKit), and stacks from 5 to 300 big blinds. **Pass:** beats a network that never saw antes or those depths, in those games.
- **Tournaments:** rising blinds, unequal stacks, and prize money instead of chips as the goal. **Pass:** wins more prize money than the cash-game network in simulated tournaments.
- **Remembering opponents:** a summary of how each player has played so far at this table, given to the network. It still learns only from copies of itself, some made looser, tighter or more aggressive. **Pass:** wins more from players with leaks than without memory, and loses nothing against strong ones.
- **Thinking ahead with 3 to 9 players:** the same search, with opponents that can switch style, as in Pluribus. Start with hands that are down to two players after the flop, where today's solver nearly fits. **Pass:** beats the same network without search at 3, 6 and 9 players. 7 to 9 is an experiment.

## 5. Long run on a rented machine
- Only after 2 and 3 pass. I bring the machine, days and price, and ask first.

## 6. The exam (tests only, never training)
- Slumbot over 25,000 hands, leak tests at every size, then you play it in the terminal.

## Moving to the new computer
- Clone the repo, run `make engine`, then `uv run pytest tests/test_engine.py tests/test_learn.py tests/test_search.py`.
- Finished networks are in `models/`. `make train-more` starts from `models/all_sizes_9.pt`; add `START=none` to start from zero. To continue the run of 29 December instead, put `self1.pt` in `checkpoints/` first.
- Rust and uv must be installed first.

## Docs to update
- With each step: `docs/PLAN.md`, `CLAUDE.md`, `REPORT.md`, and `README.md` and `Makefile` when commands change.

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
