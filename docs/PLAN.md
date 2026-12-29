# Alpha poker player: status and next steps (29 December 2026)

## Where we are
- Search on the turn and river works: +22.0 ± 7.7 BB/100 against the same network without it.
- Against Slumbot with search: +13.3 ± 26.2 over 3,999 hands. Promising, not proven.
- A cash-only run with more exploration (`checkpoints/self1.pt`, 27M hands) was behind the old network after 3 hours: -23 BB/100 heads-up, -21 at 6 players. It was stopped to train every format instead.
- Running since 15:09 on 29 December, 10 hours: one network for everything (`checkpoints/all_formats.pt`), started from `self1.pt`: 2 to 9 players, antes, 5 to 300 big blinds, prize money, and opponents with habits.
- Built and tested: antes (60,000 hands identical to PokerKit), prize money, memory of players, tournaments, flop search, and search at any table size once two players are left.
- Search at 6 players, river only, once two are left: +10.1 ± 4.2 BB/100 against no search over 24,000 hands.
- Being measured: flop search against turn and river search; turn and river search at 6 players.

## 1. Read the new run
- Continue it after a stop: `make train-more RUN=checkpoints/all_formats.pt`. Progress: `checkpoints/all_formats.log`.
- Compare old and new in every format: `python scripts/exam_formats.py checkpoints/all_formats.pt models/all_sizes_9.pt`.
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
