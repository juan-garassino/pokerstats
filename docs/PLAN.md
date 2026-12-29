# Where we are (28 December 2026)

**Step 1 (search, heads-up) is in progress.** Steps 2 to 5 have not started.

- Done: river and turn solver, range tracking, search agent, Slumbot with search.
- River search against the same network without it: **+15.3 ± 4.1 BB/100** over 40,000 hands.
- Turn solve: about 1.7 s at 80 rounds on 8 quiet cores, 0.6% of the pot left to gain.
- Tried and dropped: visiting only some river cards each round. It was no more accurate for the same time.
- Turn and river search against no search: +22.0 ± 7.7 BB/100 over 12,000 hands (5.4 s per solve on a crowded machine, slowest 38 s).
- Slumbot with turn and river search: +13.3 ± 26.2 BB/100 over 3,999 hands. Without search it was −40.3 ± 23.6 and −31.8 ± 26.8 over 4,500 hands each. Better, but too few hands to prove it.
- Next: build flop search, update `REPORT.md` and `README.md`, then stop and review before step 2.

## Picking it up on another computer

1. Clone the repo and check out `turn-search` (or `main` once it is merged).
2. Copy the `checkpoints/` folder over by hand. Networks are not in git; `all_sizes_9.pt` is the one in use.
3. Install Rust and uv, then run `make engine` and `uv run pytest tests/test_engine.py tests/test_learn.py tests/test_search.py`.
4. To repeat the unfinished matches:
   - `uv run python -m pokerStats.learn.search --model checkpoints/all_sizes_9.pt --decks 6000 --workers 6 --seed 5`
   - `uv run python -m pokerStats.learn.slumbot --model checkpoints/all_sizes_9.pt --hands 4000 --search`

---

## A poker player at Alpha level: it thinks, and learns from its own thinking

### What changes from the last version
- **No replaying the past.** No re-scoring old versions and no training against them. It plays its current self.
- **Search moves from last to first.** Today the agent acts on instinct: one pass of the network, no thinking. The programs that beat professionals search during the hand.
- [Pluribus](https://ai.meta.com/blog/pluribus-first-ai-to-beat-pros-in-6-player-poker/) beat professionals at 6 players with self-play plus search. Its base strategy took 8 days on a 64-core server, under $150.
- [ReBeL](https://ar5iv.labs.arxiv.org/html/2007.13544) is the closest to AlphaZero: search inside self-play. It was superhuman heads-up, but used up to 90 eight-GPU machines and its poker code was not released.
- **My choice:** Pluribus-style search with our one network as the instinct, then ReBeL's idea of learning from the search, at a size we can afford.

### Step 1: teach it to think (heads-up, on this Mac)
- Build the search in Rust. At each decision it works out which hands each side can hold, plays the rest of the hand against itself many times, and picks a balanced mix of actions.
- Start with the river, then the turn, then the flop. Before the flop it keeps using the network.
- Check the solver on small river spots where the exact answer can be computed.
- Target: under 5 seconds per decision.
- **Pass:** the agent with search clearly beats the same agent without it, over enough hands to rule out luck, and does better against Slumbot than the last −32.

### Step 2: learn from its own thinking (the Alpha loop)
- It plays itself with search on. The network learns to copy what the search chose and to predict the results the search found.
- A better network makes the next search better, and the loop repeats. Every opponent is its current self.
- Fix the trainer too: more exploration, and checkpoints that lose nothing on a restart.
- **Pass:** after each round, the network alone and the network with search both improve against Slumbot and in tests that look for leaks.
- **Main risk:** self-play can go in circles. If it does, I build the base strategy with Pluribus's regret method, which is also pure self-play.

### Step 3: tables of 3 to 9 players
- Same network and same search. Opponents in the search can switch between four styles (normal, or leaning to fold, call or raise), as in Pluribus.
- Pluribus proved this at 6 players. For 7 to 9 I know of no such proof, so those sizes are an experiment.

### Step 4: the long run on a rented machine
- Only after steps 1 and 2 pass. I measure the speed first, then bring you the machine, days and price, and ask.

### Step 5: the exam (tests only, never training)
- **Heads-up:** beat Slumbot over 25,000 hands (about ±11 BB/100). ReBeL beat it by 4.5 BB/100, so a win that small needs more hands to prove.
- **6 players:** search against no search, and the leak tests at every size.
- **Humans:** you play it in the terminal. "Human level" is only claimed after enough hands against strong players; Pluribus used 10,000 with luck reduction.
- We may not reach Pluribus or ReBeL level on our budget. Steps 1 and 2 show how close we can get before you spend anything.

### Where I stop for you
- After step 1, after step 2, and before any spending. Hourly readings during long runs.
- Every piece ships with a small CPU test. Existing checkpoints are kept. Real poker sites stay out of scope.

### Docs to update
- `CLAUDE.md`: the search, the new training loop, checkpoint contents.
- `REPORT.md`: final 335M results, corrected exploiter scores, search results.
- `README.md`, `Makefile`: commands to play against it and to train with search.
