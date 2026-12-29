"""
Match a trained heads-up network against Slumbot over its public API (https://www.slumbot.com).

    python -m pokerStats.learn.slumbot --model checkpoints/hu_night.pt --hands 2000 [--search]

Slumbot plays 50/100 blinds with 200 BB stacks that reset every hand. Each response carries the
whole action so far ("b200c/kb400..."; a bet is the total put in on that street), so every decision
replays the hand on a local engine to build the network's input. Only game actions are sent.
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pokerengine
from pokerStats.bots import CALL, FOLD, RAISE
from .actions import legal_bands, to_engine
from .agent import KINDS
from .evaluate import card, summary
from .net import load
from .leaf import load_leaf
from .search import SearchAgent
from .selfplay import choose

URL = "https://slumbot.com/slumbot/api/"
SB, BB, STACK = 50, 100, 20000


def post(endpoint: str, body: dict, retries: int = 4) -> dict:
    request = urllib.request.Request(
        URL + endpoint, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "poker-benchmark-client"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read())
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def parse(action: str) -> list:
    """'b200c/kb400' -> [(kind, amount), ...] in engine terms (0 fold, 1 check/call, 2 raise-to)."""
    out, i = [], 0
    while i < len(action):
        c = action[i]
        i += 1
        if c == "f":
            out.append((0, 0))
        elif c in "kc":
            out.append((1, 0))
        elif c == "b":
            j = i
            while i < len(action) and action[i].isdigit():
                i += 1
            out.append((2, int(action[j:i])))
    return out


def deal(hole: list, board: list) -> list:
    """Known cards first, then placeholders for the opponent's hand and the board still to come."""
    known = [card(c) for c in hole + board]
    spare = [c for c in range(52) if c not in known]
    return known[:2] + spare[:2] + known[2:] + spare[2:2 + 5 - len(board)]


def think(agent, r: dict, first_of_hand: bool) -> tuple:
    """Bring a search agent (seat 0) to the current point of the hand and ask for its action."""
    button = 0 if r["client_pos"] == 1 else 1
    agent.new_hand([STACK, STACK], deal(r["hole_cards"], r["board"]), button, SB, BB, same_hand=not first_of_hand)
    for kind, amount in parse(r["action"]):
        agent.observe([FOLD, CALL, RAISE][kind], amount)
    to_call = agent.game.to_call
    kind, amount = agent.act()
    return KINDS[kind], amount, to_call


def replay(hole: list, board: list, client_pos: int, action: str):
    """A one-table engine brought to the current point of the hand, with us in seat 0."""
    deck = deal(hole, board)
    env = pokerengine.BatchEnv(1, 2, stack=STACK, sb=SB, bb=BB)
    button = 0 if client_pos == 1 else 1      # heads-up the button posts the small blind
    env.reset(decks=np.array([deck], dtype=np.int64), buttons=np.array([button], dtype=np.int64))
    for kind, amount in parse(action):
        env.step(np.array([kind], dtype=np.int64), np.array([amount], dtype=np.int64))
    return env


def play_hand(net, token, rng, agent=None) -> tuple:
    """Returns (token, our winnings, what Slumbot wins in our seat with the same cards), in chips."""
    r = post("new_hand", {"token": token} if token else {})
    first = True
    while True:
        if "error_msg" in r:
            raise RuntimeError(r["error_msg"])
        token = r.get("token") or token
        if r.get("winnings") is not None:
            return token, r["winnings"], r.get("baseline_winnings", 0)
        if agent:
            kind, amount, to_call = think(agent, r, first)
            first = False
        else:
            obs = replay(r["hole_cards"], r["board"], r["client_pos"], r["action"]).encode()
            if not (obs["active"][0] and obs["seat"][0] == 0):
                raise RuntimeError(f"local replay disagrees about whose turn it is: {r['action']!r}")
            mask, lo, hi = legal_bands(obs)
            action = choose(net, obs, mask, np.array([0]), "cpu", with_value=False)[0]
            kind, amount = (int(x[0]) for x in to_engine(action, obs, lo, hi, rng))
            to_call = obs["to_call"][0]
        incr = "f" if kind == 0 else f"b{amount}" if kind == 2 else "c" if to_call > 0 else "k"
        r = post("act", {"token": token, "incr": incr})


def session(net, hands: int, seed: int, search=False, leaf=None, record=None) -> tuple:
    rng = np.random.default_rng(seed)
    agent = SearchAgent(net, 0, seed=seed, leaf=leaf) if search else None
    token, results, dropped = None, [], 0
    for _ in range(hands):
        try:
            token, won, same_cards = play_hand(net, token, rng, agent)
            results.append((won / BB, (won - same_cards) / BB))
            if record:
                with open(record, "a") as file:
                    file.write(f"{seed},{won},{same_cards}\n")
            if len(results) % 100 == 0:
                plain, fair = 100 * np.mean(results, axis=0)
                print(f"  session {seed}: {len(results)} hands, {fair:+.0f} BB/100 without card luck ({plain:+.0f} raw)", flush=True)
        except (RuntimeError, OSError) as error:
            dropped += 1
            token = None
            print(f"  hand dropped: {error}", flush=True)
            if dropped > 20 and dropped > len(results):
                break
    return results, dropped


def main():
    parser = argparse.ArgumentParser(description="Play a heads-up checkpoint against Slumbot.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--hands", type=int, default=1000)
    parser.add_argument("--sessions", type=int, default=2, help="parallel connections (keep this small)")
    parser.add_argument("--search", action="store_true", help="solve the turn and river")
    parser.add_argument("--leaf", default=None, help="with --search: solve the flop too, with this value network")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", default=None, help="add every result to this file: session, chips won, Slumbot's own result")
    opts = parser.parse_args()

    import torch
    torch.set_num_threads(1)
    net, _ = load(opts.model)
    net.eval()
    leaf = load_leaf(opts.leaf).engine() if opts.leaf else None
    per = max(opts.hands // opts.sessions, 1)
    results, dropped, start = [], 0, time.time()
    with ThreadPoolExecutor(opts.sessions) as pool:
        for part, lost in pool.map(lambda k: session(net, per, opts.seed + k, opts.search, leaf, opts.record), range(opts.sessions)):
            results += part
            dropped += lost
    if len(results) < 2:
        print("no hands completed")
        return
    plain, fair = np.array(results).T
    rate, error, n = summary(plain)
    better, spread, _ = summary(fair)
    print(f"vs Slumbot, compared with Slumbot's own result on the same cards: {better:+.1f} BB/100 ± {spread:.1f}")
    print(f"vs Slumbot: {rate:+.1f} BB/100 ± {error:.1f}  ({rate * 10:+.0f} mbb/hand, {n:,} hands, "
          f"{dropped} dropped, {time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
