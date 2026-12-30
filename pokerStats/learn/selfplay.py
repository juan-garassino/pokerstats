"""
Self-play PPO on the Rust engine.

Thousands of tables are stepped together. Each seat's decisions in a hand form a chain that ends
with that seat's real result for the hand, in big blinds; there is no reward shaping. A rollout
plays a fixed number of steps with new hands dealt as old ones finish, then lets the hands still
in progress play out, so every recorded decision has its true outcome.
"""

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch

from .anchor import follow, pull
from .critic import Critic, by_seat, from_actor, targets
from .actions import N_ACTIONS, legal_bands, to_engine
from .envs import MAX_PLAYERS, MixedEnv, split_tables
from .net import GLOBAL_DIM, OBS_KEYS, SEAT_DIM, VALUE_SCALE, PokerNet, pick_device, to_tensors
from .reading import Reader, strengths

INPUTS = SEAT_DIM + GLOBAL_DIM   # saved with a run: its optimiser only fits a network with the same inputs


@dataclass
class Config:
    players: object = 2          # one table size, or a list of sizes trained together in one network
    mix: object = None           # optional {size: share of tables}; default in envs.DEFAULT_MIX
    tables: int = 2048
    steps: int = 32              # steps per rollout before the remaining hands are played out
    bb: int = 100                # chips per big blind (small blind is half)
    stack_bb: tuple = (20, 200)  # stack depths are drawn log-uniformly in this range
    ante_share: float = 0.0      # share of hands with antes
    prize_share: float = 0.0     # share of hands played for prize money, as in a tournament
    style_share: float = 0.0     # share of tables where some seats are copies of the current network with a habit
    session: int = 25            # rollouts before new players sit down at a table, on average
    ev_samples: int = 32         # runouts averaged when a hand ends all-in early
    width: int = 256
    blocks: int = 2
    lr: float = 3e-4             # learning rate at the start ...
    lr_final: float = 3e-5       # ... and at the end (linear in between)
    epochs: int = 2
    minibatch: int = 8192
    clip: float = 0.2
    negative_clip: float = 3.0   # AlphaHoldem's third clip: cap on the ratio when the advantage is negative
    lam: float = 0.95
    entropy: float = 0.05        # exploration bonus at the start of training ...
    entropy_final: float = 0.01  # ... and at the end (linear in between)
    value_coef: float = 0.5
    judge: bool = False          # value every action for every seat (`critic.py`) instead of one value per spot
    judge_first: int = 60        # updates in which only a new judge learns and play stays as it is
    judge_lam: float = 0.97
    anchor: float = 0.0          # pull towards a slow average of itself, so self-play does not circle
    anchor_decay: float = 0.997  # per update; 0.997 averages about the last 330 updates
    thought_coef: float = 0.5    # weight of copying the solver, when there are solved decisions
    reward_share: float = 1.0    # weight of won and lost chips where solved hands teach: two players left, from `taught_street` on
    taught_street: int = 2
    options: float = 0.0         # before the flop, keep trying every legal option at least this often ...
    options_until: float = 0.6   # ... at first; the push fades to nothing by this share of the run
    options_push: float = 0.3
    other_cards: int = 0         # compare each flop, turn and river with this many others and take the luck out of the reward
    reading: float = 0.0         # weight of guessing the opponent's strength, to learn to read their betting (`reading.py`)
    preflop_carry: float = 1.0   # how much of what happens after the flop, beyond its value there, reaches decisions before it
    later_carry: float = 1.0     # the same for the flop (what happens from the turn on) and the turn (the river)
    pot_scale: float = 0.0       # divide each decision's advantage by pot ** this, so small pots count too
    pool_fraction: float = 0.0   # optional share of tables against a past version (0 = only its current self)
    station_fraction: float = 0.0   # optional share of tables against a player who always check/calls
    pool_size: int = 8
    snapshot_every: int = 20     # updates between snapshots added to the pool
    seed: int = 0
    device: str = "auto"


def taught(batch: dict, first_street: int) -> torch.Tensor:
    """Decisions that solved hands also teach: two players left, on `first_street` or
    later. Hands for prize money are not solved, so they do not count."""
    here = batch["seats"][:, :, 0] > 0
    left = (here & (batch["seats"][:, :, 5] == 0)).sum(dim=1)
    return (left == 2) & (batch["globals"][:, 24] == 0) & ((batch["board"] >= 0).sum(dim=1) >= first_street + 2)


def round_size(n: int, up: bool) -> int:
    """The nearest of 1, 2, 3, 4, 6, 8, 12, 16, 24 ... Apple's GPU library keeps compiled code for every batch
    size it ever sees, so batches of any size filled the memory (16 GB in two hours)."""
    sizes = [1] + [size for k in range(1, 31) for size in (2 ** k, 3 * 2 ** (k - 1))]
    return next(s for s in sizes if s >= n) if up else max(s for s in sizes if s <= n)


def untried(logp: torch.Tensor, mask: torch.Tensor, floor: float) -> torch.Tensor:
    """(n,) how far each decision's legal options are below `floor`, in log-odds, on average. Learning from play alone
    cannot bring back an option that is almost never chosen: its push shrinks with its chance. This one does not."""
    return (torch.relu(np.log(floor) - logp.clamp(min=-30)) * mask).sum(dim=1) / mask.sum(dim=1)


def board_values(net: PokerNet, obs: dict, rows: np.ndarray, before: np.ndarray, others: int, rng, device) -> np.ndarray:
    """(rows, 1 + others) value to the player to act with the board cards that just came, and with `others` that could
    have come instead. `before` is how many board cards there were."""
    spots = {key: np.repeat(obs[key][rows], others + 1, axis=0) for key in OBS_KEYS}
    m, board = len(rows), obs["board"][rows].astype(np.int64)
    order = rng.random((m, others, 53))
    old = np.where(np.arange(5)[None] < before[:, None], board, -1)
    known = np.concatenate([obs["hole"][rows], obs["opp_hole"][rows].reshape(m, -1), old], axis=1).astype(np.int64)
    known = np.where(known < 0, 52, known)          # 52 stands for "no card"
    np.put_along_axis(order, np.repeat(known[:, None], others, axis=1), 2.0, axis=2)
    order[:, :, 52] = 2.0
    drawn = np.argsort(order, axis=2)[:, :, :5]
    new = (board >= 0) & (old < 0)
    swapped = np.where(new[:, None], drawn, board[:, None])
    spots["board"].reshape(m, others + 1, 5)[:, 1:] = swapped
    flat = np.arange(m * (others + 1))
    return choose(net, spots, np.ones((len(flat), N_ACTIONS), dtype=bool), flat, device)[2].reshape(m, -1)


def card_luck(*args) -> np.ndarray:
    """What the board cards that just came are worth to the player to act, beyond the average of others that could
    have come instead (see `board_values`). The average over all cards is zero, so taking this out of the reward
    removes noise and changes nothing else."""
    value = board_values(*args)
    return value[:, 0] - value[:, 1:].mean(axis=1)


@torch.no_grad()
def choose(net: PokerNet, obs: dict, mask: np.ndarray, rows: np.ndarray, device, with_value=True, lean=None) -> tuple:
    """Sample one action per selected table. Returns (action, log-prob, value) as NumPy arrays.
    `lean` (rows, 3) is added to the log-odds of folding, calling and raising."""
    n = len(rows)
    if torch.device(device).type == "mps":
        rows = np.concatenate([rows, np.full(round_size(n, up=True) - n, rows[0])])
    logp, value = net(to_tensors(obs, device, rows), torch.from_numpy(mask[rows]).to(device), with_value)
    logp, value = logp.cpu()[:n], value.cpu()[:n] if with_value else None
    if lean is not None:
        extra = torch.from_numpy(lean).to(logp)[:, [0, 1] + [2] * (logp.shape[1] - 2)]
        logp = torch.log_softmax(logp + extra, dim=-1)
    action = torch.multinomial(logp.exp(), 1).squeeze(1)
    chosen = logp.gather(1, action.unsqueeze(1)).squeeze(1)
    return action.numpy(), chosen.numpy(), (value.numpy() if with_value else None)


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.net = PokerNet(cfg.width, cfg.blocks).to(self.device)
        self.reader = Reader(cfg.width).to(self.device) if cfg.reading else None
        learned = [*self.net.parameters(), *(self.reader.parameters() if self.reader else ())]
        self.opt = torch.optim.Adam(learned, lr=cfg.lr, eps=1e-5)
        self.table_counts = split_tables(cfg.tables, cfg.players, cfg.mix)
        self.env = MixedEnv(
            self.table_counts, seed=cfg.seed, sb=cfg.bb // 2, bb=cfg.bb,
            stack_range=(cfg.stack_bb[0] * cfg.bb, cfg.stack_bb[1] * cfg.bb), ev_samples=cfg.ev_samples,
            ante_share=cfg.ante_share, prize_share=cfg.prize_share)
        self.lean = np.zeros((cfg.tables, MAX_PLAYERS, 3), dtype=np.float32)   # each seat's habit
        self._new_players(np.ones(cfg.tables, dtype=bool))
        if cfg.judge and (cfg.pool_fraction or cfg.station_fraction):
            raise ValueError("the judge needs pure self-play")
        self.pool: list = []
        self.target = None           # a frozen network to exploit: every table is one learner seat against it
        self.entropy = cfg.entropy
        self.trying = 1.0            # how much of the push towards untried options is left
        self.thoughts = None         # solved decisions to learn from (`think.Thoughts`)
        self.judge = Critic(cfg.width, cfg.blocks).to(self.device) if cfg.judge else None
        self.judge_opt = torch.optim.Adam([p for p in self.judge.parameters() if p.requires_grad], lr=cfg.lr, eps=1e-5) if cfg.judge else None
        self.judged = 0              # updates the judge has learned from
        self.slow = self._frozen() if cfg.anchor > 0 else None   # the anchor (`anchor.py`)
        self.updates = 0
        self.hands = 0
        self.decisions = 0
        self.minutes = 0.0           # training time so far, across restarts

    def state(self) -> dict:
        """Everything besides the weights that a restart needs to carry on where it stopped."""
        return {"inputs": INPUTS, "opt": self.opt.state_dict(), "pool": [p.state_dict() for p in self.pool],
                "updates": self.updates, "hands": self.hands, "decisions": self.decisions,
                "judge": (self.judge.state_dict(), self.judge_opt.state_dict(), self.judged) if self.judge else None,
                "slow": self.slow.state_dict() if self.slow else None, "reader": self.reader.state_dict() if self.reader else None, "minutes": self.minutes, "rng": self.rng.bit_generator.state, "torch_rng": torch.get_rng_state()}

    def restore(self, state: dict):
        self.opt.load_state_dict(state["opt"])
        if self.reader:
            self.reader.load_state_dict(state["reader"])
        self.pool = []
        for weights in state["pool"]:
            self.pool.append(self._frozen())
            self.pool[-1].load_state_dict(weights)
        if self.slow:
            self.slow.load_state_dict(state.get("slow") or self.net.state_dict())
        if self.judge and state.get("judge"):
            weights, opt, self.judged = state["judge"]
            self.judge.load_state_dict(weights)
            self.judge_opt.load_state_dict(opt)
        for key in ("updates", "hands", "decisions", "minutes"):
            setattr(self, key, state[key])
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())

    def _frozen(self) -> PokerNet:
        frozen = copy.deepcopy(self.net).eval()
        for p in frozen.parameters():
            p.requires_grad_(False)
        return frozen

    def _new_players(self, tables: np.ndarray):
        """Fresh players at these tables. At a `style_share` of them, about half the seats fold, call or
        raise more (or less) than they should; the network can learn to notice and use it."""
        self.env.forget(tables)
        T, rng = self.cfg.tables, self.rng
        habit = rng.integers(3, size=(T, MAX_PLAYERS))
        size = rng.uniform(0.5, 2.5, (T, MAX_PLAYERS)) * np.where(rng.random((T, MAX_PLAYERS)) < 0.75, 1, -1)
        has = (rng.random(T) < self.cfg.style_share)[:, None] & (rng.random((T, MAX_PLAYERS)) < 0.5)
        has[np.arange(T), (rng.random(T) * self.env.players_of).astype(np.int64)] = False   # one plays normally
        lean = np.zeros_like(self.lean)
        np.put_along_axis(lean, habit[..., None], (size * has)[..., None].astype(np.float32), axis=2)
        self.lean[tables] = lean[tables]

    # ── rollout ───────────────────────────────────────────────────────────
    def rollout(self) -> dict:
        cfg, env = self.cfg, self.env
        T, n = cfg.tables, MAX_PLAYERS
        cols = np.arange(T)

        self._new_players(self.rng.random(T) < 1 / cfg.session)
        # On pool tables one random seat is the learner and the rest are a past version.
        learner_seat = np.ones((T, n), dtype=bool)
        # On station tables the other seats always check/call.
        opponent = self.pool[self.rng.integers(len(self.pool))] if self.pool else None
        if self.target is not None:
            opponent = self.target
        draw = self.rng.random(T)
        station = draw < cfg.station_fraction
        pool_tables = (draw >= cfg.station_fraction) & (draw < cfg.station_fraction + cfg.pool_fraction)
        mixed = station | pool_tables if opponent is not None else station
        if self.target is not None:
            mixed = np.ones(T, dtype=bool)
            station = np.zeros(T, dtype=bool)
        learner_seat[mixed] = False
        random_seat = (self.rng.random(T) * env.players_of).astype(np.int64)
        learner_seat[mixed, random_seat[mixed]] = True

        # Seats with a habit play the current network too, but only normal play is learned from.
        styled = (self.lean != 0).any(axis=2) & ~mixed[:, None]
        learner_seat &= ~styled

        env.reset()
        env.encode()  # clears results left over from the previous rollout
        store = {key: [] for key in OBS_KEYS}
        masks, actions, logps, values, valids, pots = [], [], [], [], [], []
        judged = {key: [] for key in ("chosen", "expected", "finished", "payoff", "active", "seat")}
        room = cfg.steps + 400   # generous bound on how long the last hands take to play out
        reward_arr = np.zeros((room, T), dtype=np.float32)
        next_arr = np.full((room, T), -1, dtype=np.int64)
        last = np.full((T, n), -1, dtype=np.int64)   # each seat's latest recorded step this hand
        hands = 0
        step = 0
        cards = np.zeros(T, dtype=np.int64)
        while True:
            obs = env.encode()
            done_tables = np.nonzero(obs["finished"])[0]
            if len(done_tables):
                hands += len(done_tables)
                for seat in range(n):
                    at = last[done_tables, seat]
                    has = at >= 0
                    reward_arr[at[has], done_tables[has]] += obs["final_payoff"][done_tables[has], seat] / VALUE_SCALE
                last[done_tables] = -1

            if self.judge:
                judged["finished"].append(obs["finished"])
                judged["payoff"].append(obs["final_payoff"] / VALUE_SCALE)
            active = obs["active"]
            before, cards = cards, (obs["board"] >= 0).sum(axis=1)
            if cfg.other_cards:
                still = (obs["seats"][:, :, 0] > 0) & (obs["seats"][:, :, 5] == 0)      # seen from the player to act
                rows = np.nonzero(active & (cards > before) & (still.sum(axis=1) == 2) & still[:, 0])[0]
                if len(rows):
                    luck = card_luck(self.net, obs, rows, before[rows], cfg.other_cards, self.rng, self.device)
                    first = obs["seat"][rows]
                    other = (first + still[rows, 1:].argmax(axis=1) + 1) % env.players_of[rows]
                    for who, gain in ((first, luck), (other, -luck)):      # two players: one's gain is the other's loss
                        at = last[rows, who]
                        reward_arr[at[at >= 0], rows[at >= 0]] -= gain[at >= 0]
            if (step >= cfg.steps and not active.any()) or step == room:
                break
            mask, lo, hi = legal_bands(obs)
            seat = obs["seat"]
            ours = active & learner_seat[cols, seat]
            theirs = active & ~ours
            action = np.ones(T, dtype=np.int64)
            logp = np.zeros(T, dtype=np.float32)
            value = np.zeros(T, dtype=np.float32)
            rows = np.nonzero(ours)[0]
            if len(rows):
                action[rows], logp[rows], value[rows] = choose(self.net, obs, mask, rows, self.device)
            leaning = theirs & styled[cols, seat]
            rows_lean = np.nonzero(leaning)[0]
            if len(rows_lean):
                action[rows_lean], _, _ = choose(self.net, obs, mask, rows_lean, self.device, with_value=False,
                                                 lean=self.lean[rows_lean, seat[rows_lean]])
            rows_opp = np.nonzero(theirs & ~station & ~leaning)[0]   # station seats keep the default: call
            if len(rows_opp):
                action[rows_opp], _, _ = choose(opponent, obs, mask, rows_opp, self.device, with_value=False)

            if self.judge:
                chosen, expected = self._judge(obs, mask, active, action, seat, styled)
                for key, value_now in (("chosen", chosen), ("expected", expected), ("active", active), ("seat", seat)):
                    judged[key].append(value_now)
            for key in OBS_KEYS:
                store[key].append(obs[key])
            masks.append(mask)
            pots.append(obs["pot"] + obs["to_call"])
            actions.append(action)
            logps.append(logp)
            values.append(value)
            valids.append(ours)
            previous = last[rows, seat[rows]]
            linked = previous >= 0
            next_arr[previous[linked], rows[linked]] = step
            last[rows, seat[rows]] = step

            kind, amount = to_engine(action, obs, lo, hi, self.rng)
            env.step(kind, amount, auto_reset=step < cfg.steps)
            step += 1

        # Advantages along each seat's chain of decisions (no discounting within a hand).
        value_arr = np.stack(values)
        # Decisions are judged with less luck (`carry`); the value estimate always learns from what really happened,
        # so that it cannot come to believe itself.
        adv, full = np.zeros_like(value_arr), np.zeros_like(value_arr)
        street = np.stack([(board >= 0).sum(axis=1) for board in store["board"]])
        for s in range(step - 1, -1, -1):
            nxt = next_arr[s]
            has = nxt >= 0
            safe = np.where(has, nxt, 0)
            next_value = np.where(has, value_arr[safe, cols], 0.0)
            step_gain = reward_arr[s] + next_value - value_arr[s]
            carry = np.where(street[safe, cols] == street[s], 1.0, np.where(street[s] == 0, cfg.preflop_carry, cfg.later_carry))
            adv[s] = step_gain + cfg.lam * carry * np.where(has, adv[safe, cols], 0.0)
            full[s] = step_gain + cfg.lam * np.where(has, full[safe, cols], 0.0)

        valid = np.stack(valids)
        extra = {}
        if self.judge:
            worth = targets(*(np.stack(judged[key]) for key in ("chosen", "expected", "finished", "payoff")), cfg.judge_lam)
            who = np.stack(judged["seat"])[..., None]
            mine = lambda values: np.take_along_axis(values, who, axis=2)[..., 0]
            expected = mine(np.stack(judged["expected"]))
            noisy, adv = adv, (mine(worth) - expected) * valid
            full = adv
            value_arr = expected
            known = np.stack(judged["active"])
            players = np.broadcast_to(env.players_of, known.shape)[known]
            extra = {"judge": {
                **{key: np.stack(store[key])[known] for key in OBS_KEYS}, "action": np.stack(actions)[known],
                "worth": from_actor(worth[known], who[..., 0][known], players).astype(np.float32),
                "live": (np.arange(n)[None] < players[:, None]) & (np.stack(store["seats"])[known][:, :, 5] == 0),
            }, "noise": (float(noisy[valid].std()), float(adv[valid].std()))}
        batch = {key: np.stack(store[key])[valid] for key in OBS_KEYS}
        scale = np.maximum(np.stack(pots)[valid] / cfg.bb, 1.0) ** cfg.pot_scale
        batch.update(
            mask=np.stack(masks)[valid], action=np.stack(actions)[valid], logp=np.stack(logps)[valid],
            adv=adv[valid] / scale.astype(np.float32), ret=(full + value_arr)[valid], adv_raw=full[valid],
        )
        batch.update(extra)
        self.hands += hands
        self.decisions += int(valid.sum())
        return batch

    @torch.no_grad()
    def _judge(self, obs, mask, active, action, seat, styled) -> tuple:
        """The judge's value of the action taken and its average over the player's mix, per seat of each table."""
        T = len(action)
        chosen, expected = np.zeros((T, MAX_PLAYERS), dtype=np.float32), np.zeros((T, MAX_PLAYERS), dtype=np.float32)
        rows = np.nonzero(active)[0]
        if not len(rows):
            return chosen, expected
        data = to_tensors(obs, self.device, rows)
        logp, _ = self.net(data, torch.from_numpy(mask[rows]).to(self.device), with_value=False)
        lean = torch.from_numpy(self.lean[rows, seat[rows]] * styled[rows, seat[rows]][:, None]).to(logp)
        mix = torch.log_softmax(logp + lean[:, [0, 1] + [2] * (logp.shape[1] - 2)], dim=-1).exp()
        q = self.judge(data)
        taken = torch.from_numpy(action[rows]).to(self.device)
        players = self.env.players_of[rows]
        average = torch.einsum("rsa,ra->rs", q, mix).cpu().numpy()
        picked = q.gather(2, taken[:, None, None].expand(-1, q.shape[1], 1)).squeeze(2).cpu().numpy()
        chosen[rows], expected[rows] = by_seat(picked, seat[rows], players), by_seat(average, seat[rows], players)
        absent = np.arange(MAX_PLAYERS)[None] >= self.env.players_of[:, None]
        chosen[absent], expected[absent] = 0.0, 0.0
        return chosen, expected

    def _teach_judge(self, lesson: dict) -> float:
        cfg, dev, total, count = self.cfg, self.device, 0.0, 0
        data = to_tensors(lesson, "cpu")
        rest = {key: torch.from_numpy(lesson[key]) for key in ("action", "worth", "live")}
        for group in self.judge_opt.param_groups:
            group["lr"] = 2 * self.opt.param_groups[0]["lr"] if self.judged >= cfg.judge_first else cfg.lr * 3
        self.judge.train()
        for _ in range(cfg.epochs):
            order = torch.randperm(len(rest["action"]))
            for start in range(0, len(order), cfg.minibatch):
                idx = order[start:start + cfg.minibatch]
                q = self.judge({k: v[idx].to(dev) for k, v in data.items()})
                taken, worth, live = (rest[key][idx].to(dev) for key in ("action", "worth", "live"))
                guess = q.gather(2, taken[:, None, None].expand(-1, q.shape[1], 1)).squeeze(2)
                error = torch.nn.functional.smooth_l1_loss(guess, worth, reduction="none")
                loss = (error * live).sum() / live.sum().clamp(min=1)
                self.judge_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.judge.parameters(), 1.0)
                self.judge_opt.step()
                total, count = total + loss.item(), count + 1
        self.judge.eval()
        self.judged += 1
        return total / max(count, 1)

    # ── update ────────────────────────────────────────────────────────────
    def update(self, batch: dict) -> dict:
        cfg, dev = self.cfg, self.device
        size = len(batch["action"])
        lesson, noise = batch.pop("judge", None), batch.pop("noise", None)
        judge_error = self._teach_judge(lesson) if lesson else 0.0
        if lesson and self.judged <= cfg.judge_first:        # play waits until the judge knows something
            self.updates += 1
            return {"policy": 0.0, "value": judge_error, "entropy": 0.0, "change": 0.0, "clipped": 0.0, "copying": 0.0,
                    "pull": 0.0, "reading": 0.0, "untried": 0.0, "explained": 0.0, "noise": noise}
        # The rollout stays in main memory; only one minibatch at a time goes to the GPU.
        data = to_tensors(batch, "cpu")
        data["mask"] = torch.from_numpy(batch["mask"])
        for key in ("action", "logp", "ret"):
            data[key] = torch.from_numpy(batch[key])
        if self.reader:
            data["strength"] = torch.from_numpy(strengths(batch))
        adv_all = torch.from_numpy(batch["adv"])
        data["adv"] = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)

        stats = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "change": 0.0, "clipped": 0.0, "copying": 0.0, "pull": 0.0, "reading": 0.0, "untried": 0.0, "n": 0}
        if self.thoughts and (self.thoughts.data is None or self.updates % 20 == 0):
            self.thoughts.refresh()          # new solved hands may have arrived
        lessons = self.thoughts is not None and self.thoughts.data is not None
        if lessons:
            from .think import distance
        # Share of the results the value estimate explained before this update.
        guess = batch["ret"] - batch["adv_raw"]
        explained = 1 - np.var(batch["adv_raw"]) / max(np.var(guess + batch["adv_raw"]), 1e-8)
        for _ in range(cfg.epochs):
            order = torch.randperm(size)
            for start in range(0, size, cfg.minibatch):
                idx = order[start:start + cfg.minibatch]
                if len(idx) < cfg.minibatch and torch.device(dev).type == "mps":
                    idx = idx[:round_size(len(idx), up=False)]
                mb = {k: v[idx].to(dev) for k, v in data.items()}
                inner = self.net.features(mb)
                logp_all, value = self.net(mb, mb["mask"], with_value=not self.judge, inner=inner)
                logp = logp_all.gather(1, mb["action"].unsqueeze(1)).squeeze(1)
                ratio = (logp - mb["logp"]).exp()
                a = mb["adv"]
                surrogate = torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a)
                surrogate = torch.where(a < 0, torch.max(surrogate, cfg.negative_clip * a), surrogate)
                if lessons and cfg.reward_share < 1:
                    surrogate = surrogate * torch.where(taught(mb, cfg.taught_street), cfg.reward_share, 1.0)
                probs = logp_all.exp()
                entropy = -(probs * logp_all.clamp(min=-30)).sum(dim=1).mean()
                value_loss = torch.nn.functional.smooth_l1_loss(value, mb["ret"]) if value is not None else torch.zeros((), device=dev)
                loss = -surrogate.mean() + cfg.value_coef * value_loss - self.entropy * entropy
                if cfg.options and self.trying > 0:
                    preflop = (mb["board"] < 0).all(dim=1).float()
                    short = (untried(logp_all, mb["mask"], cfg.options) * preflop).mean()
                    loss = loss + cfg.options_push * self.trying * short
                    stats["untried"] += short.item()
                if self.reader:
                    misread = self.reader.error(inner, mb["strength"])
                    loss = loss + cfg.reading * misread
                    stats["reading"] += misread.item()
                if self.slow:
                    with torch.no_grad():
                        slow_logp, _ = self.slow(mb, mb["mask"], with_value=False)
                    distance_to_anchor = pull(logp_all, slow_logp)
                    loss = loss + cfg.anchor * distance_to_anchor
                    stats["pull"] += distance_to_anchor.item()
                if lessons:
                    gap = distance(self.net, self.thoughts.batch(cfg.minibatch // 2, dev))
                    loss = loss + cfg.thought_coef * gap
                    stats["copying"] += gap.item()

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                stats["policy"] += -surrogate.mean().item()
                stats["value"] += value_loss.item()
                stats["entropy"] += entropy.item()
                with torch.no_grad():
                    stats["change"] += ((ratio - 1) - (logp - mb["logp"])).mean().item()   # KL from the old policy
                    stats["clipped"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
                stats["n"] += 1

        if self.slow:
            follow(self.slow, self.net, cfg.anchor_decay)
        self.updates += 1
        if self.target is None and cfg.pool_fraction > 0 and self.updates % cfg.snapshot_every == 0:
            self.pool.append(self._frozen())
            self.pool = self.pool[-cfg.pool_size:]
        n = max(stats.pop("n"), 1)
        stats["value"] += judge_error * n
        return {"explained": float(explained), "noise": noise, **{k: v / n for k, v in stats.items()}}

    def train(self, updates: int = 0, minutes: float = 0.0, log_every: int = 10, on_log=None):
        """Train for a number of updates and/or a time budget, whichever is given (both: first hit)."""
        start = time.time() - self.minutes * 60
        hands_at_log, time_at_log = self.hands, time.time()
        while True:
            progress = max(self.updates / updates if updates else 0.0,
                           (time.time() - start) / (minutes * 60) if minutes else 0.0)
            progress = min(progress, 1.0)
            self.entropy = self.cfg.entropy + (self.cfg.entropy_final - self.cfg.entropy) * progress
            self.trying = max(1 - progress / self.cfg.options_until, 0.0)
            for group in self.opt.param_groups:
                group["lr"] = self.cfg.lr + (self.cfg.lr_final - self.cfg.lr) * progress
            self.net.eval()
            batch = self.rollout()
            self.net.train()
            stats = self.update(batch)
            elapsed = time.time() - start
            self.minutes = elapsed / 60
            finished = (updates and self.updates >= updates) or (minutes and elapsed >= minutes * 60)
            if self.updates % log_every == 0 or finished:
                rate = (self.hands - hands_at_log) / max(time.time() - time_at_log, 1e-9)
                hands_at_log, time_at_log = self.hands, time.time()
                print(f"update {self.updates:5d} | {self.hands / 1e6:7.2f}M hands | {rate:7.0f} hands/s | "
                      f"entropy {stats['entropy']:.3f} | value loss {stats['value']:.4f} | "
                      f"explained {stats['explained']:.0%} | change {stats['change']:.4f} | clipped {stats['clipped']:.0%} | "
                      + (f"noise {stats['noise'][1]:.3f} (was {stats['noise'][0]:.3f}) | " if stats.get("noise") else "")
                      + (f"from anchor {stats['pull']:.4f} | " if self.slow else "")
                      + (f"from solver {stats['copying']:.3f} | " if self.thoughts else "")
                      + (f"untried {stats['untried']:.3f} | " if self.cfg.options else "")
                      + (f"misread {stats['reading']:.3f} | " if self.reader else "")
                      + f"{elapsed / 60:5.1f} min", flush=True)
                if on_log:
                    on_log(self)
            if finished:
                return
