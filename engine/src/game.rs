//! No-Limit Texas Hold'em state machine for 2 to 9 players. Chips are integers.
//!
//! Rules implemented:
//! - Antes are paid by everyone before the blinds and do not count towards the bet to match.
//! - Heads-up the button posts the small blind, acts first preflop and last postflop.
//! - A betting round ends only when every player who can act has acted and matched the bet.
//! - Minimum raise is the size of the largest bet or raise so far in the round (1 BB to open).
//! - An all-in for less than a full raise does not reopen raising for players who have
//!   already acted, unless short raises since their action add up to a full raise.
//! - A raise is not offered when no opponent has chips left beyond the current bet.
//! - Folding is not offered when checking is free.
//! - Preflop the amount to match is the full big blind even if the big blind is all-in for less.
//! - Uncalled chips are returned when a round closes; side pots are split at showdown with
//!   odd chips going one each to winners in order from the left of the button.

use crate::eval::evaluate;

pub const MAX_PLAYERS: usize = 9;
const BOARD_LEN: [usize; 4] = [0, 3, 4, 5];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Fold,
    CheckCall,
    /// Total street commitment after the bet or raise ("raise to").
    RaiseTo(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Illegal {
    HandOver,
    NothingToFold,
    RaiseNotAllowed,
    RaiseOutOfRange { min: i64, max: i64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Legal {
    pub can_fold: bool,
    /// Chips the player adds by calling (0 means check). Capped at the stack.
    pub to_call: i64,
    pub can_raise: bool,
    pub min_raise_to: i64,
    pub max_raise_to: i64,
}

#[derive(Clone, Debug)]
pub struct State {
    pub n: usize,
    pub sb: i64,
    pub bb: i64,
    pub ante: i64,
    pub button: usize,
    pub stack: [i64; MAX_PLAYERS],
    /// Chips committed on the current street.
    pub bet: [i64; MAX_PLAYERS],
    /// Chips committed in the whole hand.
    pub total: [i64; MAX_PLAYERS],
    pub folded: [bool; MAX_PLAYERS],
    acted: [bool; MAX_PLAYERS],
    /// The bet level each player last responded to.
    faced: [i64; MAX_PLAYERS],
    pub street: usize,
    pub to_act: usize,
    pub cur_bet: i64,
    pub last_raise: i64,
    pub hole: [[u8; 2]; MAX_PLAYERS],
    pub board: [u8; 5],
    pub done: bool,
    pub showdown: bool,
    /// Board cards visible when betting ended with players all-in, if that happened before the river.
    pub runout_from: Option<usize>,
    /// Net chips won or lost by each player, set when `done`.
    pub payoff: [i64; MAX_PLAYERS],
}

impl State {
    /// Start a hand. `deck` supplies hole cards for seats 0..n (two each) and then five board cards.
    pub fn new(n: usize, sb: i64, bb: i64, button: usize, stacks: &[i64], deck: &[u8]) -> Result<State, String> {
        State::with_ante(n, sb, bb, 0, button, stacks, deck)
    }

    /// `new` where every player also pays `ante`.
    pub fn with_ante(
        n: usize,
        sb: i64,
        bb: i64,
        ante: i64,
        button: usize,
        stacks: &[i64],
        deck: &[u8],
    ) -> Result<State, String> {
        if !(2..=MAX_PLAYERS).contains(&n) {
            return Err(format!("players must be 2..={MAX_PLAYERS}, got {n}"));
        }
        if sb <= 0 || bb < sb {
            return Err(format!("blinds must satisfy 0 < sb <= bb, got {sb}/{bb}"));
        }
        if ante < 0 {
            return Err(format!("the ante cannot be negative, got {ante}"));
        }
        if button >= n || stacks.len() != n {
            return Err("button or stacks do not match the player count".into());
        }
        if stacks.iter().any(|&s| s <= 0) {
            return Err("every stack must be positive".into());
        }
        if deck.len() < 2 * n + 5 {
            return Err("deck too short".into());
        }
        let mut seen = 0u64;
        for &c in &deck[..2 * n + 5] {
            if c >= 52 || seen & (1 << c) != 0 {
                return Err(format!("invalid or repeated card {c}"));
            }
            seen |= 1 << c;
        }
        Ok(State::new_unchecked(n, sb, bb, ante, button, stacks, deck))
    }

    /// `new` without input validation, for callers that deal from a shuffled deck.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn new_unchecked(n: usize, sb: i64, bb: i64, ante: i64, button: usize, stacks: &[i64], deck: &[u8]) -> State {
        let mut s = State {
            n,
            sb,
            bb,
            ante,
            button,
            stack: [0; MAX_PLAYERS],
            bet: [0; MAX_PLAYERS],
            total: [0; MAX_PLAYERS],
            folded: [false; MAX_PLAYERS],
            acted: [false; MAX_PLAYERS],
            faced: [0; MAX_PLAYERS],
            street: 0,
            to_act: 0,
            cur_bet: bb,
            last_raise: bb,
            hole: [[0; 2]; MAX_PLAYERS],
            board: [0; 5],
            done: false,
            showdown: false,
            runout_from: None,
            payoff: [0; MAX_PLAYERS],
        };
        for i in 0..n {
            s.total[i] = ante.min(stacks[i]);
            s.stack[i] = stacks[i] - s.total[i];
            s.hole[i] = [deck[2 * i], deck[2 * i + 1]];
        }
        s.board.copy_from_slice(&deck[2 * n..2 * n + 5]);

        let sb_seat = s.sb_seat();
        let bb_seat = s.bb_seat();
        s.pay(sb_seat, sb.min(s.stack[sb_seat]));
        s.pay(bb_seat, bb.min(s.stack[bb_seat]));
        s.next_or_close((bb_seat + 1) % n);
        s
    }

    #[inline]
    pub fn sb_seat(&self) -> usize {
        if self.n == 2 {
            self.button
        } else {
            (self.button + 1) % self.n
        }
    }

    #[inline]
    pub fn bb_seat(&self) -> usize {
        (self.sb_seat() + 1) % self.n
    }

    /// Number of board cards currently visible.
    #[inline]
    pub fn board_len(&self) -> usize {
        BOARD_LEN[self.street]
    }

    #[inline]
    pub fn pot(&self) -> i64 {
        self.total[..self.n].iter().sum()
    }

    #[inline]
    fn pay(&mut self, i: usize, amount: i64) {
        self.stack[i] -= amount;
        self.bet[i] += amount;
        self.total[i] += amount;
    }

    #[inline]
    fn can_act(&self, i: usize) -> bool {
        !self.folded[i] && self.stack[i] > 0
    }


    /// A raise is only offered if some opponent still has chips beyond the current bet.
    #[inline]
    fn raise_can_be_called(&self, i: usize) -> bool {
        (0..self.n).any(|j| j != i && self.can_act(j) && self.bet[j] + self.stack[j] > self.cur_bet)
    }

    #[inline]
    pub fn legal(&self) -> Legal {
        let i = self.to_act;
        let owed = (self.cur_bet - self.bet[i]).max(0);
        let max_to = self.bet[i] + self.stack[i];
        let reopened = !self.acted[i] || self.cur_bet - self.faced[i] >= self.last_raise;
        Legal {
            can_fold: !self.done && owed > 0,
            to_call: owed.min(self.stack[i]),
            can_raise: !self.done && self.stack[i] > owed && reopened && self.raise_can_be_called(i),
            min_raise_to: (self.cur_bet + self.last_raise).min(max_to),
            max_raise_to: max_to,
        }
    }

    pub fn apply(&mut self, action: Action) -> Result<(), Illegal> {
        if self.done {
            return Err(Illegal::HandOver);
        }
        let i = self.to_act;
        let legal = self.legal();
        match action {
            Action::Fold => {
                if !legal.can_fold {
                    return Err(Illegal::NothingToFold);
                }
                self.folded[i] = true;
                if (0..self.n).filter(|&j| !self.folded[j]).count() == 1 {
                    self.refund_uncalled();
                    self.settle(None);
                    return Ok(());
                }
            }
            Action::CheckCall => {
                self.pay(i, legal.to_call);
                self.acted[i] = true;
                self.faced[i] = self.cur_bet;
            }
            Action::RaiseTo(to) => {
                if !legal.can_raise {
                    return Err(Illegal::RaiseNotAllowed);
                }
                if to < legal.min_raise_to || to > legal.max_raise_to {
                    return Err(Illegal::RaiseOutOfRange {
                        min: legal.min_raise_to,
                        max: legal.max_raise_to,
                    });
                }
                let increase = to - self.cur_bet;
                if increase >= self.last_raise {
                    self.last_raise = increase;
                }
                self.pay(i, to - self.bet[i]);
                self.cur_bet = to;
                self.acted[i] = true;
                self.faced[i] = to;
            }
        }
        self.next_or_close((i + 1) % self.n);
        Ok(())
    }

    fn next_or_close(&mut self, start: usize) {
        let mut actors = 0;
        // Largest and second-largest street bets among players still in the hand.
        let (mut top, mut top_seat, mut second) = (-1, 0, -1);
        for j in 0..self.n {
            if self.folded[j] {
                continue;
            }
            actors += (self.stack[j] > 0) as usize;
            if self.bet[j] > top {
                second = top;
                top = self.bet[j];
                top_seat = j;
            } else if self.bet[j] > second {
                second = self.bet[j];
            }
        }
        let mut j = start;
        for _ in 0..self.n {
            if self.can_act(j) {
                let others = actors > 1;
                let needs = if self.bet[j] < self.cur_bet {
                    // Nothing to decide if everyone left is all-in for no more than we already put in.
                    let max_other = if j == top_seat { second } else { top };
                    others || self.bet[j] < max_other
                } else {
                    !self.acted[j] && others
                };
                if needs {
                    self.to_act = j;
                    return;
                }
            }
            j += 1;
            if j == self.n {
                j = 0;
            }
        }
        self.close_round();
    }

    fn close_round(&mut self) {
        loop {
            self.refund_uncalled();
            if self.street == 3 {
                self.showdown = true;
                let board = self.board;
                self.settle(Some(&board));
                return;
            }
            let actors = (0..self.n).filter(|&j| self.can_act(j)).count();
            if actors < 2 && self.runout_from.is_none() {
                self.runout_from = Some(self.board_len());
            }
            self.street += 1;
            self.bet = [0; MAX_PLAYERS];
            self.acted = [false; MAX_PLAYERS];
            self.faced = [0; MAX_PLAYERS];
            self.cur_bet = 0;
            self.last_raise = self.bb;
            if actors >= 2 {
                for k in 1..=self.n {
                    let j = (self.button + k) % self.n;
                    if self.can_act(j) {
                        self.to_act = j;
                        return;
                    }
                }
            }
        }
    }

    /// Return the part of the largest street bet that nobody matched.
    fn refund_uncalled(&mut self) {
        let mut top = 0;
        let mut top_seat = 0;
        let mut second = 0;
        for j in 0..self.n {
            if self.bet[j] > top {
                second = top;
                top = self.bet[j];
                top_seat = j;
            } else if self.bet[j] > second {
                second = self.bet[j];
            }
        }
        let extra = top - second;
        if extra > 0 {
            self.stack[top_seat] += extra;
            self.bet[top_seat] -= extra;
            self.total[top_seat] -= extra;
        }
    }

    /// Chips each player collects from the pots given a full board (or `None` when all but one folded).
    pub fn winnings(&self, board: Option<&[u8; 5]>) -> [i64; MAX_PLAYERS] {
        let mut won = [0i64; MAX_PLAYERS];
        let Some(board) = board else {
            let winner = (0..self.n).find(|&j| !self.folded[j]).expect("one player left");
            won[winner] = self.pot();
            return won;
        };

        let mut score = [0u32; MAX_PLAYERS];
        for j in 0..self.n {
            if !self.folded[j] {
                let h = self.hole[j];
                score[j] = evaluate(&[h[0], h[1], board[0], board[1], board[2], board[3], board[4]]);
            }
        }

        let mut levels = [0i64; MAX_PLAYERS];
        levels[..self.n].copy_from_slice(&self.total[..self.n]);
        levels[..self.n].sort_unstable();

        // Layers with the same set of eligible players form one pot.
        let mut pot = 0i64;
        let mut eligible = 0u16;
        let mut prev = 0i64;
        for &level in &levels[..self.n] {
            if level == prev {
                continue;
            }
            let mut amount = 0;
            let mut mask = 0u16;
            for j in 0..self.n {
                amount += self.total[j].min(level) - self.total[j].min(prev);
                if !self.folded[j] && self.total[j] >= level {
                    mask |= 1 << j;
                }
            }
            if mask != eligible && mask != 0 && eligible != 0 {
                self.award(pot, eligible, &score, &mut won);
                pot = 0;
            }
            if mask != 0 {
                eligible = mask;
            }
            pot += amount;
            prev = level;
        }
        self.award(pot, eligible, &score, &mut won);
        won
    }

    fn award(&self, pot: i64, eligible: u16, score: &[u32; MAX_PLAYERS], won: &mut [i64; MAX_PLAYERS]) {
        if pot == 0 {
            return;
        }
        let best = (0..self.n)
            .filter(|&j| eligible & (1 << j) != 0)
            .map(|j| score[j])
            .max()
            .expect("pot has an eligible player");
        let is_winner = |j: usize| eligible & (1 << j) != 0 && score[j] == best;
        let winners = (0..self.n).filter(|&j| is_winner(j)).count() as i64;
        let mut odd = pot % winners;
        for k in 1..=self.n {
            let j = (self.button + k) % self.n;
            if is_winner(j) {
                won[j] += pot / winners + (odd > 0) as i64;
                odd = (odd - 1).max(0);
            }
        }
    }

    fn settle(&mut self, board: Option<&[u8; 5]>) {
        let won = self.winnings(board);
        for j in 0..self.n {
            self.stack[j] += won[j];
            self.payoff[j] = won[j] - self.total[j];
        }
        self.done = true;
    }

    /// Calls `see` with the chips each player collects on `samples` random runouts of a finished
    /// hand, or once with the real result if no cards were left to come when betting ended.
    pub fn each_runout(&self, rng: &mut crate::sim::Rng, samples: usize, mut see: impl FnMut(&[i64; MAX_PLAYERS])) {
        let known = match (self.done && self.showdown, self.runout_from) {
            (true, Some(k)) if samples > 0 => k,
            (true, _) => return see(&self.winnings(Some(&self.board))),
            _ => return see(&self.winnings(None)),
        };
        let mut used = 0u64;
        for j in (0..self.n).filter(|&j| !self.folded[j]) {
            used |= 1 << self.hole[j][0] | 1 << self.hole[j][1];
        }
        for &c in &self.board[..known] {
            used |= 1 << c;
        }
        let mut live = [0u8; 52];
        let mut count = 0;
        for c in (0..52u8).filter(|&c| used & (1 << c) == 0) {
            live[count] = c;
            count += 1;
        }
        let mut board = self.board;
        for _ in 0..samples {
            for k in known..5 {
                let pick = (k - known) + rng.below((count - (k - known)) as u64) as usize;
                live.swap(k - known, pick);
                board[k] = live[k - known];
            }
            see(&self.winnings(Some(&board)));
        }
    }

    /// Like `expected_payoff`, but when more than two cards are still to come it averages
    /// `samples` random runouts instead of enumerating them all (unbiased, much cheaper).
    pub fn expected_payoff_sampled(&self, rng: &mut crate::sim::Rng, samples: usize) -> [f64; MAX_PLAYERS] {
        match (self.done && self.showdown, self.runout_from) {
            (true, Some(k)) if k < 3 && samples > 0 => {}
            _ => return self.expected_payoff(),
        }
        let mut sum = [0i64; MAX_PLAYERS];
        self.each_runout(rng, samples, |won| {
            for (s, w) in sum.iter_mut().zip(won) {
                *s += w;
            }
        });
        let mut out = [0f64; MAX_PLAYERS];
        for j in 0..self.n {
            out[j] = sum[j] as f64 / samples as f64 - self.total[j] as f64;
        }
        out
    }

    /// Payoffs averaged over every possible runout from the moment betting ended all-in.
    /// Equals `payoff` when no cards were left to come. Folded hands stay in the unknown deck.
    pub fn expected_payoff(&self) -> [f64; MAX_PLAYERS] {
        let mut out = [0f64; MAX_PLAYERS];
        let known = match (self.done && self.showdown, self.runout_from) {
            (true, Some(k)) if k < 5 => k,
            _ => {
                for j in 0..self.n {
                    out[j] = self.payoff[j] as f64;
                }
                return out;
            }
        };
        let mut used = 0u64;
        for j in 0..self.n {
            if !self.folded[j] {
                used |= 1 << self.hole[j][0] | 1 << self.hole[j][1];
            }
        }
        for &c in &self.board[..known] {
            used |= 1 << c;
        }
        let live: Vec<u8> = (0..52u8).filter(|&c| used & (1 << c) == 0).collect();

        let mut board = self.board;
        let mut sum = [0i64; MAX_PLAYERS];
        let mut count = 0u64;
        let need = 5 - known;
        let mut idx = [0usize; 5];
        for (k, slot) in idx.iter_mut().enumerate().take(need) {
            *slot = k;
        }
        loop {
            for k in 0..need {
                board[known + k] = live[idx[k]];
            }
            let won = self.winnings(Some(&board));
            for j in 0..self.n {
                sum[j] += won[j];
            }
            count += 1;
            // Next combination of `need` cards from `live`.
            let mut k = need;
            while k > 0 && idx[k - 1] == live.len() - need + (k - 1) {
                k -= 1;
            }
            if k == 0 {
                break;
            }
            idx[k - 1] += 1;
            for m in k..need {
                idx[m] = idx[m - 1] + 1;
            }
        }
        for j in 0..self.n {
            out[j] = sum[j] as f64 / count as f64 - self.total[j] as f64;
        }
        out
    }
}
