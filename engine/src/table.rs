//! What carries over from hand to hand at one table: prize money and what each player has shown.

use crate::game::{State, MAX_PLAYERS};
use crate::sim::Rng;

/// Share of the prize pool each player can expect from the chips they hold (the independent chip
/// model: the chance of finishing first is the share of chips, and so on down the places).
/// `payouts` lists the prizes from first place down. Players without chips take the lowest places,
/// the one who started the hand with more chips finishing higher; equal starters split.
pub fn prize_share(stacks: &[i64], started: &[i64], payouts: &[f64; MAX_PLAYERS]) -> [f64; MAX_PLAYERS] {
    let n = stacks.len();
    let mut out = [0f64; MAX_PLAYERS];
    let mut alive = [0usize; MAX_PLAYERS];
    let mut left = 0;
    for (j, &s) in stacks.iter().enumerate() {
        if s > 0 {
            alive[left] = j;
            left += 1;
        }
    }
    for j in (0..n).filter(|&j| stacks[j] <= 0) {
        let out_too = |k: &usize| stacks[*k] <= 0;
        let above = (0..n).filter(out_too).filter(|&k| started[k] > started[j]).count();
        let tied = (0..n).filter(out_too).filter(|&k| started[k] == started[j]).count();
        out[j] = payouts[left + above..left + above + tied].iter().sum::<f64>() / tied as f64;
    }
    let paid = payouts.iter().rposition(|&p| p > 0.0).map_or(0, |k| k + 1);
    let mut chance = [0f64; 1 << MAX_PLAYERS];
    chance[0] = 1.0;
    let total: i64 = stacks.iter().filter(|&&s| s > 0).sum();
    for taken in 0..(1usize << left) {
        let place = taken.count_ones() as usize;
        let p = chance[taken];
        if p == 0.0 || place >= paid || place >= left {
            continue;
        }
        let gone: i64 = (0..left).filter(|k| taken >> k & 1 == 1).map(|k| stacks[alive[k]]).sum();
        let rest = (total - gone) as f64;
        for k in (0..left).filter(|k| taken >> k & 1 == 0) {
            let next = p * stacks[alive[k]] as f64 / rest;
            out[alive[k]] += next * payouts[place];
            chance[taken | 1 << k] += next;
        }
    }
    out
}

/// Prizes from first place down that add up to one, with nothing for last place: whatever last
/// place gets, everybody gets, so it cannot change a decision.
pub fn random_payouts(rng: &mut Rng, n: usize) -> [f64; MAX_PLAYERS] {
    let paid = 1 + rng.below(n as u64 - 1) as usize;
    let mut out = [0f64; MAX_PLAYERS];
    if rng.below(5) == 0 {
        out[..paid].fill(1.0); // a satellite: equal prizes
    } else {
        for p in out[..paid].iter_mut() {
            *p = -(((rng.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64).ln();
        }
        out[..paid].sort_by(|a, b| b.total_cmp(a));
    }
    let sum: f64 = out.iter().sum();
    out.iter_mut().for_each(|p| *p /= sum);
    out
}

/// Prize money won or lost in a finished hand, in chips' worth: scaled so that a tournament where
/// first place takes everything gives plain chip results. All-in hands average `samples` runouts.
pub fn prize_payoff(
    s: &State,
    before: &[f64; MAX_PLAYERS],
    payouts: &[f64; MAX_PLAYERS],
    rng: &mut Rng,
    samples: usize,
) -> [f64; MAX_PLAYERS] {
    let n = s.n;
    let mut started = [0i64; MAX_PLAYERS];
    let mut paid_in = [0i64; MAX_PLAYERS];
    for j in 0..n {
        started[j] = s.stack[j] - s.payoff[j];
        paid_in[j] = started[j] - s.total[j];
    }
    let chips: i64 = started[..n].iter().sum();
    // Few different outcomes repeat over many runouts, so each is worked out once.
    let mut seen: Vec<([i64; MAX_PLAYERS], u32)> = Vec::new();
    s.each_runout(rng, samples, |won| match seen.iter_mut().find(|(w, _)| w == won) {
        Some((_, count)) => *count += 1,
        None => seen.push((*won, 1)),
    });
    let count: u32 = seen.iter().map(|s| s.1).sum();
    let mut out = [0f64; MAX_PLAYERS];
    for (won, times) in &seen {
        let mut after = [0i64; MAX_PLAYERS];
        for j in 0..n {
            after[j] = paid_in[j] + won[j];
        }
        let share = prize_share(&after[..n], &started[..n], payouts);
        for j in 0..n {
            out[j] += (share[j] - before[j]) * *times as f64 / count as f64 * chips as f64;
        }
    }
    out
}

/// Numbers per seat that `Record::view` gives.
pub const HABITS: usize = 8;

/// Counts of what one player did in finished hands.
#[derive(Clone, Copy, Default)]
pub struct Record {
    hands: f32,
    /// (times it happened, chances it had) per habit.
    counts: [(f32, f32); HABITS - 1],
}

/// Usual rate of each habit; a player seen little is taken to be close to it.
const USUAL: [f32; HABITS - 1] = [0.35, 0.22, 0.45, 0.35, 0.40, 0.25, 0.75];

impl Record {
    /// How many hands we know, then how far each habit is from usual. All zero for a stranger.
    pub fn view(&self) -> [f32; HABITS] {
        let mut out = [0f32; HABITS];
        out[0] = (1.0 + self.hands).ln() / 5.0;
        for (o, ((hit, seen), usual)) in out[1..].iter_mut().zip(self.counts.iter().zip(USUAL)) {
            *o = 2.0 * (hit - usual * seen) / (seen + 10.0);
        }
        out
    }

    /// Add one hand. Old hands fade, so a player who changes is noticed.
    fn add(&mut self, hand: &Record) {
        const KEEP: f32 = 0.99;
        self.hands += 1.0;
        for (a, b) in self.counts.iter_mut().zip(hand.counts) {
            *a = (a.0 * KEEP + b.0, a.1 * KEEP + b.1);
        }
    }
}

/// Everybody's habits at a table. A hand counts only once it is finished.
#[derive(Clone, Default)]
pub struct Memory {
    pub seats: [Record; MAX_PLAYERS],
    hand: [Record; MAX_PLAYERS],
    /// Voluntarily put chips in, and raised, before the flop this hand.
    entered: [bool; MAX_PLAYERS],
    raised: [bool; MAX_PLAYERS],
}

impl Memory {
    pub fn start_hand(&mut self) {
        self.hand = Default::default();
        self.entered = Default::default();
        self.raised = Default::default();
    }

    /// `kind`: 0 fold, 1 check, 2 call, 3 raise; `fraction`: raise size as a share of the pot.
    /// Call before the action is applied.
    pub fn action(&mut self, s: &State, kind: u8, fraction: f32) {
        let i = s.to_act;
        let c = &mut self.hand[i].counts;
        let mut chance = |habit: usize, hit: bool| {
            c[habit].0 += hit as u8 as f32;
            c[habit].1 += 1.0;
        };
        if s.street == 0 {
            self.entered[i] |= kind >= 2;
            self.raised[i] |= kind == 3;
            if s.cur_bet > s.bb {
                chance(2, kind == 0); // gives up to a raise
            }
        } else {
            chance(3, kind == 3); // bets or raises
            if s.cur_bet > s.bet[i] {
                chance(4, kind == 0); // gives up to a bet
            }
        }
        if kind == 3 {
            c[6].0 += fraction.min(3.0);
            c[6].1 += 1.0;
        }
    }

    pub fn finish_hand(&mut self, s: &State) {
        for j in 0..s.n {
            let c = &mut self.hand[j].counts;
            c[0] = (self.entered[j] as u8 as f32, 1.0);
            c[1] = (self.raised[j] as u8 as f32, 1.0);
            if self.entered[j] {
                c[5] = ((s.showdown && !s.folded[j]) as u8 as f32, 1.0);
            }
            self.seats[j].add(&self.hand[j]);
        }
    }
}
