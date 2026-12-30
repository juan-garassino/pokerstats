//! Random number generation, dealing and random play (benchmarks and property tests).

use crate::game::{Action, State};

/// xoshiro256++ seeded with splitmix64.
#[derive(Clone, Debug)]
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Rng([next(), next(), next(), next()])
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform integer in `0..n`.
    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }

    /// Uniform integer in `lo..=hi`.
    #[inline]
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
}

const FRESH_DECK: [u8; 52] = {
    let mut deck = [0u8; 52];
    let mut i = 0;
    while i < 52 {
        deck[i] = i as u8;
        i += 1;
    }
    deck
};

pub const MAX_DEAL: usize = 2 * crate::game::MAX_PLAYERS + 5;

/// The first `k` cards of a freshly shuffled deck (the rest of the array is unspecified).
#[inline]
pub fn deal(rng: &mut Rng, k: usize) -> [u8; MAX_DEAL] {
    let mut deck = FRESH_DECK;
    let mut out = [0u8; MAX_DEAL];
    for i in 0..k {
        let j = i + rng.below((52 - i) as u64) as usize;
        deck.swap(i, j);
        out[i] = deck[i];
    }
    out
}

/// A uniformly random legal action type, with a mix of small, arbitrary and all-in raise sizes.
pub fn random_action(state: &State, rng: &mut Rng) -> Action {
    let legal = state.legal();
    let options = 1 + legal.can_fold as u64 + legal.can_raise as u64;
    let mut pick = rng.below(options);
    if legal.can_fold {
        if pick == 0 {
            return Action::Fold;
        }
        pick -= 1;
    }
    if pick == 0 {
        return Action::CheckCall;
    }
    let (lo, hi) = (legal.min_raise_to, legal.max_raise_to);
    let to = match rng.below(4) {
        0 => hi,
        1 => rng.range(lo, hi),
        _ => rng.range(lo, hi.min(lo + 4 * state.bb)),
    };
    Action::RaiseTo(to)
}

/// Play `hands` random hands; returns the number of actions taken.
pub fn random_playouts(hands: u64, n: usize, sb: i64, bb: i64, stack: i64, seed: u64) -> u64 {
    let mut rng = Rng::new(seed);
    let stacks = [stack; crate::game::MAX_PLAYERS];
    let mut actions = 0u64;
    let mut checksum = 0i64;
    for h in 0..hands {
        let cards = deal(&mut rng, 2 * n + 5);
        let mut state = State::new_unchecked(n, sb, bb, 0, (h % n as u64) as usize, &stacks[..n], &cards[..2 * n + 5]);
        while !state.done {
            let a = random_action(&state, &mut rng);
            state.apply(a).expect("legal action");
            actions += 1;
        }
        checksum += state.payoff[0];
    }
    std::hint::black_box(checksum);
    actions
}
