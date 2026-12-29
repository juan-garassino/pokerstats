//! What the solver needs to stop at the end of the flop instead of playing out every turn and river:
//! exact all-in odds between any two hands, and a small network that estimates what each hand is
//! worth when the turn is about to be dealt, given both players' ranges.

use rayon::prelude::*;

use crate::eval::evaluate;
use crate::solve::fold_value;

/// Inputs that differ per hand, and inputs shared by all hands at one leaf.
pub const PER_HAND: usize = 5;
const BINS: usize = 8;
pub const SHARED: usize = 4 + 2 * BINS;
pub const INPUTS: usize = PER_HAND + SHARED;

/// Card odds on one flop, for the 1176 hands left in triangular order.
pub struct Flop {
    pub n: usize,
    /// Row h, column o: how often h beats o minus how often it loses, over all turns and rivers.
    /// Zero for hands that share a card.
    pub equity: Vec<f32>,
    /// Strength against a random hand: average, spread over turn cards, spread over full boards.
    stats: Vec<[f32; 3]>,
}

impl Flop {
    pub fn new(board: &[u8]) -> Flop {
        let live: Vec<u8> = (0..52).filter(|c| !board.contains(c)).collect();
        let mut hands = Vec::new();
        for hi in 1..live.len() {
            for lo in 0..hi {
                hands.push([live[lo], live[hi]]);
            }
        }
        let n = hands.len();
        let runouts: Vec<(usize, [u8; 2])> =
            (0..live.len()).flat_map(|t| (t + 1..live.len()).map(move |r| (t, r))).map(|(t, r)| (t, [live[t], live[r]])).collect();
        // Strength order on each complete board; -1 marks hands using one of its cards.
        let ranks: Vec<Vec<i16>> = runouts
            .par_iter()
            .map(|(_, [t, r])| {
                let mut scored: Vec<(u32, usize)> = hands
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| !h.contains(t) && !h.contains(r))
                    .map(|(k, h)| (evaluate(&[h[0], h[1], board[0], board[1], board[2], *t, *r]), k))
                    .collect();
                scored.sort_unstable();
                let mut out = vec![-1i16; n];
                let mut rank = 0;
                for k in 0..scored.len() {
                    if k > 0 && scored[k].0 != scored[k - 1].0 {
                        rank = k as i16;
                    }
                    out[scored[k].1] = rank;
                }
                out
            })
            .collect();

        let mut equity = vec![0f32; n * n];
        equity.par_chunks_exact_mut(n).enumerate().for_each(|(h, row)| {
            let mut wins = vec![0i16; n];
            for rank in &ranks {
                let mine = rank[h];
                if mine >= 0 {
                    for (w, &r) in wins.iter_mut().zip(rank) {
                        *w += ((mine > r) as i16 - (mine < r) as i16) * (r >= 0) as i16;
                    }
                }
            }
            for (o, (e, &w)) in row.iter_mut().zip(&wins).enumerate() {
                let share = hands[h].iter().any(|c| hands[o].contains(c));
                *e = if share { 0.0 } else { w as f32 / 990.0 };
            }
        });

        let mut by_turn = vec![(0f32, 0f32); n * live.len()];
        let mut squares = vec![0f32; n];
        for ((_, cards), rank) in runouts.iter().zip(&ranks) {
            let turns = cards.map(|c| live.iter().position(|&l| l == c).expect("live card"));
            for k in 0..n {
                if rank[k] >= 0 {
                    let strength = rank[k] as f32 / 1081.0;
                    squares[k] += strength * strength;
                    for t in turns {
                        let slot = &mut by_turn[k * live.len() + t];
                        *slot = (slot.0 + strength, slot.1 + 1.0);
                    }
                }
            }
        }
        let stats = (0..n)
            .map(|k| {
                let means: Vec<f32> =
                    by_turn[k * live.len()..][..live.len()].iter().filter(|s| s.1 > 0.0).map(|s| s.0 / s.1).collect();
                let mean = means.iter().sum::<f32>() / means.len() as f32;
                let turn = means.iter().map(|m| (m - mean).powi(2)).sum::<f32>() / means.len() as f32;
                [mean, turn.sqrt(), (squares[k] / 1081.0 - mean * mean).max(0.0).sqrt()]
            })
            .collect();
        Flop { n, equity, stats }
    }

    /// Weight-summed odds of every hand against a range.
    pub fn against(&self, opp: &[f32]) -> Vec<f32> {
        self.equity
            .chunks_exact(self.n)
            .map(|row| {
                let mut lanes = [0f32; 16];
                for (a, b) in row.chunks_exact(16).zip(opp.chunks_exact(16)) {
                    for k in 0..16 {
                        lanes[k] += a[k] * b[k];
                    }
                }
                let rest = self.n / 16 * 16;
                lanes.iter().sum::<f32>() + row[rest..].iter().zip(&opp[rest..]).map(|(a, b)| a * b).sum::<f32>()
            })
            .collect()
    }

    /// Network inputs for both seats. `depth` is the stack left behind in pots; `first` the seat
    /// that acts first on the turn.
    pub fn view(&self, ranges: [&[f32]; 2], depth: f32, first: usize) -> [View; 2] {
        let weight = [fold_value(ranges[1], 1.0), fold_value(ranges[0], 1.0)];
        let raw = [self.against(ranges[1]), self.against(ranges[0])];
        let mut bins = [[0f32; BINS]; 2];
        let mut mean = [0f32; 2];
        let mut pairs = 0f32;
        let equity = [0, 1].map(|p| {
            let e: Vec<f32> = raw[p].iter().zip(&weight[p]).map(|(&r, &w)| if w > 1e-12 { r / w } else { 0.0 }).collect();
            let mut total = 0f32;
            for k in 0..self.n {
                let w = ranges[p][k] * weight[p][k];
                total += w;
                mean[p] += w * e[k];
                let at = ((e[k] + 1.0) / 2.0 * (BINS - 1) as f32).clamp(0.0, (BINS - 1) as f32 - 1e-3);
                let (b, part) = (at as usize, at.fract());
                bins[p][b] += w * (1.0 - part);
                bins[p][b + 1] += w * part;
            }
            let scale = 1.0 / total.max(1e-20);
            mean[p] *= scale;
            bins[p].iter_mut().for_each(|b| *b *= scale);
            pairs = total;
            e
        });
        let mut equity = equity.into_iter();
        let mut weight = weight.into_iter();
        [0, 1].map(|p| {
            let mut shared = [0f32; SHARED];
            shared[0] = (p == first) as usize as f32;
            shared[1] = (1.0 + depth).ln();
            shared[2] = depth / (1.0 + depth);
            shared[3] = mean[p];
            shared[4..4 + BINS].copy_from_slice(&bins[p]);
            shared[4 + BINS..].copy_from_slice(&bins[1 - p]);
            View { equity: equity.next().unwrap(), weight: weight.next().unwrap(), shared, pairs }
        })
    }

    pub fn per_hand(&self, equity: f32, k: usize) -> [f32; PER_HAND] {
        let s = self.stats[k];
        [equity, equity * equity, s[0], s[1], s[2]]
    }
}

/// One seat's side of a leaf.
pub struct View {
    pub equity: Vec<f32>,
    /// Opponent weight that each hand can face.
    pub weight: Vec<f32>,
    pub shared: [f32; SHARED],
    pairs: f32,
}

/// Three-layer network: value in pots = equity / 2 + output.
pub struct LeafNet {
    pub width: usize,
    /// Weights stored input by input, so each input adds one row: (inputs x width), bias, ...
    pub layers: [(Vec<f32>, Vec<f32>); 3],
}

impl LeafNet {
    pub fn new(width: usize, layers: [(Vec<f32>, Vec<f32>); 3]) -> Result<LeafNet, String> {
        let shapes = [(INPUTS, width), (width, width), (width, 1)];
        for ((w, b), (i, o)) in layers.iter().zip(shapes) {
            if w.len() != i * o || b.len() != o || w.iter().chain(b).any(|x| !x.is_finite()) {
                return Err(format!("leaf network layers must be {INPUTS} x {width}, {width} x {width}, {width} x 1"));
            }
        }
        Ok(LeafNet { width, layers })
    }

    fn values(&self, flop: &Flop, view: &View) -> Vec<f32> {
        let w = self.width;
        let [first, second, last] = &self.layers;
        let mut base = first.1.clone();
        for (i, &x) in view.shared.iter().enumerate() {
            axpy(&mut base, x, &first.0[(PER_HAND + i) * w..][..w]);
        }
        let (mut a, mut b) = (vec![0f32; w], vec![0f32; w]);
        (0..flop.n)
            .map(|k| {
                if view.weight[k] <= 1e-12 {
                    return 0.0;
                }
                a.copy_from_slice(&base);
                for (i, x) in flop.per_hand(view.equity[k], k).into_iter().enumerate() {
                    axpy(&mut a, x, &first.0[i * w..][..w]);
                }
                b.copy_from_slice(&second.1);
                for (i, &x) in a.iter().enumerate() {
                    if x > 0.0 {
                        axpy(&mut b, x, &second.0[i * w..][..w]);
                    }
                }
                let out: f32 = b.iter().zip(&last.0).map(|(&x, &v)| x.max(0.0) * v).sum();
                view.equity[k] / 2.0 + out + last.1[0]
            })
            .collect()
    }

    /// Value in pots for each hand of `me`, times the opponent weight it faces. What one side
    /// wins the other loses, so any gap between the two estimates is split evenly.
    pub fn leaf(&self, flop: &Flop, ranges: [&[f32]; 2], depth: f32, first: usize, me: usize) -> Vec<f32> {
        let views = flop.view(ranges, depth, first);
        let values = [self.values(flop, &views[0]), self.values(flop, &views[1])];
        let mut gap = 0f32;
        for p in 0..2 {
            for k in 0..flop.n {
                gap += ranges[p][k] * views[p].weight[k] * values[p][k];
            }
        }
        let shift = gap / (2.0 * views[me].pairs.max(1e-20));
        values[me].iter().zip(&views[me].weight).map(|(&v, &w)| (v - shift) * w).collect()
    }
}

fn axpy(out: &mut [f32], x: f32, row: &[f32]) {
    for (o, &r) in out.iter_mut().zip(row) {
        *o += x * r;
    }
}
