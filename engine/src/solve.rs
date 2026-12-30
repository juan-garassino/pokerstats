//! Heads-up solver for the rest of a hand, from the turn or the river, or for the flop with a
//! network's estimate of what each hand is worth once the turn comes (`flop.rs`).
//!
//! Both players' possible hands (ranges) are solved at once with discounted counterfactual regret
//! minimisation: the hand is played against itself many times, every hand of both ranges moving
//! towards the actions it regrets not having taken. The average strategy approaches a balanced
//! (Nash) one for the betting tree given; `exploitability` measures how far off it still is.

use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;

use crate::eval::evaluate;
use crate::flop::{Flop, LeafNet};
use crate::game::{Action, State};

pub const COMBOS: usize = 1326;

/// Index of a two-card hand among the 1326, in the order (0,1), (0,2), (1,2), (0,3), ...
pub fn combo_index(a: u8, b: u8) -> usize {
    let (lo, hi) = if a < b { (a as usize, b as usize) } else { (b as usize, a as usize) };
    hi * (hi - 1) / 2 + lo
}

/// Bet sizes offered in the tree, as fractions of the pot after calling.
#[derive(Clone, Debug)]
pub struct Menu {
    pub bets: Vec<f64>,
    pub raises: Vec<f64>,
    /// Sizes on streets after the first one solved.
    pub later_bets: Vec<f64>,
    pub later_raises: Vec<f64>,
    /// Bets and raises per street before only all-in is offered.
    pub max_raises: usize,
    /// All-in is offered up to this many pots (and always once `max_raises` is reached, or when
    /// it is the only raise that would leave little behind).
    pub max_all_in: f64,
}

/// Hands sorted by strength on one complete board, in groups of equal strength.
struct Showdown {
    /// Hand index and its two cards numbered among the live cards, weakest first.
    order: Vec<(u16, [u8; 2])>,
    group_end: Vec<u16>,
}

enum Node {
    Fold { winner: usize, amount: f32 },
    Showdown { amount: f32, table: Arc<Showdown> },
    Chance { children: Vec<(u8, Node)> },
    /// All-in on the flop: exact odds over every turn and river.
    AllIn { amount: f32, flop: Arc<Flop> },
    /// The flop betting is over and the turn is next.
    Leaf { pot: f32, depth: f32, first: usize, flop: Arc<Flop>, net: Arc<LeafNet> },
    Act { player: usize, actions: Vec<Action>, children: Vec<Node>, regret: Vec<f32>, sum: Vec<f32> },
}

/// One step down the tree: an action, or the card dealt.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    Act(Action),
    Card(u8),
}

pub struct Solver {
    root: Node,
    hands: Vec<[u8; 2]>,
    reach: [Vec<f32>; 2],
    /// Total weight of hand pairs that do not share a card.
    pairs: f64,
    live: [usize; 2],
    /// Half of what players no longer in the hand left in the pot.
    dead: f32,
    iterations: u32,
    /// How often a player does something at random instead, while solving. Balanced play then also
    /// has an answer to actions it would never see; `exploitability` does not count the slips.
    pub slip: f32,
}

struct Builder<'a> {
    menu: &'a Menu,
    hands: &'a [[u8; 2]],
    tables: HashMap<u8, Arc<Showdown>>,
    first_street: usize,
    /// Board cards known at the root.
    board_len: usize,
    /// The two seats still in the hand; player 0 of the tree is the lower one.
    live: [usize; 2],
    flop: Option<(Arc<Flop>, Arc<LeafNet>)>,
}

impl Builder<'_> {
    fn table(&mut self, board: &[u8; 5]) -> Arc<Showdown> {
        let hands = self.hands;
        let live = |c: u8| c - board[..self.board_len].iter().filter(|&&b| b < c).count() as u8;
        self.tables
            .entry(board[4])
            .or_insert_with(|| {
                let mut scored: Vec<(u32, u16)> = hands
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| !h.contains(&board[4]))
                    .map(|(i, h)| (evaluate(&[h[0], h[1], board[0], board[1], board[2], board[3], board[4]]), i as u16))
                    .collect();
                scored.sort_unstable();
                let mut group_end = Vec::new();
                for k in 0..scored.len() {
                    if k + 1 == scored.len() || scored[k + 1].0 != scored[k].0 {
                        group_end.push(k as u16 + 1);
                    }
                }
                Arc::new(Showdown { order: scored.into_iter().map(|s| (s.1, hands[s.1 as usize].map(live))).collect(), group_end })
            })
            .clone()
    }

    /// Deal every possible river card and continue with `next` on each.
    fn chance(&mut self, s: &State, mut next: impl FnMut(&mut Self, State) -> Node) -> Node {
        let children = (0..52u8)
            .filter(|c| !s.board[..4].contains(c))
            .map(|c| {
                let mut dealt = s.clone();
                dealt.board[4] = c;
                (c, next(self, dealt))
            })
            .collect();
        Node::Chance { children }
    }

    fn actions(&self, s: &State, raises: usize, forced: Option<Action>) -> Vec<Action> {
        let legal = s.legal();
        let mut out = Vec::new();
        if legal.can_fold {
            out.push(Action::Fold);
        }
        out.push(Action::CheckCall);
        if legal.can_raise {
            let first = s.street == self.first_street;
            let sizes = match (legal.to_call > 0, first) {
                (false, true) => &self.menu.bets,
                (true, true) => &self.menu.raises,
                (false, false) => &self.menu.later_bets,
                (true, false) => &self.menu.later_raises,
            };
            let pot = (s.pot() + legal.to_call) as f64;
            let mut amounts = Vec::new();
            let all_in = (legal.max_raise_to - s.cur_bet) as f64;
            if all_in <= self.menu.max_all_in * pot || (first && raises >= self.menu.max_raises) {
                amounts.push(legal.max_raise_to);
            }
            if raises < self.menu.max_raises {
                for f in sizes {
                    let to = (s.cur_bet + (f * pot).round() as i64).max(legal.min_raise_to);
                    // A size that commits nearly the whole stack is played as all-in.
                    let small = ((to - s.bet[s.to_act]) as f64) < 0.8 * s.stack[s.to_act] as f64;
                    amounts.push(if small { to } else { legal.max_raise_to });
                }
            }
            if let Some(Action::RaiseTo(to)) = forced {
                amounts.push(to);
            }
            amounts.sort_unstable();
            amounts.dedup();
            out.extend(amounts.into_iter().map(Action::RaiseTo));
        }
        out
    }

    fn build(&mut self, s: State, raises: usize, forced: &[Action]) -> Node {
        if s.done {
            // Both have put in the same by now, so winning is worth half the pot more than splitting it
            // and losing half the pot less. Chips from players who folded earlier add the same constant
            // to every result, which changes no decision (`values` adds it back).
            let amount = s.pot() as f32 / 2.0;
            if !s.showdown {
                return Node::Fold { winner: s.folded[self.live[0]] as usize, amount };
            }
            if let Some((flop, _)) = &self.flop {
                return Node::AllIn { amount, flop: flop.clone() };
            }
            if s.runout_from == Some(4) {
                return self.chance(&s, |b, dealt| Node::Showdown { amount, table: b.table(&dealt.board) });
            }
            return Node::Showdown { amount, table: self.table(&s.board) };
        }
        let actions = self.actions(&s, raises, forced.first().copied());
        let children = actions
            .iter()
            .map(|&a| {
                let mut next = s.clone();
                next.apply(a).expect("legal action");
                let rest = if forced.first() == Some(&a) { &forced[1..] } else { &[] };
                if !next.done && next.street > s.street {
                    if let Some((flop, net)) = &self.flop {
                        let pot = next.pot() as f32;
                        let behind = next.stack[self.live[0]].min(next.stack[self.live[1]]) as f32;
                        return Node::Leaf { pot, depth: behind / pot, first: (next.to_act == self.live[1]) as usize, flop: flop.clone(), net: net.clone() };
                    }
                    return self.chance(&next, |b, dealt| b.build(dealt, 0, &[]));
                }
                self.build(next, raises + matches!(a, Action::RaiseTo(_)) as usize, rest)
            })
            .collect();
        let size = actions.len() * self.hands.len();
        Node::Act { player: (s.to_act == self.live[1]) as usize, actions, children, regret: vec![0.0; size], sum: vec![0.0; size] }
    }
}

/// Weight held by each live card, and `total` weight, for a range in triangular order: hands
/// (0,1), (0,2), (1,2), ... over the live cards, so each second card owns one contiguous row.
fn card_weights(opp: &[f32]) -> ([f32; 52], f32) {
    let mut card = [0f32; 52];
    let (mut start, mut hi, mut total) = (0, 1, 0f32);
    while start < opp.len() {
        let row = &opp[start..start + hi];
        let mut sum = 0f32;
        for (c, &r) in card[..hi].iter_mut().zip(row) {
            *c += r;
            sum += r;
        }
        card[hi] += sum;
        total += sum;
        start += hi;
        hi += 1;
    }
    (card, total)
}

/// Weight of opponent hands sharing no card with each of ours, times `scale`.
pub(crate) fn fold_value(opp: &[f32], scale: f32) -> Vec<f32> {
    let (card, total) = card_weights(opp);
    let mut out = vec![0f32; opp.len()];
    let (mut start, mut hi) = (0, 1);
    while start < opp.len() {
        let base = total - card[hi];
        for ((o, &r), &c) in out[start..start + hi].iter_mut().zip(&opp[start..start + hi]).zip(&card[..hi]) {
            *o = scale * (base - c + r);
        }
        start += hi;
        hi += 1;
    }
    out
}

/// Weaker hands beaten minus stronger hands lost to, times `amount`. Going up in strength,
/// that is the weight before our group plus the weight up to its end, minus all of it.
fn showdown_value(table: &Showdown, opp: &[f32], amount: f32) -> Vec<f32> {
    let mut out = vec![0f32; opp.len()];
    let (all, all_total) = card_weights(opp);
    let mut card = [0f32; 52];
    let mut total = 0f32;
    let mut start = 0;
    for &end in &table.group_end {
        let group = &table.order[start..end as usize];
        start = end as usize;
        for &(i, h) in group {
            out[i as usize] = total - card[h[0] as usize] - card[h[1] as usize];
        }
        for &(i, h) in group {
            let r = opp[i as usize];
            total += r;
            card[h[0] as usize] += r;
            card[h[1] as usize] += r;
        }
        for &(i, h) in group {
            let (x, y) = (h[0] as usize, h[1] as usize);
            let after = total - card[x] - card[y];
            let o = &mut out[i as usize];
            *o = amount * (*o + after - (all_total - all[x] - all[y]));
        }
    }
    out
}

/// Positive parts scaled to sum to one per hand; uniform where nothing is positive.
fn normalised(weights: &[f32], hands: usize) -> Vec<f32> {
    let actions = weights.len() / hands;
    let mut total = vec![0f32; hands];
    for row in weights.chunks_exact(hands) {
        for (t, &w) in total.iter_mut().zip(row) {
            *t += w.max(0.0);
        }
    }
    let mut out = vec![0f32; weights.len()];
    for (o, w) in out.chunks_exact_mut(hands).zip(weights.chunks_exact(hands)) {
        for k in 0..hands {
            o[k] = if total[k] > 1e-12 { w[k].max(0.0) / total[k] } else { 1.0 / actions as f32 };
        }
    }
    out
}

fn without_card(hands: &[[u8; 2]], reach: &[f32], card: u8) -> Vec<f32> {
    hands.iter().zip(reach).map(|(h, &r)| if h[0] == card || h[1] == card { 0.0 } else { r }).collect()
}

fn add(total: &mut [f32], part: &[f32]) {
    for (t, &p) in total.iter_mut().zip(part) {
        *t += p;
    }
}

fn times(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

/// Average over the river cards. Four hole cards are out, so 44 cards are possible for any pair.
fn combine_rivers(hands: &[[u8; 2]], parts: Vec<(u8, Vec<f32>)>) -> Vec<f32> {
    let mut out = vec![0f32; hands.len()];
    for (card, part) in parts {
        for (k, h) in hands.iter().enumerate() {
            if h[0] != card && h[1] != card {
                out[k] += part[k] / 44.0;
            }
        }
    }
    out
}

/// Hands left on a flop. Flop trees have no river cards to share out between cores, so there the
/// work is split by action instead.
const FLOP_HANDS: usize = 1176;

fn scaled(mut values: Vec<f32>, by: f32) -> Vec<f32> {
    values.iter_mut().for_each(|v| *v *= by);
    values
}

fn leaf_value(node: &Node, me: usize, mine: &[f32], opp: &[f32]) -> Vec<f32> {
    let Node::Leaf { pot, depth, first, flop, net } = node else { unreachable!("not a leaf") };
    let ranges = if me == 0 { [mine, opp] } else { [opp, mine] };
    scaled(net.leaf(flop, ranges, *depth, *first, me), *pot)
}

fn each_child(
    children: &mut [Node],
    strategy: &[f32],
    n: usize,
    one: impl Fn((&mut Node, &[f32])) -> Vec<f32> + Sync + Send,
) -> Vec<Vec<f32>> {
    if n == FLOP_HANDS {
        children.par_iter_mut().zip(strategy.par_chunks_exact(n)).map(one).collect()
    } else {
        children.iter_mut().zip(strategy.chunks_exact(n)).map(one).collect()
    }
}

/// One pass updating player `me`; returns each hand's value against the opponent's reach.
fn train(node: &mut Node, hands: &[[u8; 2]], me: usize, mine: &[f32], opp: &[f32], t: f32, slip: f32) -> Vec<f32> {
    let n = hands.len();
    match node {
        Node::Fold { winner, amount } => fold_value(opp, if *winner == me { *amount } else { -*amount }),
        Node::Showdown { amount, table } => showdown_value(table, opp, *amount),
        Node::AllIn { amount, flop } => scaled(flop.against(opp), *amount),
        Node::Leaf { .. } => leaf_value(node, me, mine, opp),
        Node::Chance { children } => {
            let parts = children
                .par_iter_mut()
                .map(|(c, child)| {
                    let (m, o) = (without_card(hands, mine, *c), without_card(hands, opp, *c));
                    (*c, train(child, hands, me, &m, &o, t, slip))
                })
                .collect();
            combine_rivers(hands, parts)
        }
        Node::Act { player, children, regret, sum, .. } => {
            let strategy = normalised(regret, n);
            let mut value = vec![0f32; n];
            if *player != me {
                // Now and then the opponent slips and does anything, so no decision is left unprepared.
                let floor = slip / children.len() as f32;
                let slipped: Vec<f32> = strategy.iter().map(|s| (1.0 - slip) * s + floor).collect();
                let one = |(child, s): (&mut Node, &[f32])| train(child, hands, me, mine, &times(opp, s), t, slip);
                for v in each_child(children, &slipped, n, one) {
                    add(&mut value, &v);
                }
                return value;
            }
            let mut by_action = Vec::with_capacity(regret.len());
            let one = |(child, s): (&mut Node, &[f32])| train(child, hands, me, &times(mine, s), opp, t, slip);
            let parts = each_child(children, &strategy, n, one);
            for (v, s) in parts.into_iter().zip(strategy.chunks_exact(n)) {
                add(&mut value, &times(&v, s));
                by_action.extend_from_slice(&v);
            }
            // Discounting: early, poorly informed rounds count less.
            let positive = t.powf(1.5) / (t.powf(1.5) + 1.0);
            let average = (t / (t + 1.0)).powi(2);
            for a in 0..children.len() {
                for k in 0..n {
                    let i = a * n + k;
                    let r = regret[i] + by_action[i] - value[k];
                    regret[i] = r * if r > 0.0 { positive } else { 0.5 };
                    sum[i] = (sum[i] + mine[k] * strategy[i]) * average;
                }
            }
            value
        }
    }
}

/// Values for player `me` against the opponent's average strategy: playing the best reply with
/// `best`, otherwise playing our own average strategy. `mine` is our average strategy's reach; only
/// the estimates at the end of the flop use it.
fn respond(node: &Node, hands: &[[u8; 2]], me: usize, mine: &[f32], opp: &[f32], best: bool) -> Vec<f32> {
    let n = hands.len();
    match node {
        Node::Fold { winner, amount } => fold_value(opp, if *winner == me { *amount } else { -*amount }),
        Node::Showdown { amount, table } => showdown_value(table, opp, *amount),
        Node::AllIn { amount, flop } => scaled(flop.against(opp), *amount),
        Node::Leaf { .. } => leaf_value(node, me, mine, opp),
        Node::Chance { children } => {
            let parts = children
                .par_iter()
                .map(|(c, child)| {
                    let (m, o) = (without_card(hands, mine, *c), without_card(hands, opp, *c));
                    (*c, respond(child, hands, me, &m, &o, best))
                })
                .collect();
            combine_rivers(hands, parts)
        }
        Node::Act { player, children, sum, .. } => {
            let strategy = normalised(sum, n);
            let mut value = vec![if best && *player == me { f32::MIN } else { 0.0 }; n];
            for (child, s) in children.iter().zip(strategy.chunks_exact(n)) {
                if *player != me {
                    add(&mut value, &respond(child, hands, me, mine, &times(opp, s), best));
                    continue;
                }
                let v = respond(child, hands, me, &times(mine, s), opp, best);
                for k in 0..n {
                    value[k] = if best { value[k].max(v[k]) } else { value[k] + v[k] * s[k] };
                }
            }
            value
        }
    }
}

impl Solver {
    /// `state` is a hand with two players left, both with chips, at any table size, on the turn or river, or on the flop if `leaf` is given. `ranges` gives the weight of each
    /// of the two (lower seat first) for all
    /// 1326 hands (`combo_index` order); hands using a board card are ignored. `path` lists
    /// actions already taken from `state`; their exact sizes are included in the tree.
    pub fn new(state: &State, ranges: [&[f32]; 2], menu: &Menu, path: &[Action], leaf: Option<Arc<LeafNet>>) -> Result<Solver, String> {
        let live: Vec<usize> = (0..state.n).filter(|&j| !state.folded[j]).collect();
        if live.len() != 2 || state.done || state.street < if leaf.is_some() { 1 } else { 2 } {
            return Err("the solver needs a hand in progress between two players on the turn or river (or the flop, with a leaf network)".into());
        }
        if ranges.iter().any(|r| r.len() != COMBOS || r.iter().any(|w| !w.is_finite() || *w < 0.0)) {
            return Err(format!("each range needs {COMBOS} finite weights of zero or more"));
        }
        let mut check = state.clone();
        for &a in path {
            check.apply(a).map_err(|e| format!("illegal action in path: {e:?}"))?;
        }
        let board = &state.board[..state.board_len()];
        let mut hands = Vec::new();
        let mut reach = [Vec::new(), Vec::new()];
        for hi in 1..52u8 {
            for lo in 0..hi {
                if !board.contains(&lo) && !board.contains(&hi) {
                    hands.push([lo, hi]);
                    for p in 0..2 {
                        reach[p].push(ranges[p][combo_index(lo, hi)]);
                    }
                }
            }
        }
        for r in reach.iter_mut() {
            let total: f32 = r.iter().sum();
            if total <= 0.0 {
                return Err("a range has no hands left on this board".into());
            }
            r.iter_mut().for_each(|w| *w /= total);
        }
        let weight = fold_value(&reach[1], 1.0);
        let pairs = weight.iter().zip(&reach[0]).map(|(&a, &b)| (a * b) as f64).sum::<f64>();
        if pairs <= 1e-9 {
            return Err("the two ranges cannot be held at the same time".into());
        }
        let flop = leaf.filter(|_| state.street == 1).map(|net| (Arc::new(Flop::new(board)), net));
        let live = [live[0], live[1]];
        let dead = (0..state.n).filter(|j| !live.contains(j)).map(|j| state.total[j]).sum::<i64>() as f32 / 2.0;
        let mut builder = Builder { menu, flop, live, hands: &hands, tables: HashMap::new(), first_street: state.street, board_len: board.len() };
        let root = builder.build(state.clone(), 0, path);
        Ok(Solver { root, hands, reach, pairs, live, dead, iterations: 0, slip: 0.0 })
    }

    pub fn run(&mut self, iterations: u32) {
        for _ in 0..iterations {
            self.iterations += 1;
            for me in 0..2 {
                train(&mut self.root, &self.hands, me, &self.reach[me], &self.reach[1 - me], self.iterations as f32, self.slip);
            }
        }
    }

    fn total(&self, me: usize, best: bool) -> f64 {
        let v = respond(&self.root, &self.hands, me, &self.reach[me], &self.reach[1 - me], best);
        v.iter().zip(&self.reach[me]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() / self.pairs
    }

    /// Chips per hand a perfect opponent wins against the average strategy, averaged over seats.
    pub fn exploitability(&self) -> f64 {
        (self.total(0, true) + self.total(1, true)) / 2.0
    }

    /// The lower seat's average result in chips, counted from the start of the hand.
    pub fn value(&self) -> f64 {
        self.total(0, false) + self.dead as f64
    }

    /// Each hand's average result in chips at the root for `player` (0 or 1, the lower
    /// seat first), both sides playing the average
    /// strategy, by `combo_index`. Zero for hands that cannot be held.
    pub fn values(&self, player: usize) -> Vec<f32> {
        let v = respond(&self.root, &self.hands, player, &self.reach[player], &self.reach[1 - player], false);
        let weight = fold_value(&self.reach[1 - player], 1.0);
        let mut out = vec![0f32; COMBOS];
        for (k, h) in self.hands.iter().enumerate() {
            if weight[k] > 1e-9 {
                out[combo_index(h[0], h[1])] = v[k] / weight[k] + self.dead;
            }
        }
        out
    }

    /// What each action is worth in chips to each hand of the player to act after `path`, as actions x 1326,
    /// both sides playing the average strategy from there on. Only differences between actions of one hand
    /// have a meaning. Hands that cannot be held, or never against this opponent, get zero.
    pub fn action_values(&self, path: &[Step]) -> Option<Vec<f32>> {
        let n = self.hands.len();
        let (mut node, mut reach) = (&self.root, self.reach.clone());
        for step in path {
            node = match (node, step) {
                (Node::Act { player, actions, children, sum, .. }, Step::Act(a)) => {
                    let i = actions.iter().position(|b| b == a)?;
                    reach[*player] = times(&reach[*player], &normalised(sum, n)[i * n..(i + 1) * n]);
                    &children[i]
                }
                (Node::Chance { children }, Step::Card(c)) => {
                    reach = reach.map(|r| without_card(&self.hands, &r, *c));
                    &children.iter().find(|(card, _)| card == c)?.1
                }
                _ => return None,
            }
        }
        let Node::Act { player, children, sum, .. } = node else { return None };
        let (mine, opp) = (&reach[*player], &reach[1 - *player]);
        let (strategy, weight) = (normalised(sum, n), fold_value(opp, 1.0));
        let floor = 1e-6 * opp.iter().sum::<f32>();
        let mut out = vec![0f32; children.len() * COMBOS];
        for (a, (child, s)) in children.iter().zip(strategy.chunks_exact(n)).enumerate() {
            let v = respond(child, &self.hands, *player, &times(mine, s), opp, false);
            for (k, h) in self.hands.iter().enumerate() {
                if weight[k] > floor {
                    out[a * COMBOS + combo_index(h[0], h[1])] = v[k] / weight[k];
                }
            }
        }
        Some(out)
    }

    /// Replaces the average strategy at the decision after `path` (probabilities as actions x 1326, in
    /// the order `strategy` gives them), so that `exploitability` measures somebody else's play.
    pub fn set_strategy(&mut self, path: &[Step], probs: &[f32]) -> Result<(), String> {
        let mut node = &mut self.root;
        for step in path {
            node = match (node, step) {
                (Node::Act { actions, children, .. }, Step::Act(a)) => {
                    let i = actions.iter().position(|b| b == a).ok_or("the path is not in the tree")?;
                    &mut children[i]
                }
                (Node::Chance { children }, Step::Card(c)) => {
                    &mut children.iter_mut().find(|(card, _)| card == c).ok_or("that card cannot come")?.1
                }
                _ => return Err("the path is not in the tree".into()),
            };
        }
        let Node::Act { actions, sum, .. } = node else { return Err("no decision after this path".into()) };
        if probs.len() != actions.len() * COMBOS || probs.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err(format!("expected {} x {COMBOS} probabilities", actions.len()));
        }
        let n = self.hands.len();
        for a in 0..actions.len() {
            for (k, h) in self.hands.iter().enumerate() {
                sum[a * n + k] = probs[a * COMBOS + combo_index(h[0], h[1])];
            }
        }
        Ok(())
    }

    /// The decision after `path`: (seat to act, actions, probabilities as actions x 1326).
    /// Hands that cannot be held get probability zero. `None` if the path leaves the first street
    /// or the tree.
    pub fn strategy(&self, path: &[Action]) -> Option<(usize, Vec<Action>, Vec<f32>)> {
        self.strategy_at(&path.iter().map(|&a| Step::Act(a)).collect::<Vec<_>>())
    }

    /// Like `strategy`, for any street of the tree: the path may include the river card.
    pub fn strategy_at(&self, path: &[Step]) -> Option<(usize, Vec<Action>, Vec<f32>)> {
        let mut node = &self.root;
        for step in path {
            node = match (node, step) {
                (Node::Act { actions, children, .. }, Step::Act(a)) => &children[actions.iter().position(|b| b == a)?],
                (Node::Chance { children }, Step::Card(c)) => &children.iter().find(|(card, _)| card == c)?.1,
                _ => return None,
            }
        }
        let Node::Act { player, actions, sum, .. } = node else { return None };
        let n = self.hands.len();
        let probs = normalised(sum, n);
        let mut out = vec![0f32; actions.len() * COMBOS];
        for a in 0..actions.len() {
            for (k, h) in self.hands.iter().enumerate() {
                out[a * COMBOS + combo_index(h[0], h[1])] = probs[a * n + k];
            }
        }
        Some((self.live[*player], actions.clone(), out))
    }
}
