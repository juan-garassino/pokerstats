//! Python bindings: `Game` (one table, explicit deck) and `BatchEnv` (many tables, NumPy arrays).

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::game::{Action, Illegal, State, MAX_PLAYERS};
use crate::sim::{deal, Rng};
use crate::flop::{Flop as FlopCore, LeafNet as LeafCore, INPUTS, PER_HAND};
use crate::table::{prize_payoff, prize_share, random_payouts, Memory, HABITS};
use crate::solve::{combo_index, Menu, Solver as Core, Step, COMBOS};

fn illegal(e: Illegal) -> PyErr {
    PyValueError::new_err(format!("illegal action: {e:?}"))
}

fn visible_board(s: &State) -> usize {
    if s.done && s.showdown {
        5
    } else {
        s.board_len()
    }
}

/// One table with an explicit deck: hole cards for seats 0..n (two each), then five board cards.
#[pyclass]
struct Game {
    s: State,
}

#[pymethods]
impl Game {
    #[new]
    #[pyo3(signature = (stacks, deck, button=0, sb=1, bb=2, ante=0))]
    fn new(stacks: Vec<i64>, deck: Vec<i64>, button: usize, sb: i64, bb: i64, ante: i64) -> PyResult<Self> {
        let cards: Vec<u8> = deck.iter().map(|&c| if (0..52).contains(&c) { c as u8 } else { 255 }).collect();
        State::with_ante(stacks.len(), sb, bb, ante, button, &stacks, &cards)
            .map(|s| Game { s })
            .map_err(PyValueError::new_err)
    }

    fn copy(&self) -> Game {
        Game { s: self.s.clone() }
    }

    fn fold(&mut self) -> PyResult<()> {
        self.s.apply(Action::Fold).map_err(illegal)
    }

    fn check_call(&mut self) -> PyResult<()> {
        self.s.apply(Action::CheckCall).map_err(illegal)
    }

    fn raise_to(&mut self, amount: i64) -> PyResult<()> {
        self.s.apply(Action::RaiseTo(amount)).map_err(illegal)
    }

    #[getter]
    fn done(&self) -> bool {
        self.s.done
    }
    #[getter]
    fn showdown(&self) -> bool {
        self.s.showdown
    }
    #[getter]
    fn to_act(&self) -> Option<usize> {
        (!self.s.done).then_some(self.s.to_act)
    }
    #[getter]
    fn street(&self) -> usize {
        self.s.street
    }
    #[getter]
    fn button(&self) -> usize {
        self.s.button
    }
    #[getter]
    fn pot(&self) -> i64 {
        self.s.pot()
    }
    #[getter]
    fn stacks(&self) -> Vec<i64> {
        self.s.stack[..self.s.n].to_vec()
    }
    #[getter]
    fn bets(&self) -> Vec<i64> {
        self.s.bet[..self.s.n].to_vec()
    }
    #[getter]
    fn totals(&self) -> Vec<i64> {
        self.s.total[..self.s.n].to_vec()
    }
    #[getter]
    fn folded(&self) -> Vec<bool> {
        self.s.folded[..self.s.n].to_vec()
    }
    #[getter]
    fn board(&self) -> Vec<i64> {
        self.s.board[..visible_board(&self.s)].iter().map(|&c| c as i64).collect()
    }
    #[getter]
    fn payoffs(&self) -> Vec<i64> {
        self.s.payoff[..self.s.n].to_vec()
    }
    #[getter]
    fn expected_payoffs(&self) -> Vec<f64> {
        self.s.expected_payoff()[..self.s.n].to_vec()
    }
    #[getter]
    fn can_fold(&self) -> bool {
        self.s.legal().can_fold
    }
    #[getter]
    fn to_call(&self) -> i64 {
        self.s.legal().to_call
    }
    #[getter]
    fn can_raise(&self) -> bool {
        self.s.legal().can_raise
    }
    #[getter]
    fn min_raise_to(&self) -> i64 {
        self.s.legal().min_raise_to
    }
    #[getter]
    fn max_raise_to(&self) -> i64 {
        self.s.legal().max_raise_to
    }
}

fn to_path(path: &[(i64, i64)]) -> PyResult<Vec<Action>> {
    path.iter()
        .map(|&(kind, amount)| match kind {
            0 => Ok(Action::Fold),
            1 => Ok(Action::CheckCall),
            2 => Ok(Action::RaiseTo(amount)),
            k => Err(PyValueError::new_err(format!("unknown action kind {k}"))),
        })
        .collect()
}

/// Like `to_path`, where (3, card) is the river card.
fn to_steps(path: &[(i64, i64)]) -> PyResult<Vec<Step>> {
    path.iter()
        .map(|&(kind, x)| match kind {
            3 if (0..52).contains(&x) => Ok(Step::Card(x as u8)),
            _ => Ok(Step::Act(to_path(&[(kind, x)])?[0])),
        })
        .collect()
}

/// Balanced play for the rest of a heads-up hand from the turn or river, for whole ranges.
/// `ranges` is float32 (2, 1326), one row per seat, hand (lo, hi) at hi * (hi - 1) / 2 + lo.
/// `path` is the (kind, amount) actions already taken since `game`, as in `BatchEnv.step`.
#[pyclass]
struct Solver {
    core: Core,
}

#[pymethods]
impl Solver {
    #[new]
    #[pyo3(signature = (game, ranges, path=Vec::new(), bets=vec![0.33, 0.75, 1.5], raises=vec![0.75],
                        later_bets=vec![0.75], later_raises=Vec::new(), max_raises=2, max_all_in=3.0, leaf=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        game: PyRef<'_, Game>,
        ranges: PyReadonlyArray2<f32>,
        path: Vec<(i64, i64)>,
        bets: Vec<f64>,
        raises: Vec<f64>,
        later_bets: Vec<f64>,
        later_raises: Vec<f64>,
        max_raises: usize,
        max_all_in: f64,
        leaf: Option<PyRef<'_, LeafNet>>,
    ) -> PyResult<Self> {
        let r = ranges.as_array();
        if r.dim() != (2, COMBOS) {
            return Err(PyValueError::new_err("ranges must have shape (2, 1326)"));
        }
        let (a, b) = (r.row(0).to_vec(), r.row(1).to_vec());
        let menu = Menu { bets, raises, later_bets, later_raises, max_raises, max_all_in };
        let leaf = leaf.map(|net| net.core.clone());
        Core::new(&game.s, [&a, &b], &menu, &to_path(&path)?, leaf).map(|core| Solver { core }).map_err(PyValueError::new_err)
    }

    /// `slip` is how often a player acts at random while solving, so rare decisions get good answers too.
    #[pyo3(signature = (iterations, slip=0.0))]
    fn run(&mut self, py: Python<'_>, iterations: u32, slip: f32) {
        self.core.slip = slip;
        py.allow_threads(|| self.core.run(iterations));
    }

    fn exploitability(&self, py: Python<'_>) -> f64 {
        py.allow_threads(|| self.core.exploitability())
    }

    /// Put another player's strategy at the decision after `path`: float32 (actions, 1326), in the order
    /// `strategy` lists the actions. `exploitability` then measures that player. (3, card) in a path deals the river.
    fn set_strategy(&mut self, path: Vec<(i64, i64)>, probs: PyReadonlyArray2<f32>) -> PyResult<()> {
        let flat: Vec<f32> = probs.as_array().iter().copied().collect();
        self.core.set_strategy(&to_steps(&path)?, &flat).map_err(PyValueError::new_err)
    }

    /// What each action after `path` is worth in chips to each hand of the player to act, as float32
    /// (actions, 1326) in the order of `strategy`; None if the path is not in the tree.
    fn action_values<'py>(&self, py: Python<'py>, path: Vec<(i64, i64)>) -> PyResult<Option<Bound<'py, numpy::PyArray2<f32>>>> {
        let steps = to_steps(&path)?;
        let found = py.allow_threads(|| self.core.action_values(&steps));
        Ok(found.map(|v| Array2::from_shape_vec((v.len() / COMBOS, COMBOS), v).expect("shape").into_pyarray(py)))
    }

    /// Average result in chips for every hand of both seats at the root, as float32 (2, 1326).
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f32>> {
        let both = py.allow_threads(|| [self.core.values(0), self.core.values(1)].concat());
        Array2::from_shape_vec((2, COMBOS), both).expect("shape").into_pyarray(py)
    }

    /// (seat to act, [(kind, amount), ...], float32 probabilities (actions, 1326)) after `path`,
    /// or None if the path is not in the tree.
    #[allow(clippy::type_complexity)]
    fn strategy<'py>(
        &self,
        py: Python<'py>,
        path: Vec<(i64, i64)>,
    ) -> PyResult<Option<(usize, Vec<(i64, i64)>, Bound<'py, numpy::PyArray2<f32>>)>> {
        Ok(self.core.strategy_at(&to_steps(&path)?).map(|(seat, actions, probs)| {
            let names: Vec<(i64, i64)> = actions
                .iter()
                .map(|a| match a {
                    Action::Fold => (0, 0),
                    Action::CheckCall => (1, 0),
                    Action::RaiseTo(to) => (2, *to),
                })
                .collect();
            let shape = (names.len(), COMBOS);
            (seat, names, Array2::from_shape_vec(shape, probs).expect("shape").into_pyarray(py))
        }))
    }
}

/// The small network that values hands at the end of the flop: weights as (inputs, outputs) arrays.
#[pyclass(frozen)]
struct LeafNet {
    core: std::sync::Arc<LeafCore>,
}

#[pymethods]
impl LeafNet {
    #[new]
    fn new(weights: Vec<PyReadonlyArray2<f32>>, biases: Vec<Vec<f32>>) -> PyResult<Self> {
        let width = biases.first().map_or(0, |b| b.len());
        let layers: Vec<_> = weights.iter().zip(biases).map(|(w, b)| (w.as_array().iter().copied().collect(), b)).collect();
        let layers = layers.try_into().map_err(|_| PyValueError::new_err("the leaf network has three layers"))?;
        LeafCore::new(width, layers).map(|core| LeafNet { core: std::sync::Arc::new(core) }).map_err(PyValueError::new_err)
    }
}

/// Card odds on one flop; builds the leaf network's inputs for training.
#[pyclass(frozen)]
struct Flop {
    core: FlopCore,
    index: Vec<usize>,
}

#[pymethods]
impl Flop {
    #[new]
    fn new(py: Python<'_>, board: Vec<u8>) -> PyResult<Self> {
        let distinct = board.iter().enumerate().all(|(k, c)| *c < 52 && !board[..k].contains(c));
        if board.len() != 3 || !distinct {
            return Err(PyValueError::new_err("a flop is three different cards"));
        }
        let mut index = Vec::new();
        for hi in 1..52u8 {
            for lo in 0..hi {
                if !board.contains(&lo) && !board.contains(&hi) {
                    index.push(combo_index(lo, hi));
                }
            }
        }
        Ok(Flop { core: py.allow_threads(|| FlopCore::new(&board)), index })
    }

    /// Positions of this flop's 1176 hands among the 1326.
    #[getter]
    fn hands(&self) -> Vec<usize> {
        self.index.clone()
    }

    /// Wins minus losses over all runouts, (1176, 1176).
    fn equity<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f32>> {
        Array2::from_shape_vec((self.core.n, self.core.n), self.core.equity.clone()).expect("shape").into_pyarray(py)
    }

    /// Inputs (2 x 1176, INPUTS) and the opponent weight each hand faces (2, 1176).
    #[allow(clippy::type_complexity)]
    fn inputs<'py>(
        &self,
        py: Python<'py>,
        ranges: PyReadonlyArray2<f32>,
        depth: f32,
        first: usize,
    ) -> PyResult<(Bound<'py, numpy::PyArray2<f32>>, Bound<'py, numpy::PyArray2<f32>>)> {
        let r = ranges.as_array();
        if r.dim() != (2, COMBOS) || first > 1 {
            return Err(PyValueError::new_err("ranges must have shape (2, 1326) and first must be 0 or 1"));
        }
        let own = [0, 1].map(|p| self.index.iter().map(|&k| r[[p, k]]).collect::<Vec<f32>>());
        let views = self.core.view([&own[0], &own[1]], depth, first);
        let mut x = Vec::with_capacity(2 * self.core.n * INPUTS);
        for view in &views {
            for k in 0..self.core.n {
                x.extend_from_slice(&self.core.per_hand(view.equity[k], k)[..PER_HAND]);
                x.extend_from_slice(&view.shared);
            }
        }
        let [a, b] = views;
        let weight = [a.weight, b.weight].concat();
        Ok((
            Array2::from_shape_vec((2 * self.core.n, INPUTS), x).expect("shape").into_pyarray(py),
            Array2::from_shape_vec((2, self.core.n), weight).expect("shape").into_pyarray(py),
        ))
    }
}

/// Betting-history slots kept per street (the most recent ones if a street runs longer).
const SLOTS: usize = 12;
const HIST: usize = 4 * SLOTS;
/// Stack, bets, position (11), prize share beyond chip share (1), habits (8).
const SEAT_F: usize = 12 + HABITS;
/// Pot, street, players (22), ante (2), tournament flag (1), prizes from first place down (9).
const GLOBAL_F: usize = 25 + MAX_PLAYERS;
const OPP: usize = MAX_PLAYERS - 1;

#[derive(Clone, Copy, Default)]
struct Token {
    seat: u8,
    /// 0 fold, 1 check, 2 call, 3 bet or raise.
    kind: u8,
    /// Raise size as a fraction of the pot after calling.
    fraction: f32,
    /// Chips added by the action, in big blinds.
    added_bb: f32,
    all_in: bool,
}

#[derive(Clone)]
struct History {
    tokens: [[Token; SLOTS]; 4],
    len: [usize; 4],
}

impl History {
    fn new() -> Self {
        History { tokens: [[Token::default(); SLOTS]; 4], len: [0; 4] }
    }

    fn push(&mut self, street: usize, token: Token) {
        if self.len[street] == SLOTS {
            self.tokens[street].copy_within(1.., 0);
            self.len[street] -= 1;
        }
        self.tokens[street][self.len[street]] = token;
        self.len[street] += 1;
    }
}

/// Many tables stepped together. Action kinds: 0 fold, 1 check/call, 2 raise-to `amount`.
#[pyclass]
struct BatchEnv {
    n: usize,
    sb: i64,
    bb: i64,
    stack_lo: i64,
    stack_hi: i64,
    ev_samples: usize,
    /// Share of hands with antes, and share played for prize money.
    ante_share: f64,
    prize_share: f64,
    /// Prizes on tables playing for them, and each seat's share of the pool when the hand began.
    payouts: Vec<Option<[f64; MAX_PLAYERS]>>,
    shares: Vec<[f64; MAX_PLAYERS]>,
    memory: Vec<Memory>,
    states: Vec<State>,
    history: Vec<History>,
    finished: Vec<bool>,
    final_payoff: Vec<[f32; MAX_PLAYERS]>,
    rng: Rng,
}

impl BatchEnv {
    fn sample_stacks(&mut self) -> [i64; MAX_PLAYERS] {
        let (lo, hi) = (self.stack_lo as f64, self.stack_hi as f64);
        let draw = |rng: &mut Rng| {
            let u = rng.next_u64() as f64 / u64::MAX as f64;
            ((lo.ln() + u * (hi.ln() - lo.ln())).exp().round() as i64).clamp(self.stack_lo, self.stack_hi)
        };
        if self.stack_lo == self.stack_hi {
            return [self.stack_lo; MAX_PLAYERS];
        }
        // Half the hands are played with equal stacks, half with independent ones.
        if self.rng.below(2) == 0 {
            return [draw(&mut self.rng); MAX_PLAYERS];
        }
        let mut out = [0; MAX_PLAYERS];
        for s in out.iter_mut() {
            *s = draw(&mut self.rng);
        }
        out
    }

    fn chance(&mut self, p: f64) -> bool {
        p > 0.0 && ((self.rng.next_u64() >> 11) as f64) < p * (1u64 << 53) as f64
    }

    /// Antes as played: a tenth to a fifth of the big blind each, sometimes a little more or less.
    fn sample_ante(&mut self) -> i64 {
        if !self.chance(self.ante_share) {
            return 0;
        }
        (self.bb * (5 + self.rng.below(21) as i64) / 100).max(1)
    }

    fn sample_payouts(&mut self) -> Option<[f64; MAX_PLAYERS]> {
        self.chance(self.prize_share).then(|| random_payouts(&mut self.rng, self.n))
    }

    /// Start a hand; what is not given is drawn at random.
    #[allow(clippy::type_complexity)]
    fn deal_table(
        &mut self,
        t: usize,
        stacks: &[i64],
        button: usize,
        deck: Option<&[u8]>,
        ante: Option<i64>,
        payouts: Option<Option<[f64; MAX_PLAYERS]>>,
    ) -> PyResult<()> {
        let ante = ante.unwrap_or_else(|| self.sample_ante());
        let payouts = payouts.unwrap_or_else(|| self.sample_payouts());
        let k = 2 * self.n + 5;
        let shuffled = deal(&mut self.rng, k);
        let cards = deck.unwrap_or(&shuffled[..k]);
        let state = State::with_ante(self.n, self.sb, self.bb, ante, button, stacks, cards)
            .map_err(|e| PyValueError::new_err(format!("table {t}: {e}")))?;
        if t == self.states.len() {
            self.states.push(state);
        } else {
            self.states[t] = state;
        }
        self.history[t] = History::new();
        self.memory[t].start_hand();
        self.payouts[t] = payouts;
        if let Some(p) = &payouts {
            self.shares[t] = prize_share(stacks, stacks, p);
        }
        Ok(())
    }
}

#[pymethods]
impl BatchEnv {
    /// `stack` is the default stack in chips. With `stack_range=(lo, hi)` every new hand draws
    /// stacks log-uniformly in that range instead. `ev_samples > 0` scores hands that end all-in
    /// before the river by their average over runouts (exact with one or two cards to come,
    /// that many random runouts otherwise). `ante_share` and `prize_share` are the shares of hands
    /// dealt with antes and played for prize money.
    #[new]
    #[pyo3(signature = (tables, players, stack=200, sb=1, bb=2, seed=0, stack_range=None, ev_samples=0,
                        ante_share=0.0, prize_share=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tables: usize,
        players: usize,
        stack: i64,
        sb: i64,
        bb: i64,
        seed: u64,
        stack_range: Option<(i64, i64)>,
        ev_samples: usize,
        ante_share: f64,
        prize_share: f64,
    ) -> PyResult<Self> {
        if !(2..=MAX_PLAYERS).contains(&players) {
            return Err(PyValueError::new_err(format!("players must be 2..={MAX_PLAYERS}")));
        }
        let (stack_lo, stack_hi) = stack_range.unwrap_or((stack, stack));
        if stack_lo <= 0 || stack_hi < stack_lo {
            return Err(PyValueError::new_err("stacks must be positive and the range ordered"));
        }
        let mut env = BatchEnv {
            n: players,
            sb,
            bb,
            stack_lo,
            stack_hi,
            ev_samples,
            ante_share,
            prize_share,
            payouts: vec![None; tables],
            shares: vec![[0.0; MAX_PLAYERS]; tables],
            memory: vec![Memory::default(); tables],
            states: Vec::with_capacity(tables),
            history: vec![History::new(); tables],
            finished: vec![false; tables],
            final_payoff: vec![[0.0; MAX_PLAYERS]; tables],
            rng: Rng::new(seed),
        };
        for t in 0..tables {
            let button = env.rng.below(players as u64) as usize;
            let stacks = env.sample_stacks();
            env.deal_table(t, &stacks[..players], button, None, None, None)?;
        }
        Ok(env)
    }

    #[getter]
    fn tables(&self) -> usize {
        self.states.len()
    }
    #[getter]
    fn players(&self) -> usize {
        self.n
    }

    /// Deal a new hand on every table (or those where `mask` is true); the button moves one seat
    /// unless `buttons` is given. `stacks` is int64 (tables, players); omitted means the default
    /// stack or a draw from `stack_range`. `decks` is int64 (tables, 2 * players + 5): hole cards
    /// for seats 0..n, then the board. `antes` is int64 (tables,); `payouts` is float64 (tables, 9),
    /// prizes from first place down (a row of zeros is a cash game). What players have shown is
    /// remembered; see `forget`.
    #[pyo3(signature = (stacks=None, mask=None, decks=None, buttons=None, antes=None, payouts=None))]
    #[allow(clippy::too_many_arguments)]
    fn reset(
        &mut self,
        stacks: Option<PyReadonlyArray2<i64>>,
        mask: Option<PyReadonlyArray1<bool>>,
        decks: Option<PyReadonlyArray2<i64>>,
        buttons: Option<PyReadonlyArray1<i64>>,
        antes: Option<PyReadonlyArray1<i64>>,
        payouts: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<()> {
        let tables = self.states.len();
        let k = 2 * self.n + 5;
        let stacks = stacks.as_ref().map(|a| a.as_array());
        let mask = mask.as_ref().map(|a| a.as_array());
        let decks = decks.as_ref().map(|a| a.as_array());
        let buttons = buttons.as_ref().map(|a| a.as_array());
        let antes = antes.as_ref().map(|a| a.as_array());
        let payouts = payouts.as_ref().map(|a| a.as_array());
        if stacks.is_some_and(|a| a.dim() != (tables, self.n))
            || mask.is_some_and(|m| m.len() != tables)
            || decks.is_some_and(|d| d.dim() != (tables, k))
            || buttons.is_some_and(|b| b.len() != tables)
            || antes.is_some_and(|a| a.len() != tables)
            || payouts.is_some_and(|p| p.dim() != (tables, MAX_PLAYERS))
        {
            return Err(PyValueError::new_err(
                "expected stacks (tables, players), mask (tables,), decks (tables, 2*players+5), buttons (tables,), \
                 antes (tables,), payouts (tables, 9)",
            ));
        }
        for t in 0..tables {
            if mask.is_some_and(|m| !m[t]) {
                continue;
            }
            let mut row = self.sample_stacks();
            if let Some(a) = stacks {
                for j in 0..self.n {
                    row[j] = a[[t, j]];
                }
            }
            let button = match buttons {
                Some(b) if (0..self.n as i64).contains(&b[t]) => b[t] as usize,
                Some(_) => return Err(PyValueError::new_err(format!("table {t}: button out of range"))),
                None => (self.states[t].button + 1) % self.n,
            };
            let deck: Option<Vec<u8>> = decks.map(|d| {
                (0..k).map(|c| if (0..52).contains(&d[[t, c]]) { d[[t, c]] as u8 } else { 255 }).collect()
            });
            let prizes = match payouts {
                Some(p) => {
                    let row: [f64; MAX_PLAYERS] = std::array::from_fn(|k| p[[t, k]]);
                    if row.iter().any(|x| !x.is_finite() || *x < 0.0) || row[self.n..].iter().any(|x| *x > 0.0) {
                        return Err(PyValueError::new_err(format!("table {t}: prizes must be zero or more, one per player")));
                    }
                    // What last place gets, everybody gets.
                    let floor = row[self.n - 1];
                    let sum: f64 = row[..self.n].iter().map(|x| x - floor).sum();
                    Some((sum > 0.0).then(|| std::array::from_fn(|k| if k < self.n { (row[k] - floor) / sum } else { 0.0 })))
                }
                None => None,
            };
            self.deal_table(t, &row[..self.n], button, deck.as_deref(), antes.map(|a| a[t]), prizes)?;
            self.finished[t] = false;
        }
        Ok(())
    }

    /// New players sit down: forget what was seen at every table (or where `mask` is true).
    #[pyo3(signature = (mask=None))]
    fn forget(&mut self, mask: Option<PyReadonlyArray1<bool>>) -> PyResult<()> {
        let mask = mask.as_ref().map(|a| a.as_array());
        if mask.is_some_and(|m| m.len() != self.states.len()) {
            return Err(PyValueError::new_err("mask must have one entry per table"));
        }
        for (t, memory) in self.memory.iter_mut().enumerate() {
            if mask.is_none_or(|m| m[t]) {
                memory.seats = Default::default();
            }
        }
        Ok(())
    }

    /// Apply one action per table. Tables whose hand is over are skipped. Nothing is applied if
    /// any action is illegal. With `auto_reset`, a table deals its next hand as soon as one ends;
    /// the result of the hand that ended is reported once by the next `encode()`.
    #[pyo3(signature = (kind, amount, auto_reset=false))]
    fn step(&mut self, kind: PyReadonlyArray1<i64>, amount: PyReadonlyArray1<i64>, auto_reset: bool) -> PyResult<()> {
        let (kind, amount) = (kind.as_array(), amount.as_array());
        let tables = self.states.len();
        if kind.len() != tables || amount.len() != tables {
            return Err(PyValueError::new_err("kind and amount must have one entry per table"));
        }
        let mut actions = Vec::with_capacity(tables);
        for t in 0..tables {
            let action = match kind[t] {
                0 => Action::Fold,
                1 => Action::CheckCall,
                2 => Action::RaiseTo(amount[t]),
                k => return Err(PyValueError::new_err(format!("table {t}: unknown action kind {k}"))),
            };
            let s = &self.states[t];
            if !s.done {
                let legal = s.legal();
                let ok = match action {
                    Action::Fold => legal.can_fold,
                    Action::CheckCall => true,
                    Action::RaiseTo(to) => legal.can_raise && to >= legal.min_raise_to && to <= legal.max_raise_to,
                };
                if !ok {
                    return Err(PyValueError::new_err(format!("table {t}: illegal action {action:?} ({legal:?})")));
                }
            }
            actions.push(action);
        }
        let bb = self.bb as f32;
        for (t, action) in actions.into_iter().enumerate() {
            if self.states[t].done {
                continue;
            }
            let s = &self.states[t];
            let (seat, street, legal) = (s.to_act, s.street, s.legal());
            let token = match action {
                Action::Fold => Token { seat: seat as u8, kind: 0, ..Token::default() },
                Action::CheckCall => Token {
                    seat: seat as u8,
                    kind: if legal.to_call == 0 { 1 } else { 2 },
                    fraction: 0.0,
                    added_bb: legal.to_call as f32 / bb,
                    all_in: legal.to_call > 0 && legal.to_call == s.stack[seat],
                },
                Action::RaiseTo(to) => {
                    let owed = (s.cur_bet - s.bet[seat]).max(0);
                    Token {
                        seat: seat as u8,
                        kind: 3,
                        fraction: (to - s.cur_bet) as f32 / (s.pot() + owed).max(1) as f32,
                        added_bb: (to - s.bet[seat]) as f32 / bb,
                        all_in: to == legal.max_raise_to,
                    }
                }
            };
            self.history[t].push(street, token);
            self.memory[t].action(&self.states[t], token.kind, token.fraction);
            self.states[t].apply(action).map_err(illegal)?;
            if self.states[t].done {
                let payoff = self.states[t].payoff;
                self.memory[t].finish_hand(&self.states[t]);
                let prizes = self.payouts[t];
                let ev = if let Some(p) = &prizes {
                    prize_payoff(&self.states[t], &self.shares[t], p, &mut self.rng, self.ev_samples)
                } else if self.ev_samples > 0 {
                    self.states[t].expected_payoff_sampled(&mut self.rng, self.ev_samples)
                } else {
                    [0.0; MAX_PLAYERS]
                };
                for j in 0..self.n {
                    let chips = if self.ev_samples > 0 || prizes.is_some() { ev[j] } else { payoff[j] as f64 };
                    self.final_payoff[t][j] = (chips / self.bb as f64) as f32;
                }
                self.finished[t] = true;
                if auto_reset {
                    let stacks = self.sample_stacks();
                    let button = (self.states[t].button + 1) % self.n;
                    self.deal_table(t, &stacks[..self.n], button, None, None, None)?;
                }
            }
        }
        Ok(())
    }

    /// What the player to act sees on every table, ready for a network, plus bookkeeping.
    ///
    /// Seats are relative to the player to act (index 0 is that player, then clockwise).
    /// - `active` (T,) bool: a decision is pending. `seat` (T,): absolute seat to act.
    /// - `hole` (T, 2), `board` (T, 5): cards 0..52, -1 for board cards not dealt.
    /// - `opp_hole` (T, 8, 2): the other seats' cards, for a training-only value estimate.
    /// - `seats` (T, 9, 20) float32: stacks, bets, position, prize share, what the player has shown so far.
    /// - `globals` (T, 34) float32: pot, street, players, ante, prizes.
    /// - `hist_code` (T, 48) uint8, `hist_f` (T, 48, 3) float32: 12 action slots per street;
    ///   code 0 is empty, else 1 + 4 * relative seat + kind (fold, check, call, raise);
    ///   floats are raise size as a pot fraction, chips added, all-in flag.
    /// - `can_fold`, `can_raise`, `to_call`, `cur_bet`, `pot`, `min_raise_to`, `max_raise_to`.
    /// - `finished` (T,) bool and `final_payoff` (T, players) float32 in big blinds: hands that
    ///   ended since the last call (reported once). Where prizes are at stake it is prize money,
    ///   scaled so that winner-takes-all equals chips.
    fn encode<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (tables, n) = (self.states.len(), self.n);
        let bb = self.bb as f32;
        let ln = |chips: i64| (1.0 + chips as f32 / bb).ln() / 5.0;
        let mut active = vec![false; tables];
        let mut seat = vec![0i64; tables];
        let mut hole = vec![-1i64; tables * 2];
        let mut board = vec![-1i64; tables * 5];
        let mut opp_hole = vec![-1i64; tables * OPP * 2];
        let mut seats = vec![0f32; tables * MAX_PLAYERS * SEAT_F];
        let mut globals = vec![0f32; tables * GLOBAL_F];
        let mut hist_code = vec![0u8; tables * HIST];
        let mut hist_f = vec![0f32; tables * HIST * 3];
        let mut can_fold = vec![false; tables];
        let mut can_raise = vec![false; tables];
        let mut to_call = vec![0i64; tables];
        let mut cur_bet = vec![0i64; tables];
        let mut pot = vec![0i64; tables];
        let mut min_to = vec![0i64; tables];
        let mut max_to = vec![0i64; tables];
        let mut payoff = vec![0f32; tables * n];

        for (t, s) in self.states.iter().enumerate() {
            if self.finished[t] {
                payoff[t * n..(t + 1) * n].copy_from_slice(&self.final_payoff[t][..n]);
            }
            if s.done {
                continue;
            }
            let hero = s.to_act;
            let legal = s.legal();
            let pot_now = s.pot();
            active[t] = true;
            seat[t] = hero as i64;
            hole[t * 2] = s.hole[hero][0] as i64;
            hole[t * 2 + 1] = s.hole[hero][1] as i64;
            for k in 0..s.board_len() {
                board[t * 5 + k] = s.board[k] as i64;
            }
            can_fold[t] = legal.can_fold;
            can_raise[t] = legal.can_raise;
            to_call[t] = legal.to_call;
            cur_bet[t] = s.cur_bet;
            pot[t] = pot_now;
            min_to[t] = legal.min_raise_to;
            max_to[t] = legal.max_raise_to;

            let chips = (0..n).map(|j| s.stack[j] + s.total[j]).sum::<i64>() as f32;
            let (sb_seat, bb_seat) = (s.sb_seat(), s.bb_seat());
            let mut live = 0;
            let mut can_act = 0;
            let mut effective = 0;
            for r in 0..n {
                let j = (hero + r) % n;
                if r > 0 {
                    opp_hole[(t * OPP + r - 1) * 2] = s.hole[j][0] as i64;
                    opp_hole[(t * OPP + r - 1) * 2 + 1] = s.hole[j][1] as i64;
                    if !s.folded[j] {
                        effective = effective.max((s.stack[j] + s.bet[j]).min(s.stack[hero] + s.bet[hero]));
                    }
                }
                live += !s.folded[j] as usize;
                can_act += (!s.folded[j] && s.stack[j] > 0) as usize;
                let f = &mut seats[(t * MAX_PLAYERS + r) * SEAT_F..][..SEAT_F];
                f[0] = 1.0;
                f[1] = s.stack[j] as f32 / (100.0 * bb);
                f[2] = ln(s.stack[j]);
                f[3] = ln(s.bet[j]);
                f[4] = ln(s.total[j]);
                f[5] = s.folded[j] as u8 as f32;
                f[6] = (!s.folded[j] && s.stack[j] == 0) as u8 as f32;
                f[7] = ((j + n - s.button) % n) as f32 / 8.0;
                f[8] = (j == s.button) as u8 as f32;
                f[9] = (j == sb_seat) as u8 as f32;
                f[10] = (j == bb_seat) as u8 as f32;
                if self.payouts[t].is_some() {
                    f[11] = self.shares[t][j] as f32 - (s.stack[j] + s.total[j]) as f32 / chips;
                }
                f[12..].copy_from_slice(&self.memory[t].seats[j].view());
            }
            let owed = (s.cur_bet - s.bet[hero]).max(0);
            let g = &mut globals[t * GLOBAL_F..][..GLOBAL_F];
            g[0] = ln(pot_now);
            g[1] = pot_now as f32 / (100.0 * bb);
            g[2] = ln(legal.to_call);
            g[3] = legal.to_call as f32 / (pot_now + legal.to_call).max(1) as f32;
            g[4] = ((legal.min_raise_to - s.cur_bet) as f32 / (pot_now + owed).max(1) as f32).min(8.0) / 4.0;
            g[5] = (s.stack[hero] as f32 / pot_now.max(1) as f32).min(20.0) / 20.0;
            g[6 + s.street] = 1.0;
            g[10 + n - 2] = 1.0;
            g[18] = live as f32 / 9.0;
            g[19] = can_act as f32 / 9.0;
            g[20] = self.history[t].tokens[s.street][..self.history[t].len[s.street]]
                .iter()
                .filter(|k| k.kind == 3)
                .count() as f32
                / 5.0;
            g[21] = ln(effective);
            g[22] = s.ante as f32 / bb;
            g[23] = ln(s.ante * n as i64);
            if let Some(prizes) = &self.payouts[t] {
                g[24] = 1.0;
                for (g, &p) in g[25..].iter_mut().zip(prizes) {
                    *g = p as f32;
                }
            }

            let h = &self.history[t];
            for street in 0..4 {
                for k in 0..h.len[street] {
                    let token = h.tokens[street][k];
                    let slot = t * HIST + street * SLOTS + k;
                    let relative = (token.seat as usize + n - hero) % n;
                    hist_code[slot] = (1 + 4 * relative + token.kind as usize) as u8;
                    hist_f[slot * 3] = token.fraction.min(8.0) / 4.0;
                    hist_f[slot * 3 + 1] = (1.0 + token.added_bb).ln() / 5.0;
                    hist_f[slot * 3 + 2] = token.all_in as u8 as f32;
                }
            }
        }
        let finished = std::mem::replace(&mut self.finished, vec![false; tables]);

        let out = PyDict::new(py);
        out.set_item("active", Array1::from_vec(active).into_pyarray(py))?;
        out.set_item("seat", Array1::from_vec(seat).into_pyarray(py))?;
        out.set_item("hole", Array2::from_shape_vec((tables, 2), hole).expect("shape").into_pyarray(py))?;
        out.set_item("board", Array2::from_shape_vec((tables, 5), board).expect("shape").into_pyarray(py))?;
        out.set_item("opp_hole", Array3::from_shape_vec((tables, OPP, 2), opp_hole).expect("shape").into_pyarray(py))?;
        out.set_item(
            "seats",
            Array3::from_shape_vec((tables, MAX_PLAYERS, SEAT_F), seats).expect("shape").into_pyarray(py),
        )?;
        out.set_item("globals", Array2::from_shape_vec((tables, GLOBAL_F), globals).expect("shape").into_pyarray(py))?;
        out.set_item("hist_code", Array2::from_shape_vec((tables, HIST), hist_code).expect("shape").into_pyarray(py))?;
        out.set_item("hist_f", Array3::from_shape_vec((tables, HIST, 3), hist_f).expect("shape").into_pyarray(py))?;
        out.set_item("can_fold", Array1::from_vec(can_fold).into_pyarray(py))?;
        out.set_item("can_raise", Array1::from_vec(can_raise).into_pyarray(py))?;
        out.set_item("to_call", Array1::from_vec(to_call).into_pyarray(py))?;
        out.set_item("cur_bet", Array1::from_vec(cur_bet).into_pyarray(py))?;
        out.set_item("pot", Array1::from_vec(pot).into_pyarray(py))?;
        out.set_item("min_raise_to", Array1::from_vec(min_to).into_pyarray(py))?;
        out.set_item("max_raise_to", Array1::from_vec(max_to).into_pyarray(py))?;
        out.set_item("finished", Array1::from_vec(finished).into_pyarray(py))?;
        out.set_item("final_payoff", Array2::from_shape_vec((tables, n), payoff).expect("shape").into_pyarray(py))?;
        Ok(out)
    }

    /// Everything about every table as NumPy arrays. Cards are 0..52, -1 where not dealt yet.
    /// Hole cards of all seats are included; hiding them from a policy is the caller's job.
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (tables, n) = (self.states.len(), self.n);
        let mut done = Vec::with_capacity(tables);
        let mut showdown = Vec::with_capacity(tables);
        let mut to_act = Vec::with_capacity(tables);
        let mut street = Vec::with_capacity(tables);
        let mut button = Vec::with_capacity(tables);
        let mut pot = Vec::with_capacity(tables);
        let mut can_fold = Vec::with_capacity(tables);
        let mut to_call = Vec::with_capacity(tables);
        let mut can_raise = Vec::with_capacity(tables);
        let mut min_to = Vec::with_capacity(tables);
        let mut max_to = Vec::with_capacity(tables);
        let mut stack = Vec::with_capacity(tables * n);
        let mut bet = Vec::with_capacity(tables * n);
        let mut total = Vec::with_capacity(tables * n);
        let mut payoff = Vec::with_capacity(tables * n);
        let mut folded = Vec::with_capacity(tables * n);
        let mut hole = Vec::with_capacity(tables * n * 2);
        let mut board = Vec::with_capacity(tables * 5);
        for s in &self.states {
            let legal = s.legal();
            done.push(s.done);
            showdown.push(s.showdown);
            to_act.push(if s.done { -1 } else { s.to_act as i64 });
            street.push(s.street as i64);
            button.push(s.button as i64);
            pot.push(s.pot());
            can_fold.push(legal.can_fold);
            to_call.push(if s.done { 0 } else { legal.to_call });
            can_raise.push(legal.can_raise);
            min_to.push(legal.min_raise_to);
            max_to.push(legal.max_raise_to);
            stack.extend_from_slice(&s.stack[..n]);
            bet.extend_from_slice(&s.bet[..n]);
            total.extend_from_slice(&s.total[..n]);
            payoff.extend_from_slice(&s.payoff[..n]);
            folded.extend_from_slice(&s.folded[..n]);
            for h in &s.hole[..n] {
                hole.push(h[0] as i64);
                hole.push(h[1] as i64);
            }
            let shown = visible_board(s);
            for k in 0..5 {
                board.push(if k < shown { s.board[k] as i64 } else { -1 });
            }
        }
        let out = PyDict::new(py);
        let two = |v: Vec<i64>| Array2::from_shape_vec((tables, n), v).expect("shape").into_pyarray(py);
        out.set_item("done", Array1::from_vec(done).into_pyarray(py))?;
        out.set_item("showdown", Array1::from_vec(showdown).into_pyarray(py))?;
        out.set_item("to_act", Array1::from_vec(to_act).into_pyarray(py))?;
        out.set_item("street", Array1::from_vec(street).into_pyarray(py))?;
        out.set_item("button", Array1::from_vec(button).into_pyarray(py))?;
        out.set_item("pot", Array1::from_vec(pot).into_pyarray(py))?;
        out.set_item("can_fold", Array1::from_vec(can_fold).into_pyarray(py))?;
        out.set_item("to_call", Array1::from_vec(to_call).into_pyarray(py))?;
        out.set_item("can_raise", Array1::from_vec(can_raise).into_pyarray(py))?;
        out.set_item("min_raise_to", Array1::from_vec(min_to).into_pyarray(py))?;
        out.set_item("max_raise_to", Array1::from_vec(max_to).into_pyarray(py))?;
        out.set_item("stack", two(stack))?;
        out.set_item("bet", two(bet))?;
        out.set_item("total", two(total))?;
        out.set_item("payoff", two(payoff))?;
        out.set_item(
            "folded",
            Array2::from_shape_vec((tables, n), folded).expect("shape").into_pyarray(py),
        )?;
        out.set_item(
            "hole",
            Array3::from_shape_vec((tables, n, 2), hole).expect("shape").into_pyarray(py),
        )?;
        out.set_item(
            "board",
            Array2::from_shape_vec((tables, 5), board).expect("shape").into_pyarray(py),
        )?;
        Ok(out)
    }

    /// Payoffs averaged over all runouts for hands that ended all-in before the river
    /// (plain payoffs otherwise). Preflop all-ins enumerate about 1.7M boards each.
    fn expected_payoffs<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        let n = self.n;
        let states = &self.states;
        let flat: Vec<f64> = py.allow_threads(|| {
            states
                .iter()
                .flat_map(|s| {
                    let ev = if s.done { s.expected_payoff() } else { [0.0; MAX_PLAYERS] };
                    ev.into_iter().take(n)
                })
                .collect()
        });
        Array2::from_shape_vec((states.len(), n), flat).expect("shape").into_pyarray(py)
    }
}

/// Each player's expected share of the prizes for the chips they hold (independent chip model).
#[pyfunction]
fn prize_shares(stacks: Vec<i64>, payouts: Vec<f64>) -> PyResult<Vec<f64>> {
    if stacks.is_empty() || stacks.len() > MAX_PLAYERS || payouts.len() > stacks.len() || stacks.iter().any(|&s| s < 0) {
        return Err(PyValueError::new_err("give up to 9 stacks of zero or more, and at most one prize per player"));
    }
    let prizes = std::array::from_fn(|k| payouts.get(k).copied().unwrap_or(0.0));
    Ok(prize_share(&stacks, &stacks, &prizes)[..stacks.len()].to_vec())
}

/// Play random hands on one core; returns (actions taken, seconds).
#[pyfunction]
#[pyo3(signature = (hands, players=2, stack=200, sb=1, bb=2, seed=0))]
fn random_playouts(py: Python<'_>, hands: u64, players: usize, stack: i64, sb: i64, bb: i64, seed: u64) -> PyResult<(u64, f64)> {
    if !(2..=MAX_PLAYERS).contains(&players) || sb <= 0 || bb < sb || stack <= 0 {
        return Err(PyValueError::new_err("invalid table settings"));
    }
    Ok(py.allow_threads(|| {
        let start = std::time::Instant::now();
        let actions = crate::sim::random_playouts(hands, players, sb, bb, stack, seed);
        (actions, start.elapsed().as_secs_f64())
    }))
}

/// Card odds per row: `hole` (n, 2), `board` (n, 5) and `others` (n, 8, 2), int64 with -1 for no card.
/// Returns float32 (n, 13) for the player's own cards (`odds::own`) and (n,) the share of the pot
/// against the other hands listed (`odds::against`).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn card_odds<'py>(
    py: Python<'py>,
    hole: PyReadonlyArray2<i64>,
    board: PyReadonlyArray2<i64>,
    others: Option<numpy::PyReadonlyArray3<i64>>,
) -> PyResult<(Bound<'py, numpy::PyArray2<f32>>, Bound<'py, numpy::PyArray1<f32>>)> {
    use rayon::prelude::*;
    let (hole, board) = (hole.as_array(), board.as_array());
    let others = others.as_ref().map(|o| o.as_array());
    let n = hole.nrows();
    let fits = board.dim() == (n, 5) && hole.ncols() == 2 && others.is_none_or(|o| o.dim().0 == n && o.dim().2 == 2);
    let legal = |c: &i64| (-1..52).contains(c);
    if !fits || !hole.iter().chain(board.iter()).all(legal) || !others.is_none_or(|o| o.iter().all(legal)) {
        return Err(PyValueError::new_err("expected hole (n, 2), board (n, 5) and others (n, k, 2) with cards -1..52"));
    }
    let rows: Vec<([f32; crate::odds::ODDS], f32)> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                if hole[[i, 0]] < 0 {
                    return ([0.0; crate::odds::ODDS], 0.0);
                }
                let mine = [hole[[i, 0]] as u8, hole[[i, 1]] as u8];
                let table: Vec<u8> = board.row(i).iter().filter(|&&c| c >= 0).map(|&c| c as u8).collect();
                // A hand that uses a board card cannot be held.
                if mine[0] == mine[1] || table.iter().any(|c| mine.contains(c)) {
                    return ([0.0; crate::odds::ODDS], 0.0);
                }
                let share = others.map_or(0.0, |o| {
                    let hands: Vec<[u8; 2]> = (0..o.dim().1)
                        .filter(|&k| o[[i, k, 0]] >= 0)
                        .map(|k| [o[[i, k, 0]] as u8, o[[i, k, 1]] as u8])
                        .collect();
                    if hands.is_empty() { 0.0 } else { crate::odds::against(mine, &table, &hands) }
                });
                (crate::odds::own(&[&mine[..], &table].concat()), share)
            })
            .collect()
    });
    let own: Vec<f32> = rows.iter().flat_map(|r| r.0).collect();
    let share: Vec<f32> = rows.iter().map(|r| r.1).collect();
    Ok((Array2::from_shape_vec((n, crate::odds::ODDS), own).expect("shape").into_pyarray(py), share.into_pyarray(py)))
}

#[pymodule]
fn pokerengine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Game>()?;
    m.add_class::<BatchEnv>()?;
    m.add_class::<Solver>()?;
    m.add_class::<LeafNet>()?;
    m.add_class::<Flop>()?;
    m.add_function(wrap_pyfunction!(random_playouts, m)?)?;
    m.add_function(wrap_pyfunction!(prize_shares, m)?)?;
    m.add_function(wrap_pyfunction!(card_odds, m)?)?;
    m.add("MAX_PLAYERS", MAX_PLAYERS)?;
    Ok(())
}
