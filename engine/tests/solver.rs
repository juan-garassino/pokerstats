//! Solver checks: a river spot with a known exact answer, brute-force payoffs, and convergence.

use std::sync::Arc;

use pokerengine::eval::evaluate;
use pokerengine::flop::{Flop, LeafNet, INPUTS};
use pokerengine::game::{Action, State};
use pokerengine::parse_card;
use pokerengine::sim::{deal, Rng};
use pokerengine::solve::{combo_index, Menu, Solver, Step, COMBOS};

fn cards(s: &str) -> Vec<u8> {
    s.split_whitespace().map(|c| parse_card(c).unwrap()).collect()
}

/// Heads-up hand checked down to `street`, 50 chips in from each side, `behind` left.
/// Seat 0 has the button, so seat 1 acts first.
fn spot(board: &str, street: usize, behind: i64) -> State {
    let board = cards(board);
    let mut deck: Vec<u8> = (0..52).filter(|c| !board.contains(c)).take(4).collect();
    deck.extend(&board);
    for c in (0..52).rev() {
        if deck.len() < 9 && !deck.contains(&c) {
            deck.push(c);
        }
    }
    let mut s = State::new(2, 1, 2, 0, &[50 + behind; 2], &deck).unwrap();
    s.apply(Action::RaiseTo(50)).unwrap();
    s.apply(Action::CheckCall).unwrap();
    while s.street < street {
        s.apply(Action::CheckCall).unwrap();
    }
    s
}

fn range(hands: &[&str]) -> Vec<f32> {
    let mut r = vec![0.0; COMBOS];
    for h in hands {
        let c = cards(h);
        r[combo_index(c[0], c[1])] = 1.0;
    }
    r
}

fn menu(sizes: &[f64]) -> Menu {
    Menu {
        bets: sizes.to_vec(),
        raises: sizes.to_vec(),
        later_bets: vec![0.75],
        later_raises: vec![],
        max_raises: 2,
        max_all_in: 3.0,
    }
}

/// The nuts or nothing against a hand that only beats a bluff, with one pot-sized all-in bet.
/// Exact answer: always bet the nuts, bluff half the time, get called half the time.
#[test]
fn river_bluffing_matches_the_exact_solution() {
    let s = spot("Ah Kd 8c 5s 2h", 3, 100);
    let nuts = ["As Ac", "4c 3c"]; // set of aces loses to the wheel, both beat kings
    let air = ["7d 6d", "7h 6h"];
    let bettor = range(&[nuts[0], nuts[1], air[0], air[1]]);
    let catcher = range(&["Qc Kc", "Ks Qs"]);
    let mut solver = Solver::new(&s, [&catcher, &bettor], &menu(&[]), &[], None).unwrap();
    solver.run(3000);

    let index = |h: &str| combo_index(cards(h)[0], cards(h)[1]);
    let (seat, actions, p) = solver.strategy(&[]).unwrap();
    assert_eq!((seat, &actions[..]), (1, &[Action::CheckCall, Action::RaiseTo(100)][..]));
    let bet = |h: &str| p[COMBOS + index(h)];
    assert!(bet(nuts[0]) > 0.98 && bet(nuts[1]) > 0.98, "{} {}", bet(nuts[0]), bet(nuts[1]));
    let bluffs = (bet(air[0]) + bet(air[1])) / 2.0;
    assert!((bluffs - 0.5).abs() < 0.02, "bluffs {bluffs}");

    let (seat, actions, p) = solver.strategy(&[Action::RaiseTo(100)]).unwrap();
    assert_eq!((seat, &actions[..]), (0, &[Action::Fold, Action::CheckCall][..]));
    let call = (p[COMBOS + index("Qc Kc")] + p[COMBOS + index("Ks Qs")]) / 2.0;
    assert!((call - 0.5).abs() < 0.02, "calls {call}");
    // The catcher is indifferent, a value bet gains 50 chips and a bluff costs nothing.
    let worth = solver.action_values(&[Step::Act(Action::RaiseTo(100))]).unwrap();
    let k = index("Qc Kc");
    assert!((worth[k] + 50.0).abs() < 0.1 && (worth[COMBOS + k] + 50.0).abs() < 3.0, "{} {}", worth[k], worth[COMBOS + k]);
    let worth = solver.action_values(&[]).unwrap();
    let gain = |h: &str| worth[COMBOS + index(h)] - worth[index(h)];
    assert!((gain(nuts[0]) - 50.0).abs() < 3.0 && gain(air[0]).abs() < 3.0, "{} {}", gain(nuts[0]), gain(air[0]));
    // Bettor wins the 100 pot 3/4 of the time and the catcher 1/4: +25 against -25 from 50 each.
    assert!((solver.value() + 25.0).abs() < 0.5, "value {}", solver.value());
    assert!(solver.exploitability() < 0.5, "exploitability {}", solver.exploitability());
}

/// With no chips left to bet, the value must equal plain card odds counted by brute force.
#[test]
fn checked_down_value_matches_brute_force() {
    let mut rng = Rng::new(3);
    for board_len in [4usize, 5] {
        let s = spot("Th 9d 4c 4s 2h", board_len - 2, 1);
        let board = &s.board[..board_len];
        let mut ranges = [vec![0f32; COMBOS], vec![0f32; COMBOS]];
        for r in ranges.iter_mut() {
            for _ in 0..40 {
                let d = deal(&mut rng, 2);
                r[combo_index(d[0], d[1])] = 0.1 + rng.below(100) as f32;
            }
        }
        let mut solver = Solver::new(&s, [&ranges[0], &ranges[1]], &menu(&[]), &[], None).unwrap();
        solver.run(200);

        let (mut won, mut weight) = (0f64, 0f64);
        for a in 1..52u8 {
            for b in 0..a {
                for c in 1..52u8 {
                    for d in 0..c {
                        let w = (ranges[0][combo_index(a, b)] * ranges[1][combo_index(c, d)]) as f64;
                        let mut used = vec![a, b, c, d];
                        used.extend(board);
                        used.sort_unstable();
                        used.dedup();
                        if w == 0.0 || used.len() != 4 + board_len {
                            continue;
                        }
                        let rivers: Vec<u8> = if board_len == 5 {
                            vec![board[4]]
                        } else {
                            (0..52).filter(|r| !used.contains(r)).collect()
                        };
                        let mut sum = 0i64;
                        for &r in &rivers {
                            let score = |x, y| evaluate(&[x, y, board[0], board[1], board[2], board[3], r]);
                            sum += (score(a, b) as i64 - score(c, d) as i64).signum();
                        }
                        won += w * 50.0 * sum as f64 / rivers.len() as f64;
                        weight += w;
                    }
                }
            }
        }
        // One chip behind can move the value by at most one chip.
        assert!((solver.value() - won / weight).abs() <= 1.0, "{} vs {}", solver.value(), won / weight);
    }
}

#[test]
fn full_ranges_converge_on_river_and_turn() {
    let all = vec![1f32; COMBOS];
    for (street, rounds) in [(3, 200), (2, 100)] {
        let s = spot("Qs 9h 6d 3c Jh", street, 200);
        let mut solver = Solver::new(&s, [&all, &all], &menu(&[0.5, 1.0]), &[], None).unwrap();
        solver.run(10);
        let early = solver.exploitability();
        solver.run(rounds - 10);
        let late = solver.exploitability();
        assert!(late < early && late > -0.01, "street {street}: {early} then {late}");
        assert!(late < 1.0, "street {street}: still loses {late} chips of a 100 pot");
    }
}

#[test]
fn odd_sizes_already_played_are_in_the_tree() {
    let all = vec![1f32; COMBOS];
    let s = spot("Qs 9h 6d 3c Jh", 3, 200);
    let path = [Action::RaiseTo(37), Action::RaiseTo(111)];
    let mut solver = Solver::new(&s, [&all, &all], &menu(&[0.5]), &path, None).unwrap();
    solver.run(5);
    let (seat, actions, p) = solver.strategy(&path).unwrap();
    assert_eq!(seat, 1);
    let aces = combo_index(parse_card("Ac").unwrap(), parse_card("Ad").unwrap());
    let total: f32 = (0..actions.len()).map(|a| p[a * COMBOS + aces]).sum();
    assert!((total - 1.0).abs() < 1e-4);
    assert!(solver.strategy(&[Action::RaiseTo(38)]).is_none());
}

/// A leaf network with all weights zero says every hand is worth its all-in odds.
fn plain_leaf() -> Option<Arc<LeafNet>> {
    let layer = |i: usize, o: usize| (vec![0f32; i * o], vec![0f32; o]);
    Some(Arc::new(LeafNet::new(8, [layer(INPUTS, 8), layer(8, 8), layer(8, 1)]).unwrap()))
}

#[test]
fn flop_odds_match_brute_force() {
    let board = cards("Th 9d 4c");
    let flop = Flop::new(&board);
    let live: Vec<u8> = (0..52).filter(|c| !board.contains(c)).collect();
    let mut hands = Vec::new();
    for hi in 1..live.len() {
        for lo in 0..hi {
            hands.push([live[lo], live[hi]]);
        }
    }
    let mut rng = Rng::new(5);
    for _ in 0..30 {
        let (a, b) = (rng.below(1176) as usize, rng.below(1176) as usize);
        let mut used = [hands[a], hands[b]].concat();
        used.sort_unstable();
        used.dedup();
        let mut net = 0i64;
        if used.len() == 4 {
            for t in live.iter().filter(|c| !used.contains(c)) {
                for r in live.iter().filter(|c| *c < t && !used.contains(c)) {
                    let score = |h: [u8; 2]| evaluate(&[h[0], h[1], board[0], board[1], board[2], *t, *r]) as i64;
                    net += (score(hands[a]) - score(hands[b])).signum();
                }
            }
        }
        assert!((flop.equity[a * flop.n + b] - net as f32 / 990.0).abs() < 1e-5);
    }
}

#[test]
fn flop_search_converges_and_values_hands_by_odds_without_a_trained_leaf() {
    let all = vec![1f32; COMBOS];
    let s = spot("Qs 9h 6d 3c Jh", 1, 200);
    assert!(Solver::new(&s, [&all, &all], &menu(&[0.5]), &[], None).is_err());
    let mut solver = Solver::new(&s, [&all, &all], &menu(&[0.5, 1.0]), &[], plain_leaf()).unwrap();
    solver.run(10);
    let early = solver.exploitability();
    solver.run(90);
    let late = solver.exploitability();
    assert!(late < early && late > -0.05 && late < 1.0, "{early} then {late} chips of a 100 pot");
    // A set of queens is worth far more than seven-deuce, and what one seat wins the other loses.
    let (a, b) = (solver.values(0), solver.values(1));
    let index = |h: &str| combo_index(cards(h)[0], cards(h)[1]);
    assert!(a[index("Qc Qd")] > 40.0 && a[index("7c 2h")] < -10.0);
    assert!((a.iter().sum::<f32>() + b.iter().sum::<f32>()).abs() / 1176.0 < 0.5);
}

/// Three-handed, the small blind folds: the same pot and stacks as heads-up must give the same play,
/// and each player's result is better by half of what the folded player left.
#[test]
fn chips_from_a_folded_player_change_the_result_but_not_the_play() {
    let two = spot("Ah Kd 8c 5s 2h", 3, 100);
    let board = cards("Ah Kd 8c 5s 2h");
    let mut deck: Vec<u8> = (0..52).filter(|c| !board.contains(c)).take(6).collect();
    deck.extend(&board);
    let mut three = State::new(3, 10, 20, 0, &[145; 3], &deck).unwrap();
    for a in [Action::RaiseTo(45), Action::Fold, Action::CheckCall] {
        three.apply(a).unwrap();
    }
    while three.street < 3 {
        three.apply(Action::CheckCall).unwrap();
    }
    assert_eq!((two.pot(), three.pot(), three.to_act), (100, 100, 2));
    let bettor = range(&["As Ac", "4c 3c", "7d 6d", "7h 6h"]);
    let catcher = range(&["Qc Kc", "Ks Qs"]);
    let solve = |s: &State| {
        let mut solver = Solver::new(s, [&catcher, &bettor], &menu(&[0.5]), &[], None).unwrap();
        solver.run(300);
        solver
    };
    let (a, b) = (solve(&two), solve(&three));
    let ((_, _, p), (seat, _, q)) = (a.strategy(&[]).unwrap(), b.strategy(&[]).unwrap());
    assert_eq!(seat, 2);
    assert!(p.iter().zip(&q).all(|(x, y)| (x - y).abs() < 1e-4));
    assert!((b.value() - a.value() - 5.0).abs() < 1e-3, "{} against {}", b.value(), a.value());
}

/// With slips, a bet that balanced play never makes still gets a sensible answer.
#[test]
fn slips_prepare_for_bets_that_should_not_come() {
    // The player out of position only has kings: betting them is pointless, but if it happens
    // the other player must call with aces and fold queens-high.
    let s = spot("Ah Kd 8c 5s 2h", 3, 100);
    let (kings, aces, air) = ("Qc Kc", "As Qs", "7d 6d");
    let answer = |slip: f32| {
        let mut solver = Solver::new(&s, [&range(&[aces, air]), &range(&[kings])], &menu(&[]), &[], None).unwrap();
        solver.slip = slip;
        solver.run(200);
        let (_, actions, p) = solver.strategy(&[Action::RaiseTo(100)]).unwrap();
        assert_eq!(&actions[..], &[Action::Fold, Action::CheckCall][..]);
        let call = |h: &str| p[COMBOS + combo_index(cards(h)[0], cards(h)[1])];
        (call(aces), call(air), solver.exploitability())
    };
    let (with_aces, with_air, leak) = answer(0.05);
    assert!(with_aces > 0.99 && with_air < 0.01, "{with_aces} {with_air}");
    assert!(leak < 3.0, "{leak}");
}
