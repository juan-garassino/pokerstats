use pokerengine::game::{Action::*, Illegal, State, MAX_PLAYERS};
use pokerengine::table::prize_share;
use pokerengine::parse_card;
use pokerengine::sim::{deal, random_action, Rng};

const FILLER: [&str; 6] = ["2c 3d", "4c 5d", "6c 7d", "8c 9d", "2h 3s", "4h 5s"];
const DRY_BOARD: &str = "Td Jh Qs Kc 7h";

fn deck(holes: &[&str], board: &str) -> Vec<u8> {
    holes
        .iter()
        .flat_map(|h| h.split_whitespace())
        .chain(board.split_whitespace())
        .map(|c| parse_card(c).unwrap())
        .collect()
}

fn hand(stacks: &[i64], button: usize) -> State {
    State::new(stacks.len(), 1, 2, button, stacks, &deck(&FILLER[..stacks.len()], DRY_BOARD)).unwrap()
}

fn play(state: &mut State, actions: &[pokerengine::game::Action]) {
    for &a in actions {
        state.apply(a).unwrap();
    }
}

#[test]
fn big_blind_gets_the_option_after_limps() {
    let mut s = hand(&[200; 6], 0);
    assert_eq!((s.sb_seat(), s.bb_seat(), s.to_act), (1, 2, 3));
    play(&mut s, &[CheckCall; 5]);
    assert_eq!((s.street, s.to_act), (0, 2));
    let legal = s.legal();
    assert!(!legal.can_fold && legal.can_raise);
    assert_eq!((legal.to_call, legal.min_raise_to), (0, 4));
    s.apply(CheckCall).unwrap();
    assert_eq!((s.street, s.to_act), (1, 1));
}

#[test]
fn check_does_not_end_the_street_and_check_raise_works() {
    let mut s = hand(&[200; 6], 0);
    play(&mut s, &[CheckCall; 6]);
    s.apply(CheckCall).unwrap();
    assert_eq!((s.street, s.to_act), (1, 2));
    assert_eq!(s.legal().min_raise_to, 2, "minimum opening bet is one big blind");
    play(&mut s, &[RaiseTo(2), Fold, Fold, Fold, Fold]);
    assert_eq!((s.street, s.to_act), (1, 1));
    let legal = s.legal();
    assert!(legal.can_raise);
    assert_eq!((legal.to_call, legal.min_raise_to), (2, 4));
    s.apply(RaiseTo(10)).unwrap();
    assert_eq!(s.to_act, 2);
    assert_eq!((s.legal().to_call, s.legal().min_raise_to), (8, 18));
}

#[test]
fn checked_around_street_needs_every_player() {
    let mut s = hand(&[200; 4], 0);
    play(&mut s, &[CheckCall; 4]);
    assert_eq!(s.street, 1);
    for expected in [1, 2, 3, 0] {
        assert_eq!((s.street, s.to_act), (1, expected));
        s.apply(CheckCall).unwrap();
    }
    assert_eq!(s.street, 2);
}

#[test]
fn heads_up_button_is_small_blind_first_preflop_last_postflop() {
    let mut s = hand(&[200, 200], 0);
    assert_eq!((s.bet[0], s.bet[1], s.to_act), (1, 2, 0));
    s.apply(CheckCall).unwrap();
    assert_eq!((s.street, s.to_act), (0, 1), "big blind still has the option");
    s.apply(CheckCall).unwrap();
    assert_eq!((s.street, s.to_act), (1, 1));
    s.apply(CheckCall).unwrap();
    assert_eq!((s.street, s.to_act), (1, 0));
    s.apply(CheckCall).unwrap();
    assert_eq!(s.street, 2);
}

#[test]
fn minimum_raise_is_the_last_raise_size() {
    let mut s = hand(&[1000, 1000], 0);
    assert_eq!(s.legal().min_raise_to, 4);
    play(&mut s, &[CheckCall, CheckCall, RaiseTo(10), RaiseTo(30)]);
    let legal = s.legal();
    assert_eq!((legal.to_call, legal.min_raise_to, legal.max_raise_to), (20, 50, 998));
    assert_eq!(s.apply(RaiseTo(49)), Err(Illegal::RaiseOutOfRange { min: 50, max: 998 }));
    assert_eq!(s.apply(RaiseTo(999)), Err(Illegal::RaiseOutOfRange { min: 50, max: 998 }));
    s.apply(RaiseTo(50)).unwrap();
    assert_eq!(s.legal().min_raise_to, 70);
}

#[test]
fn short_all_in_does_not_reopen_raising() {
    // Postflop order is seat 1, 2, 0. Seat 2 has 150 behind on the flop.
    let mut s = hand(&[1000, 1000, 152], 0);
    play(&mut s, &[CheckCall, CheckCall, CheckCall]);
    play(&mut s, &[RaiseTo(100), RaiseTo(150), CheckCall]);
    assert_eq!(s.to_act, 1);
    let legal = s.legal();
    assert!(!legal.can_raise && legal.can_fold);
    assert_eq!(legal.to_call, 50);
    assert_eq!(s.apply(RaiseTo(400)), Err(Illegal::RaiseNotAllowed));
    s.apply(CheckCall).unwrap();
    assert_eq!(s.street, 2);
}

#[test]
fn player_who_has_not_acted_may_raise_over_a_short_all_in() {
    let mut s = hand(&[1000, 1000, 152], 0);
    play(&mut s, &[CheckCall, CheckCall, CheckCall]);
    play(&mut s, &[RaiseTo(100), RaiseTo(150)]);
    let legal = s.legal();
    assert_eq!(s.to_act, 0);
    assert!(legal.can_raise);
    assert_eq!(legal.min_raise_to, 250);
}

#[test]
fn short_all_ins_adding_up_to_a_full_raise_reopen_raising() {
    // Postflop order is seat 1, 2, 3, 0.
    let mut s = hand(&[1000, 1000, 152, 202], 0);
    play(&mut s, &[CheckCall, CheckCall, CheckCall, CheckCall]);
    play(&mut s, &[RaiseTo(100), RaiseTo(150), RaiseTo(200), CheckCall]);
    assert_eq!(s.to_act, 1);
    let legal = s.legal();
    assert!(legal.can_raise);
    assert_eq!((legal.to_call, legal.min_raise_to), (100, 300));
}

#[test]
fn no_raising_when_everyone_else_is_all_in() {
    let mut s = hand(&[1000, 50], 0);
    play(&mut s, &[RaiseTo(10), RaiseTo(50)]);
    let legal = s.legal();
    assert!(!legal.can_raise && legal.can_fold);
    assert_eq!(legal.to_call, 40);
}

#[test]
fn no_raising_when_no_opponent_can_put_in_more() {
    // Seat 0 shoves 229; the big blind (79) is still to act but is already covered.
    let mut s = hand(&[229, 286, 79], 0);
    s.apply(RaiseTo(229)).unwrap();
    assert_eq!(s.to_act, 1);
    let legal = s.legal();
    assert!(!legal.can_raise && legal.can_fold);
    assert_eq!(legal.to_call, 228);
}

#[test]
fn side_pots_and_uncalled_chips() {
    // Seat 1 (50) holds aces, seat 2 (100) kings, seat 0 (200) queens.
    let cards = deck(&["Qc Qd", "Ac Ad", "Kc Kd"], "2c 7d 9h Js 3c");
    let mut s = State::new(3, 1, 2, 0, &[200, 50, 100], &cards).unwrap();
    play(&mut s, &[RaiseTo(200), CheckCall, CheckCall]);
    assert!(s.done && s.showdown);
    assert_eq!(s.runout_from, Some(0));
    assert_eq!(s.payoff[..3], [-100, 100, 0]);
    assert_eq!(s.stack[..3], [100, 150, 100]);
}

#[test]
fn uncalled_part_of_a_bet_is_returned_at_once() {
    let cards = deck(&["Ac Ad", "2c 3d"], DRY_BOARD);
    let mut s = State::new(2, 1, 2, 0, &[200, 50], &cards).unwrap();
    play(&mut s, &[RaiseTo(200), CheckCall]);
    assert!(s.done);
    assert_eq!(s.pot(), 100);
    assert_eq!(s.total[..2], [50, 50]);
    assert_eq!(s.payoff[..2], [50, -50]);
    assert_eq!(s.stack[..2], [250, 0]);
}

#[test]
fn split_pot_odd_chip_goes_left_of_the_button() {
    let cards = deck(&["2c 3c", "4c 5c", "6c 7c"], "As Ks Qs Js Ts");
    let mut s = State::new(3, 1, 2, 0, &[200; 3], &cards).unwrap();
    play(&mut s, &[CheckCall, Fold, CheckCall]);
    assert_eq!((s.street, s.to_act), (1, 2));
    play(&mut s, &[CheckCall; 6]);
    assert!(s.done && s.showdown);
    assert_eq!(s.payoff[..3], [0, -1, 1]);
}

#[test]
fn short_big_blind_still_costs_a_full_big_blind_to_call() {
    let mut s = hand(&[100, 100, 1], 0);
    assert_eq!(s.to_act, 0);
    assert_eq!((s.legal().to_call, s.legal().min_raise_to), (2, 4));
    play(&mut s, &[CheckCall, CheckCall]);
    assert_eq!((s.street, s.pot()), (1, 5));

    let mut s = hand(&[100, 100, 1], 0);
    play(&mut s, &[CheckCall, Fold]);
    assert!(s.done && s.showdown);
    assert_eq!((s.total[0], s.pot()), (1, 3));
}

#[test]
fn illegal_actions_are_rejected() {
    let mut s = hand(&[200, 200], 0);
    play(&mut s, &[CheckCall]);
    assert_eq!(s.apply(Fold), Err(Illegal::NothingToFold));
    assert_eq!(s.apply(RaiseTo(3)), Err(Illegal::RaiseOutOfRange { min: 4, max: 200 }));
    assert_eq!(s.apply(RaiseTo(201)), Err(Illegal::RaiseOutOfRange { min: 4, max: 200 }));
    play(&mut s, &[RaiseTo(200), Fold]);
    assert!(s.done && !s.showdown);
    assert_eq!(s.payoff[..2], [-2, 2]);
    assert_eq!(s.apply(CheckCall), Err(Illegal::HandOver));
}

#[test]
fn there_is_no_cap_on_the_number_of_raises() {
    let mut s = hand(&[10_000, 10_000], 0);
    for _ in 0..60 {
        let to = s.legal().min_raise_to;
        s.apply(RaiseTo(to)).unwrap();
    }
    assert_eq!(s.street, 0);
    assert_eq!(s.cur_bet, 2 + 60 * 2);
}

#[test]
fn all_in_expected_payoff_matches_known_equity() {
    let cards = deck(&["As Ah", "Ks Kh"], "2c 7d 9h Js 3c");
    let mut s = State::new(2, 1, 2, 0, &[100, 100], &cards).unwrap();
    play(&mut s, &[RaiseTo(100), CheckCall]);
    let ev = s.expected_payoff();
    // Aces beat kings about 81.7% and lose about 17.8% of the time.
    assert!((62.0..66.0).contains(&ev[0]), "{ev:?}");
    assert!((ev[0] + ev[1]).abs() < 1e-9);
}

#[test]
fn random_hands_conserve_chips_and_stay_consistent() {
    let mut rng = Rng::new(2024);
    for h in 0..300_000u64 {
        let n = rng.range(2, MAX_PLAYERS as i64) as usize;
        let bb = rng.range(1, 3);
        let sb = rng.range(1, bb);
        let stacks: Vec<i64> = (0..n)
            .map(|_| if rng.below(4) == 0 { rng.range(1, 6) } else { rng.range(1, 300) })
            .collect();
        let cards = deal(&mut rng, 2 * n + 5);
        let mut s = State::new(n, sb, bb, (h % n as u64) as usize, &stacks, &cards[..2 * n + 5]).unwrap();
        let chips: i64 = stacks.iter().sum();
        let mut actions = 0;
        while !s.done {
            let legal = s.legal();
            assert!(!s.folded[s.to_act] && s.stack[s.to_act] > 0);
            assert!(legal.to_call >= 0 && legal.to_call <= s.stack[s.to_act]);
            if legal.can_raise {
                assert!(legal.min_raise_to <= legal.max_raise_to);
                assert!(legal.min_raise_to > s.cur_bet);
            }
            s.apply(random_action(&s, &mut rng)).unwrap();
            assert!(s.stack[..n].iter().all(|&x| x >= 0));
            assert_eq!(s.stack[..n].iter().sum::<i64>() + if s.done { 0 } else { s.pot() }, chips);
            actions += 1;
            assert!(actions < 2000, "hand did not end");
        }
        assert_eq!(s.payoff[..n].iter().sum::<i64>(), 0);
        for j in 0..n {
            assert_eq!(s.stack[j], stacks[j] + s.payoff[j]);
        }
        if h % 50 == 0 && s.runout_from != Some(0) {
            let ev = s.expected_payoff();
            assert!(ev[..n].iter().sum::<f64>().abs() < 1e-6);
        }
    }
}

#[test]
fn antes_go_in_the_pot_but_not_towards_the_call() {
    let deck: Vec<u8> = (0..11).collect();
    let s = State::with_ante(3, 1, 2, 1, 0, &[100, 100, 100], &deck).unwrap();
    assert_eq!((s.pot(), s.cur_bet, s.legal().to_call, s.legal().min_raise_to), (6, 2, 2, 4));
    assert_eq!(&s.total[..3], &[1, 2, 3]);
    // Everybody all-in on the ante alone: straight to showdown, chips conserved.
    let s = State::with_ante(3, 1, 2, 5, 0, &[3, 5, 5], &deck).unwrap();
    assert!(s.done && s.showdown);
    assert_eq!(s.payoff.iter().sum::<i64>(), 0);
}

#[test]
fn prize_money_matches_hand_worked_cases() {
    let prizes = |p: &[f64]| std::array::from_fn(|k| p.get(k).copied().unwrap_or(0.0));
    // Winner takes all: the share of the prize is the share of the chips.
    let w = prize_share(&[50, 30, 20], &[50, 30, 20], &prizes(&[1.0]));
    assert!((w[0] - 0.5).abs() < 1e-12 && (w[2] - 0.2).abs() < 1e-12);
    // 50/30/20 chips for 70/30: second place for A is 0.3*50/70 + 0.2*50/80.
    let w = prize_share(&[50, 30, 20], &[50, 30, 20], &prizes(&[0.7, 0.3]));
    assert!((w[0] - (0.5 * 0.7 + 0.3 * (0.3 * 50.0 / 70.0 + 0.2 * 50.0 / 80.0))).abs() < 1e-12);
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    // Two players out in the same hand: the one who had more chips finishes higher.
    let w = prize_share(&[100, 0, 0], &[50, 20, 30], &prizes(&[0.6, 0.3, 0.1]));
    assert_eq!((w[0], w[1], w[2]), (0.6, 0.1, 0.3));
    let w = prize_share(&[100, 0, 0], &[50, 25, 25], &prizes(&[0.6, 0.3, 0.1]));
    assert!((w[1] - 0.2).abs() < 1e-12 && (w[2] - 0.2).abs() < 1e-12);
}
