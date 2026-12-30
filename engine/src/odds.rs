//! What a player at the table would know about their cards: how good the hand is now, how often it
//! ends up best, what it is called, and how many cards improve it.

use crate::eval::{category, evaluate, HIGH_CARD, STRAIGHT};
use crate::sim::Rng;

pub const ODDS: usize = 13;
const DEALS: usize = 128;

fn seed(cards: &[u8]) -> u64 {
    // The same cards always give the same estimate.
    cards.iter().fold(0x9E37_79B9u64, |h, &c| (h ^ (c as u64 + 1)).wrapping_mul(0x0100_0000_01B3))
}

/// Move `n` random cards of `deck` to its front.
fn draw(deck: &mut [u8], n: usize, rng: &mut Rng) {
    for k in 0..n {
        let j = k + (rng.next_u64() % (deck.len() - k) as u64) as usize;
        deck.swap(k, j);
    }
}

fn beats(a: u32, b: u32) -> f32 {
    if a > b { 1.0 } else if a == b { 0.5 } else { 0.0 }
}

fn rest(known: &[u8]) -> Vec<u8> {
    (0..52).filter(|c| !known.contains(c)).collect()
}

/// `known` is our two cards and the board so far (0, 3, 4 or 5 cards). Returns
/// `[after the flop, hands beaten now, chance to end up best, hand name one-hot (9), cards that make a straight or better / 20]`,
/// against one opponent who could hold anything.
pub fn own(known: &[u8]) -> [f32; ODDS] {
    let mut out = [0f32; ODDS];
    let mut deck = rest(known);
    let mut cards = [0u8; 7];
    cards[..known.len()].copy_from_slice(known);
    let board = known.len() - 2;
    if board > 0 {
        let now = evaluate(known);
        out[0] = 1.0;
        out[3 + category(now) as usize] = 1.0;
        let mut theirs = cards;
        let (mut won, mut count) = (0f32, 0f32);
        for hi in 1..deck.len() {
            for lo in 0..hi {
                theirs[0] = deck[lo];
                theirs[1] = deck[hi];
                won += beats(now, evaluate(&theirs[..known.len()]));
                count += 1.0;
            }
        }
        out[1] = won / count;
        if board < 5 && category(now) < STRAIGHT {
            let better = deck.iter().filter(|&&c| {
                cards[known.len()] = c;
                category(evaluate(&cards[..known.len() + 1])) >= STRAIGHT
            });
            out[12] = better.count() as f32 / 20.0;
        }
    }
    out[2] = if board == 5 {
        out[1]
    } else {
        let mut rng = Rng::new(seed(known));
        let mut won = 0f32;
        for _ in 0..DEALS {
            draw(&mut deck, 2 + 5 - board, &mut rng);
            cards[known.len()..].copy_from_slice(&deck[2..2 + 5 - board]);
            let mine = evaluate(&cards);
            let mut theirs = cards;
            theirs[..2].copy_from_slice(&deck[..2]);
            won += beats(mine, evaluate(&theirs));
        }
        won / DEALS as f32
    };
    out
}

/// Our share of the pot if all hands still in were shown down, over random cards to come.
/// For the training-only value estimate, which sees every hand.
pub fn against(mine: [u8; 2], board: &[u8], others: &[[u8; 2]]) -> f32 {
    if others.is_empty() {
        return 1.0;
    }
    let mut known = vec![mine[0], mine[1]];
    known.extend_from_slice(board);
    known.extend(others.iter().flatten());
    let mut deck = rest(&known);
    let missing = 5 - board.len();
    let mut cards = [0u8; 7];
    cards[2..2 + board.len()].copy_from_slice(board);
    let mut rng = Rng::new(seed(&known));
    let (mut share, mut deals) = (0f32, 0f32);
    let mut show = |next: &[u8]| {
        cards[2 + board.len()..].copy_from_slice(next);
        let mut score = |h: &[u8; 2]| {
            cards[..2].copy_from_slice(h);
            evaluate(&cards)
        };
        let own = score(&mine);
        let (mut best, mut ties) = (HIGH_CARD, 1);
        for h in others {
            let s = score(h);
            best = best.max(s);
            ties += (s == own) as u32;
        }
        share += if own >= best { 1.0 / ties as f32 } else { 0.0 };
        deals += 1.0;
    };
    match missing {
        0 => show(&[]),
        1 => deck.iter().for_each(|&c| show(&[c])),
        _ => {
            for _ in 0..DEALS {
                draw(&mut deck, missing, &mut rng);
                show(&deck[..missing]);
            }
        }
    }
    share / deals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_card;

    fn cards(s: &str) -> Vec<u8> {
        s.split_whitespace().map(|c| parse_card(c).unwrap()).collect()
    }

    #[test]
    fn known_odds() {
        let aces = own(&cards("As Ah"));
        assert!((aces[2] - 0.85).abs() < 0.08, "{}", aces[2]);
        assert_eq!(aces[0], 0.0);
        let nuts = own(&cards("As Ks Qs Js Ts 2h 3d"));
        assert_eq!((nuts[1], nuts[2], nuts[3 + 8]), (1.0, 1.0, 1.0));
        // Nine spades make the flush; an open-ended straight draw has eight cards.
        assert!((own(&cards("As 7s Ks 4s 2d"))[12] - 9.0 / 20.0).abs() < 1e-6);
        assert!((own(&cards("9c 8d 7h 6s 2d"))[12] - 8.0 / 20.0).abs() < 1e-6);
    }

    #[test]
    fn known_shares_of_the_pot() {
        let h = |s: &str| [cards(s)[0], cards(s)[1]];
        // Two outs of 44 with one card to come.
        let share = against(h("Kc Kd"), &cards("As 7h 5d 2c"), &[h("Ah Qd")]);
        assert!((share - 2.0 / 44.0).abs() < 1e-6, "{share}");
        assert_eq!(against(h("Ac Kd"), &cards("As 7h 5d 2c Js"), &[h("Ah Kc")]), 0.5);
        let three = against(h("As Ah"), &[], &[h("Kc Kd"), h("7h 2d")]);
        assert!((three - 0.70).abs() < 0.12, "{three}");
    }
}
