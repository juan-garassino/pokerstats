//! Hand evaluator for 5 to 7 cards. Higher score is a better hand.
//!
//! Cards are 0..52 with rank = card / 4 (0 = deuce, 12 = ace) and
//! suit = card % 4 (c, d, h, s), matching the Python `"23456789TJQKA"` x `"cdhs"` order.

pub const HIGH_CARD: u32 = 0;
pub const PAIR: u32 = 1;
pub const TWO_PAIR: u32 = 2;
pub const TRIPS: u32 = 3;
pub const STRAIGHT: u32 = 4;
pub const FLUSH: u32 = 5;
pub const FULL_HOUSE: u32 = 6;
pub const QUADS: u32 = 7;
pub const STRAIGHT_FLUSH: u32 = 8;

#[inline]
pub fn category(score: u32) -> u32 {
    score >> 20
}

#[inline]
fn straight_high(mask: u16) -> Option<u32> {
    let mut high = 12u32;
    while high >= 4 {
        if (mask >> (high - 4)) & 0x1F == 0x1F {
            return Some(high);
        }
        high -= 1;
    }
    // Wheel: A-2-3-4-5 plays as a five-high straight.
    if mask & 0x100F == 0x100F {
        Some(3)
    } else {
        None
    }
}

/// Pack the `n` highest ranks of `mask` into 4-bit slots, the first at `shift`.
#[inline]
fn pack_top(mut mask: u16, n: u32, shift: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..n {
        if mask == 0 {
            break;
        }
        let high = 15 - mask.leading_zeros();
        out |= high << (shift - 4 * i);
        mask &= !(1u16 << high);
    }
    out
}

pub fn evaluate(cards: &[u8]) -> u32 {
    let mut suits = [0u16; 4];
    let mut count = [0u8; 13];
    for &c in cards {
        let rank = (c >> 2) as usize;
        suits[(c & 3) as usize] |= 1 << rank;
        count[rank] += 1;
    }
    let ranks = suits[0] | suits[1] | suits[2] | suits[3];

    // With at most 7 cards a flush rules out quads and full houses.
    for s in suits {
        if s.count_ones() >= 5 {
            if let Some(high) = straight_high(s) {
                return STRAIGHT_FLUSH << 20 | high << 16;
            }
            return FLUSH << 20 | pack_top(s, 5, 16);
        }
    }

    let mut quad = None;
    let mut trips = [0u32; 2];
    let mut n_trips = 0;
    let mut pairs = [0u32; 3];
    let mut n_pairs = 0;
    for rank in (0..13u32).rev() {
        match count[rank as usize] {
            4 => quad = Some(rank),
            3 => {
                trips[n_trips] = rank;
                n_trips += 1;
            }
            2 => {
                pairs[n_pairs] = rank;
                n_pairs += 1;
            }
            _ => {}
        }
    }

    if let Some(q) = quad {
        return QUADS << 20 | q << 16 | pack_top(ranks & !(1 << q), 1, 12);
    }
    if n_trips >= 1 && (n_trips == 2 || n_pairs >= 1) {
        let pair = if n_trips == 2 && (n_pairs == 0 || trips[1] > pairs[0]) {
            trips[1]
        } else {
            pairs[0]
        };
        return FULL_HOUSE << 20 | trips[0] << 16 | pair << 12;
    }
    if let Some(high) = straight_high(ranks) {
        return STRAIGHT << 20 | high << 16;
    }
    if n_trips == 1 {
        let t = trips[0];
        return TRIPS << 20 | t << 16 | pack_top(ranks & !(1 << t), 2, 12);
    }
    if n_pairs >= 2 {
        let (a, b) = (pairs[0], pairs[1]);
        return TWO_PAIR << 20 | a << 16 | b << 12 | pack_top(ranks & !(1 << a) & !(1 << b), 1, 8);
    }
    if n_pairs == 1 {
        let p = pairs[0];
        return PAIR << 20 | p << 16 | pack_top(ranks & !(1 << p), 3, 12);
    }
    HIGH_CARD << 20 | pack_top(ranks, 5, 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(s: &str) -> u8 {
        let b = s.as_bytes();
        let rank = "23456789TJQKA".find(b[0] as char).unwrap() as u8;
        let suit = "cdhs".find(b[1] as char).unwrap() as u8;
        rank * 4 + suit
    }

    fn hand(s: &str) -> Vec<u8> {
        s.split_whitespace().map(card).collect()
    }

    #[test]
    fn five_card_category_counts_match_known_frequencies() {
        let mut counts = [0u32; 9];
        for a in 0..52u8 {
            for b in a + 1..52 {
                for c in b + 1..52 {
                    for d in c + 1..52 {
                        for e in d + 1..52 {
                            counts[category(evaluate(&[a, b, c, d, e])) as usize] += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(counts, [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]);
    }

    #[test]
    fn seven_cards_equal_best_five_of_them() {
        let mut rng = crate::sim::Rng::new(7);
        for _ in 0..200_000 {
            let d = crate::sim::deal(&mut rng, 7);
            let seven = &d[..7];
            let mut best = 0;
            for skip_a in 0..7 {
                for skip_b in skip_a + 1..7 {
                    let five: Vec<u8> = (0..7)
                        .filter(|&i| i != skip_a && i != skip_b)
                        .map(|i| seven[i])
                        .collect();
                    best = best.max(evaluate(&five));
                }
            }
            assert_eq!(evaluate(seven), best, "{:?}", seven);
        }
    }

    #[test]
    fn ordering_spot_checks() {
        let wheel = evaluate(&hand("As 2d 3c 4h 5s Kd Qc"));
        let six_high = evaluate(&hand("2d 3c 4h 5s 6s Kd Qc"));
        assert_eq!(category(wheel), STRAIGHT);
        assert!(six_high > wheel);

        let two_trips = evaluate(&hand("Ks Kd Kc 7h 7s 7d 2c"));
        let trips_pair = evaluate(&hand("Ks Kd Kc 7h 7s Ad 2c"));
        assert_eq!(category(two_trips), FULL_HOUSE);
        assert_eq!(two_trips, trips_pair);

        let three_pair = evaluate(&hand("Ks Kd 9c 9h 4s 4d Ac"));
        let two_pair_low_kicker = evaluate(&hand("Ks Kd 9c 9h 4s 3d Qc"));
        assert_eq!(category(three_pair), TWO_PAIR);
        assert!(three_pair > two_pair_low_kicker);

        let kicker_hi = evaluate(&hand("As Ad Kc 7h 5s 3d 2c"));
        let kicker_lo = evaluate(&hand("Ah Ac Qc 7d 5h 3s 2d"));
        assert!(kicker_hi > kicker_lo);

        let royal = evaluate(&hand("As Ks Qs Js Ts 2d 2c"));
        assert_eq!(category(royal), STRAIGHT_FLUSH);
        let steel_wheel = evaluate(&hand("As 2s 3s 4s 5s Kd Kc"));
        assert_eq!(category(steel_wheel), STRAIGHT_FLUSH);
        assert!(royal > steel_wheel);
    }
}
