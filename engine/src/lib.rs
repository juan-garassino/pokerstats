//! Rules-exact No-Limit Hold'em engine.

pub mod eval;
pub mod game;
pub mod sim;
pub mod flop;
pub mod solve;
pub mod odds;
pub mod table;

#[cfg(feature = "python")]
mod python;

const RANKS: &str = "23456789TJQKA";
const SUITS: &str = "cdhs";

/// Parse a card like `"Ah"` into its 0..52 index.
pub fn parse_card(s: &str) -> Option<u8> {
    let mut chars = s.chars();
    let rank = RANKS.find(chars.next()?)?;
    let suit = SUITS.find(chars.next()?)?;
    if chars.next().is_some() {
        return None;
    }
    Some((rank * 4 + suit) as u8)
}

pub fn card_name(card: u8) -> String {
    let rank = RANKS.as_bytes()[(card >> 2) as usize] as char;
    let suit = SUITS.as_bytes()[(card & 3) as usize] as char;
    format!("{rank}{suit}")
}
