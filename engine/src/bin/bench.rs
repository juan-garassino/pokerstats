use pokerengine::sim::random_playouts;
use std::time::Instant;

fn main() {
    let hands = 5_000_000u64;
    for players in [2usize, 6, 9] {
        let start = Instant::now();
        let actions = random_playouts(hands, players, 1, 2, 200, 1);
        let secs = start.elapsed().as_secs_f64();
        println!(
            "{players} players: {:.2}M hands/s, {:.1}M actions/s (one core, random play)",
            hands as f64 / secs / 1e6,
            actions as f64 / secs / 1e6
        );
    }
}
