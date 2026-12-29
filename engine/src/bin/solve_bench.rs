//! Turn solves with full ranges: seconds and remaining loss (% of pot) as rounds go by.
use pokerengine::game::{Action, State};
use pokerengine::solve::{Menu, Solver, COMBOS};

fn main() {
    let all = vec![1f32; COMBOS];
    let menu = Menu { bets: vec![0.33, 0.75, 1.5], raises: vec![0.75], later_bets: vec![0.75], later_raises: vec![], max_raises: 2, max_all_in: 3.0 };
    for raise in [300, 1000, 3000] {
        let mut s = State::new(2, 50, 100, 0, &[10000; 2], &[0, 1, 2, 3, 40, 29, 18, 7, 38]).unwrap();
        s.apply(Action::RaiseTo(raise)).unwrap();
        while s.street < 2 {
            s.apply(Action::CheckCall).unwrap();
        }
        let mut solver = Solver::new(&s, [&all, &all], &menu, &[], None).unwrap();
        let mut spent = 0.0;
        print!("pot {:3} BB:", 2 * raise / 100);
        for rounds in [40, 40, 80, 80] {
            let start = std::time::Instant::now();
            solver.run(rounds);
            spent += start.elapsed().as_secs_f64();
            print!("  {spent:.1}s {:.2}%", 100.0 * solver.exploitability() / (2 * raise) as f64);
        }
        println!();
    }
}
