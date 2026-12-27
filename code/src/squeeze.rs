//! More things than numbers: a tiny network that has to squeeze them in.
use crate::dice::Dice;
use crate::sums::{add_some, length, pairs};

/// Each thing has a direction. A list is the sum of the directions of all things in it.
struct Squeezer {
    directions: Vec<Vec<f32>>,
    thresholds: Vec<f32>,
}

impl Squeezer {
    /// Many things go in, and a short list comes out.
    fn squeeze(&self, things: &[f32]) -> Vec<f32> {
        let mut list = vec![0.0; self.directions[0].len()];
        for (direction, amount) in self.directions.iter().zip(things) {
            add_some(&mut list, *amount, direction);
        }
        list
    }

    /// Read every thing back from the list. Less than nothing counts as nothing.
    fn read_back(&self, list: &[f32]) -> Vec<f32> {
        let both = self.directions.iter().zip(&self.thresholds);
        both.map(|(direction, threshold)| (pairs(direction, list) - threshold).max(0.0))
            .collect()
    }

    /// One round of training: some examples, and a tiny step for every number.
    fn step(&mut self, percent: usize, speed: f32, dice: &mut Dice) {
        const EXAMPLES: usize = 256;
        let things = self.directions.len();
        let mut slopes = vec![vec![0.0; self.directions[0].len()]; things];
        let mut threshold_slopes = vec![0.0; things];
        for _ in 0..EXAMPLES {
            let amounts = some_things(things, percent, dice);
            let list = self.squeeze(&amounts);
            // How much too large is each thing that we read back?
            // Where nothing was read, a tiny change makes no difference.
            let back = self.read_back(&list);
            let wrong: Vec<f32> = back
                .iter()
                .zip(&amounts)
                .map(|(b, a)| if *b > 0.0 { b - a } else { 0.0 })
                .collect();
            let wrong_list = self.squeeze(&wrong);
            for i in 0..things {
                add_some(&mut slopes[i], wrong[i], &list);
                add_some(&mut slopes[i], amounts[i], &wrong_list);
                threshold_slopes[i] -= wrong[i];
            }
        }
        // Go a little way down the slope.
        let speed = speed / EXAMPLES as f32;
        for i in 0..things {
            add_some(&mut self.directions[i], -speed, &slopes[i]);
            self.thresholds[i] -= speed * threshold_slopes[i];
        }
    }

    /// The part of the things that is wrong after squeezing and reading back.
    fn missing(&self, percent: usize) -> f32 {
        let mut dice = Dice(99);
        let (mut wrong, mut all) = (0.0, 0.0);
        for _ in 0..4000 {
            let things = some_things(self.directions.len(), percent, &mut dice);
            let mut back = self.read_back(&self.squeeze(&things));
            add_some(&mut back, -1.0, &things);
            wrong += pairs(&back, &back);
            all += pairs(&things, &things);
        }
        wrong / all
    }
}

/// Each thing is there in `percent` of 100 cases, in a random amount from 0 to 1.
fn some_things(count: usize, percent: usize, dice: &mut Dice) -> Vec<f32> {
    let mut thing = || {
        let there = dice.roll(100) < percent;
        let amount = dice.roll(1000) as f32 / 1000.0;
        if there { amount } else { 0.0 }
    };
    (0..count).map(|_| thing()).collect()
}

/// Train six times from different random starts, and keep the best.
pub fn squeeze(things: usize, numbers: usize, percent: usize) {
    let tries = crate::workers::for_each(&[1, 2, 3, 4, 5, 6], |&seed| {
        let mut dice = Dice(seed);
        let small = vec![0.3 / (numbers as f32).sqrt(); numbers];
        let directions = (0..things).map(|_| dice.like(&small)).collect();
        let mut squeezer = Squeezer { directions, thresholds: vec![0.0; things] };
        // Things that are rarely there need larger steps.
        let speed = 10.0 / percent.max(2) as f32;
        for step in 0..12_000 {
            let left = 1.0 - step as f32 / 12_000.0;
            squeezer.step(percent, speed * left.max(0.02), &mut dice);
        }
        (squeezer.missing(percent), squeezer)
    });
    let (missing, best) = tries.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    println!("{things} things in {numbers} numbers, each there in {percent} of 100 cases");
    println!("thing  length  alone, it comes back as");
    let mut kept = 0;
    for (i, direction) in best.directions.iter().enumerate() {
        let mut alone = vec![0.0; things];
        alone[i] = 1.0;
        let back = best.read_back(&best.squeeze(&alone))[i];
        kept += (back > 0.5) as usize;
        print!("{i:>5} {:>7.2} {back:>10.2}", length(direction));
        if let [x, y] = direction[..] {
            print!(
                "     direction ({x:.2}, {y:.2}), {:.0} degrees",
                y.atan2(x).to_degrees()
            );
        }
        println!();
    }
    println!(
        "{kept} of {things} things come back; missing in new examples: {:.0}%",
        100.0 * missing
    );
}
