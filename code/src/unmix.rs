//! A test for the finder: we mix the lists ourselves, so we know what is in them.
use crate::dice::Dice;
use crate::finder::Finder;
use crate::sums::{add_some, pairs};

/// Mix `count` lists. Each has three of the secret directions in it, in random strengths.
fn mix(secrets: &[Vec<f32>], count: usize, dice: &mut Dice) -> Vec<f32> {
    let mut all = vec![];
    for _ in 0..count {
        let mut list = vec![0.0; secrets[0].len()];
        for _ in 0..3 {
            let strength = 0.5 + dice.roll(1000) as f32 / 1000.0;
            add_some(&mut list, strength, &secrets[dice.roll(secrets.len())]);
        }
        all.extend(list);
    }
    all
}

pub fn unmix(width: usize, secret: usize, features: usize) {
    let mut dice = Dice(4);
    let one = vec![1.0 / (width as f32).sqrt(); width];
    let secrets: Vec<Vec<f32>> = (0..secret).map(|_| dice.like(&one)).collect();
    let mut finder = Finder::new(width, features, 3, &mut dice);
    let test = mix(&secrets, 2000, &mut dice);
    let best = |finder: &Finder, secret: &Vec<f32>| {
        finder.features.iter().map(|f| pairs(&f.direction, secret)).fold(0.0, f32::max)
    };
    println!(" step   missing   secrets found");
    for step in 0..=6000 {
        if step % 1000 == 0 {
            let found = secrets.iter().filter(|s| best(&finder, s) > 0.95).count();
            println!(
                "{step:>5} {:>8.1}% {found:>10} of {secret}",
                100.0 * finder.missing(&test)
            );
        }
        let lists = mix(&secrets, 256, &mut dice);
        finder.step(&lists, 0.003);
        if step % 100 == 0 && step < 4000 {
            finder.wake_up(&lists, 50);
        }
    }
    let line: Vec<String> =
        secrets.iter().map(|s| format!("{:.2}", best(&finder, s))).collect();
    println!("match: {}", line.join(" "));
}
