//! Many swaps, each with dull twins that should do nothing.
use crate::dice::Dice;
use crate::halfway::capitals;
use crate::model::WIDTH;
use crate::swap::{Pair, way};
use crate::{Window, best_first, workers};

impl Window {
    /// Copy one list after `layer` in every pair of capitals, and count.
    pub fn twins(&self, layer: usize) -> Result<(), String> {
        let capitals = capitals()?;
        let question =
            |i: usize| format!("The capital of {} is", capitals[i % capitals.len()].0);
        let numbers: Vec<usize> = (0..capitals.len()).collect();
        // Every country gets the list of the next one. The one after that is a stranger.
        let runs = workers::for_each(&numbers, |&i| {
            let next = (i + 1) % capitals.len();
            let pair = self.pair(
                &question(next),
                &capitals[next].1,
                &question(i),
                &capitals[i].1,
            )?;
            let country = pair.into.len() - 2;
            let saved = &self.record(&pair.from)[layer];
            let stranger = self.tokens.cut(&question(i + 2));
            let own = &self.record(&pair.into)[layer];
            let strange = self.model.lists(&stranger, layer + 1, &mut |_, _| {});
            let list =
                |lists: &[f32], token: usize| lists[token * WIDTH..][..WIDTH].to_vec();
            let random = Dice(7 + i as u64).like(&list(own, country));
            let tries = [
                (country, list(saved, country)),
                (country - 1, list(saved, country - 1)),
                (country + 1, list(saved, country + 1)),
                (country, list(&strange, stranger.len() - 2)),
                (country, random),
            ];
            let before = self.model.run(&pair.into);
            let goal = self.model.run(&pair.from);
            Ok(tries.map(|(token, list)| {
                let scores = self.run_swapped(&pair.into, layer, token, &list);
                score(&pair, &before, &goal, &scores)
            }))
        });
        let runs = runs.into_iter().collect::<Result<Vec<_>, String>>()?;
        let names = [
            "the country's list",
            "the list of \"of\"",
            "the list of \"is\"",
            "a third country's list",
            "random numbers",
        ];
        println!(
            "after layer {layer}                 other answer first    own answer first    way"
        );
        for (n, name) in names.iter().enumerate() {
            let count =
                |f: &dyn Fn(&Score) -> bool| runs.iter().filter(|r| f(&r[n])).count();
            let average = runs.iter().map(|r| r[n].way).sum::<f32>() / runs.len() as f32;
            println!(
                "{name:<26} {:>8} of {}{:>15} of {} {:>7.0}%",
                count(&|s| s.other),
                runs.len(),
                count(&|s| s.own),
                runs.len(),
                100.0 * average
            );
        }
        Ok(())
    }
}

struct Score {
    other: bool,
    own: bool,
    way: f32,
}

fn score(pair: &Pair, before: &[f32], goal: &[f32], after: &[f32]) -> Score {
    let first = best_first(after)[0] as u32;
    let way = way(pair.lead(after), pair.lead(before), pair.lead(goal));
    Score { other: first == pair.from_answer, own: first == pair.into_answer, way }
}
