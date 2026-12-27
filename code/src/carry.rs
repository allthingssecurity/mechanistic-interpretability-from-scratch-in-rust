//! Which heads carry the answer to the last word?
use crate::copying::{random_heads, switch_off};
use crate::dice::Dice;
use crate::looks::Head;
use crate::model::{HEAD, HEADS, LAYERS, Place};
use crate::sums::shares;
use crate::swap::{Pair, way};
use crate::{Window, best_first, workers};

impl Window {
    /// What every head brings along, in every layer.
    pub fn record_heads(&self, ids: &[u32]) -> Vec<Vec<f32>> {
        let mut all = vec![];
        self.model.run_with(ids, &mut |place, numbers| {
            if let Place::Heads(_) = place {
                all.push(numbers.to_vec());
            }
        });
        all
    }

    /// Copy some heads at the last word from one question to the other.
    fn run_heads(&self, pair: &Pair, saved: &[Vec<f32>], heads: &[Head]) -> Vec<f32> {
        let last = (pair.into.len() - 1) * HEADS * HEAD;
        self.model.run_with(&pair.into, &mut |place, numbers| {
            for &(layer, head) in heads {
                if place == Place::Heads(layer) {
                    let part = last + head * HEAD..last + (head + 1) * HEAD;
                    numbers[part.clone()].copy_from_slice(&saved[layer][part]);
                }
            }
        })
    }

    pub fn carry(&self, pair: &Pair) {
        let saved = self.record_heads(&pair.from);
        let goal = pair.lead(&self.model.run(&pair.from));
        let before = pair.lead(&self.model.run(&pair.into));
        let go = |heads: &[Head]| {
            let scores = self.run_heads(pair, &saved, heads);
            (
                way(pair.lead(&scores), before, goal),
                self.tokens.text(&[best_first(&scores)[0] as u32]),
            )
        };
        let all: Vec<Head> = (0..LAYERS * HEADS).map(|i| (i / HEADS, i % HEADS)).collect();
        let ways: Vec<f32> = workers::for_each(&all, |&head| go(&[head]).0);
        let order = best_first(&ways);
        println!("copied alone    way");
        for &i in &order[..6] {
            println!(
                "head {:<8} {:>5.0}%",
                format!("{}-{}", all[i].0, all[i].1),
                100.0 * ways[i]
            );
        }
        for count in [2, 8] {
            let (way, first) =
                go(&order[..count].iter().map(|&i| all[i]).collect::<Vec<_>>());
            println!("the best {count}    {:>5.0}%   first guess {first:?}", 100.0 * way);
        }
        let best: Vec<Head> = order[..8].iter().map(|&i| all[i]).collect();
        let mut dice = Dice(5);
        let sets: Vec<Vec<Head>> =
            (0..20).map(|_| random_heads(&mut dice, 8, &best)).collect();
        let random = workers::for_each(&sets, |set| 100.0 * go(set).0);
        let most = random.iter().copied().fold(f32::MIN, f32::max);
        println!(
            "8 random ones  {:>5.0}%   on average of 20 tries, at most {most:.0}%",
            (random.iter().sum::<f32>() / 20.0).round() + 0.0 // adding zero turns "-0" into "0"
        );
    }

    /// Switch heads off, and count the right answers in three lists of questions.
    pub fn without(&self, heads: &[Head]) -> Result<(), String> {
        let file = std::fs::read_to_string("data/pairs.txt").map_err(|e| e.to_string())?;
        let lists: Vec<&str> = file.split("\n\n").collect();
        let titles = lists.iter().map(|l| format!("{:>22}", l.lines().next().unwrap()));
        println!("{:<24}{}", "", titles.collect::<String>());
        let name = |heads: &[Head]| {
            heads.iter().map(|(l, h)| format!("{l}-{h}")).collect::<Vec<_>>().join(" and ")
        };
        let mut tries = vec![vec![]];
        tries.extend(heads.iter().map(|&head| vec![head]));
        if heads.len() > 1 {
            tries.push(heads.to_vec());
        }
        for off in &tries {
            let name = if off.is_empty() { "nothing".into() } else { name(off) };
            let cell = |list: &&str| {
                let (right, all, share) = self.count_right(list, off);
                format!("{:>22}", format!("{right} of {all}, {share:.0}%"))
            };
            println!("{:<24}{}", name + " off", lists.iter().map(cell).collect::<String>());
        }
        // The dull twins: as many heads, picked at random from the same layers, 20 to 27.
        let mut dice = Dice(21);
        let random: Vec<Vec<Head>> = (0..10)
            .map(|_| heads.iter().map(|_| (20 + dice.roll(8), dice.roll(HEADS))).collect())
            .collect();
        let cell = |list: &&str| {
            let rights: Vec<usize> =
                random.iter().map(|off| self.count_right(list, off).0).collect();
            let (low, high) = (rights.iter().min().unwrap(), rights.iter().max().unwrap());
            format!("{:>22}", format!("{low} to {high} right"))
        };
        println!("{:<24}{}", "10 random tries", lists.iter().map(cell).collect::<String>());
        Ok(())
    }

    /// The number of right answers, the number of questions, and the average share of the answer.
    fn count_right(&self, list: &str, off: &[Head]) -> (usize, usize, f32) {
        let questions: Vec<_> = list.lines().filter_map(|l| l.split_once('|')).collect();
        let results = workers::for_each(&questions, |(question, answer)| {
            let answer = self.tokens.cut(answer)[0] as usize;
            let scores =
                self.model.run_with(&self.tokens.cut(question), &mut |place, numbers| {
                    switch_off(off, place, numbers)
                });
            (best_first(&scores)[0] == answer, shares(&scores)[answer])
        });
        let share = results.iter().map(|r| r.1).sum::<f32>() / questions.len() as f32;
        (results.iter().filter(|r| r.0).count(), questions.len(), 100.0 * share)
    }
}
