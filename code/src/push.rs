//! Find a direction with averages, and push the model along it.
use crate::dice::Dice;
use crate::model::{Place, WIDTH};
use crate::sums::{add_some, length, pairs};
use crate::{Window, best_first, workers};

/// We push after this layer.
const LAYER: usize = 12;

/// Pairs of sentences from a file: one of each kind on every line.
fn sentences(name: &str) -> Result<Vec<(String, String)>, String> {
    let file = std::fs::read_to_string(format!("data/{name}.txt"))
        .map_err(|e| format!("data/{name}.txt: {e}"))?;
    Ok(file
        .lines()
        .filter_map(|l| l.split_once('|'))
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect())
}

/// Beginnings of texts, and words that we didn't use in the sentences.
pub const BEGINNINGS: [&str; 6] = [
    "When I opened the letter, I felt",
    "After the meeting, everyone was",
    "My week at work has been",
    "The old man looked at the sea and was",
    "It is Sunday, and the whole family is",
    "To be with you again is",
];
const WORDS: [(&str, [&str; 6], [&str; 6]); 2] = [
    (
        "moods",
        [" happy", " excited", " amazing", " fantastic", " pleased", " thrilled"],
        [" sad", " upset", " awful", " horrible", " depressed", " angry"],
    ),
    (
        "french",
        [" le", " une", " très", " pas", " avec", " et"],
        [" the", " a", " very", " not", " with", " and"],
    ),
];

impl Window {
    /// The average list after our layer, over all sentences. The first token is left out.
    fn average(&self, sentences: &[&String]) -> Vec<f32> {
        let mut sum = vec![0.0; WIDTH];
        let mut count = 0.0;
        for lists in workers::for_each(sentences, |s| {
            self.model.lists(&self.tokens.cut(s), LAYER + 1, &mut |_, _| {})
        }) {
            for list in lists.chunks(WIDTH).skip(1) {
                add_some(&mut sum, 1.0, list);
                count += 1.0;
            }
        }
        sum.iter().map(|v| v / count).collect()
    }

    /// The first average minus the second, as an arrow of length 1, and the usual length of a list.
    pub fn direction(&self, name: &str) -> Result<(Vec<f32>, f32), String> {
        let pairs = sentences(name)?;
        let one = self.average(&pairs.iter().map(|p| &p.0).collect::<Vec<_>>());
        let two = self.average(&pairs.iter().map(|p| &p.1).collect::<Vec<_>>());
        let mut arrow = one;
        add_some(&mut arrow, -1.0, &two);
        let size = length(&arrow);
        arrow.iter_mut().for_each(|v| *v /= size);
        // How long is a list at this place? The middle one of many.
        let mut lengths: Vec<f32> = pairs
            .iter()
            .flat_map(|p| {
                let lists =
                    self.model.lists(&self.tokens.cut(&p.0), LAYER + 1, &mut |_, _| {});
                lists.chunks(WIDTH).skip(1).map(length).collect::<Vec<_>>()
            })
            .collect();
        lengths.sort_by(f32::total_cmp);
        Ok((arrow, lengths[lengths.len() / 2]))
    }

    /// Run the model, and push every token but the first.
    pub fn run_pushed(&self, ids: &[u32], arrow: &[f32], strength: f32) -> Vec<f32> {
        self.model.run_with(ids, &mut |place, lists| {
            if place == Place::After(LAYER) {
                lists
                    .chunks_mut(WIDTH)
                    .skip(1)
                    .for_each(|list| add_some(list, strength, arrow));
            }
        })
    }

    /// Measure pushes of several strengths, and random pushes of the same strengths.
    pub fn push(&self, name: &str) -> Result<(), String> {
        let (arrow, usual) = self.direction(name)?;
        let (_, good, bad) = WORDS.iter().find(|w| w.0 == name).ok_or("moods or french")?;
        let id = |w: &&str| self.tokens.cut(w)[0] as usize;
        let lead = |scores: &[f32]| {
            let average =
                |words: &[&str; 6]| words.iter().map(|w| scores[id(w)]).sum::<f32>() / 6.0;
            average(good) - average(bad)
        };
        let beginnings = BEGINNINGS.map(|b| self.tokens.cut(b));
        let before: f32 = workers::for_each(&beginnings, |ids| lead(&self.model.run(ids)))
            .iter()
            .sum::<f32>()
            / 6.0;
        let mut dice = Dice(17);
        let random: Vec<Vec<f32>> = (0..10).map(|_| dice.like(&arrow)).collect();
        println!(
            "a list is usually {usual:.0} long here; lead without a push: {before:.2}"
        );
        println!(
            "push      our direction    10 random directions: average, lowest, highest"
        );
        for part in [-0.5, -0.25, 0.25, 0.5] {
            let change = |arrow: &Vec<f32>| {
                beginnings
                    .iter()
                    .map(|ids| lead(&self.run_pushed(ids, arrow, part * usual)))
                    .sum::<f32>()
                    / 6.0
                    - before
            };
            let mut all = vec![arrow.clone()];
            all.extend(random.iter().cloned());
            let r = workers::for_each(&all, change);
            let (low, high) = r[1..]
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
            println!(
                "{part:>5.2} {:>16.1} {:>27.1} {low:>8.1} {high:>8.1}",
                r[0],
                r[1..].iter().sum::<f32>() / 10.0
            );
        }
        Ok(())
    }

    /// Write on, with a push at every step. The best guess always wins.
    pub fn write_pushed(
        &self,
        name: &str,
        percent: i32,
        count: usize,
        text: &str,
    ) -> Result<(), String> {
        let (mut arrow, usual) = self.direction(name.trim_start_matches("random-"))?;
        if name.starts_with("random-") {
            arrow = Dice(31).like(&arrow);
        }
        let mut ids = self.tokens.cut(text);
        for _ in 0..count {
            let scores = self.run_pushed(&ids, &arrow, percent as f32 / 100.0 * usual);
            ids.push(best_first(&scores)[0] as u32);
        }
        println!("{percent:>4}%  {}", self.tokens.text(&ids).replace('\n', " / "));
        Ok(())
    }

    /// Can the direction tell new sentences apart? Each pair is judged with a direction
    /// that was made from all the other pairs.
    pub fn probe(&self, name: &str) -> Result<(), String> {
        let sentences = sentences(name)?;
        // For every sentence, the average of its lists.
        let lists: Vec<[Vec<f32>; 2]> = sentences
            .iter()
            .map(|(a, b)| [self.average(&[a]), self.average(&[b])])
            .collect();
        println!("our direction: {} of {} pairs right", judged(&lists), lists.len());
        // The dull twins: directions that mean nothing.
        let mut dice = Dice(41);
        let rights: Vec<usize> = (0..200)
            .map(|_| {
                let arrow = dice.like(&lists[0][0]);
                lists.iter().filter(|[a, b]| pairs(&arrow, a) > pairs(&arrow, b)).count()
            })
            .collect();
        println!(
            "200 random directions: {:.1} on average, at most {}",
            rights.iter().sum::<usize>() as f32 / 200.0,
            rights.iter().max().unwrap()
        );
        Ok(())
    }
}

/// In how many pairs does the first sentence lie further along the direction of the others?
fn judged(lists: &[[Vec<f32>; 2]]) -> usize {
    let right = |i: &usize| {
        let mut arrow = vec![0.0; WIDTH];
        for (_, [a, b]) in lists.iter().enumerate().filter(|(k, _)| k != i) {
            add_some(&mut arrow, 1.0, a);
            add_some(&mut arrow, -1.0, b);
        }
        pairs(&arrow, &lists[*i][0]) > pairs(&arrow, &lists[*i][1])
    };
    (0..lists.len()).filter(right).count()
}
