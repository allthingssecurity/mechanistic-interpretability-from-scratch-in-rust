//! Copy numbers from one question into another, and see whether the answer comes along.
use crate::model::{LAYERS, Place, WIDTH};
use crate::{Window, best_first, workers};

/// Two questions of the same shape, with their answers.
pub struct Pair {
    /// We copy from this question.
    pub from: Vec<u32>,
    /// We copy into this question.
    pub into: Vec<u32>,
    /// The first token of the two answers.
    pub from_answer: u32,
    pub into_answer: u32,
}

impl Pair {
    /// How far is the first answer ahead of the second?
    pub fn lead(&self, scores: &[f32]) -> f32 {
        scores[self.from_answer as usize] - scores[self.into_answer as usize]
    }
}

/// How much of the way did the lead go? 0 is no change, 1 is the lead of the first question.
pub fn way(lead: f32, before: f32, goal: f32) -> f32 {
    (lead - before) / (goal - before)
}

impl Window {
    pub fn pair(
        &self,
        from: &str,
        from_answer: &str,
        into: &str,
        into_answer: &str,
    ) -> Result<Pair, String> {
        let cut = |text| self.tokens.cut(text);
        let (from, into) = (cut(from), cut(into));
        if from.len() != into.len() {
            return Err("the two questions must have the same number of tokens".into());
        }
        Ok(Pair {
            from,
            into,
            from_answer: cut(from_answer)[0],
            into_answer: cut(into_answer)[0],
        })
    }

    /// Run the model, but put `list` in the place of one token after one layer.
    pub fn run_swapped(
        &self,
        ids: &[u32],
        layer: usize,
        token: usize,
        list: &[f32],
    ) -> Vec<f32> {
        self.model.run_with(ids, &mut |place, lists| {
            if place == Place::After(layer) {
                lists[token * WIDTH..][..WIDTH].copy_from_slice(list);
            }
        })
    }

    /// One swap, with the best guesses before and after.
    pub fn swap(&self, pair: &Pair, layer: usize, token: usize) {
        let saved = self.record(&pair.from);
        let before = self.model.run(&pair.into);
        let after = self.run_swapped(
            &pair.into,
            layer,
            token,
            &saved[layer][token * WIDTH..][..WIDTH],
        );
        for (name, scores) in [("before", before), ("after", after)] {
            let guesses: Vec<String> = best_first(&scores)[..4]
                .iter()
                .map(|&g| format!("{:?}", self.tokens.text(&[g as u32])))
                .collect();
            println!("{name:<7} {}", guesses.join("  "));
        }
    }

    /// Every layer and every token: how far does the answer go over?
    pub fn swap_map(&self, pair: &Pair) {
        let saved = self.record(&pair.from);
        let goal = pair.lead(&self.model.run(&pair.from));
        let before = pair.lead(&self.model.run(&pair.into));
        println!(
            "lead of the first answer: {goal:.2} in the first question, {before:.2} in the second"
        );
        let tokens = pair.into.len();
        let places: Vec<(usize, usize)> =
            (0..LAYERS * tokens).map(|i| (i / tokens, i % tokens)).collect();
        let ways = workers::for_each(&places, |&(layer, token)| {
            let scores = self.run_swapped(
                &pair.into,
                layer,
                token,
                &saved[layer][token * WIDTH..][..WIDTH],
            );
            way(pair.lead(&scores), before, goal)
        });
        println!(
            "layer{}",
            pair.into
                .iter()
                .map(|&i| format!("{:>10}", self.tokens.text(&[i])))
                .collect::<String>()
        );
        for (layer, row) in ways.chunks(tokens).enumerate() {
            // Adding zero turns "-0" into "0".
            let cells = row.iter().map(|w| format!("{:>9}%", (100.0 * w).round() + 0.0));
            println!("{layer:>5}{}", cells.collect::<String>());
        }
    }
}
