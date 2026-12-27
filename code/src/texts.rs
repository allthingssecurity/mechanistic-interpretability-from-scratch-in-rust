//! Our practice text, and the words in it that make some part of the model most active.
use crate::Window;
use crate::dice::Dice;

/// A paragraph is cut off after so many tokens.
pub const LONGEST: usize = 128;

/// One moment of activity: how strong, in which paragraph, and at which token.
pub type Moment = (f32, usize, usize);

/// The paragraphs of eleven books. Every tenth one is kept for testing.
pub fn paragraphs(testing: bool) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string("data/books.txt").map_err(|e| e.to_string())?;
    let all = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).enumerate();
    Ok(all.filter(|(i, _)| (i % 10 == 0) == testing).map(|(_, l)| l.to_string()).collect())
}

impl Window {
    /// The beginning of a paragraph, in tokens.
    pub fn beginning(&self, text: &str) -> Vec<u32> {
        let mut ids = self.tokens.cut(text);
        ids.truncate(LONGEST);
        ids
    }

    /// The six strongest moments, each from another paragraph, with some words around them.
    pub fn show_strongest(&self, moments: &mut [Moment], texts: &[Vec<u32>]) {
        moments.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut seen = vec![];
        for &(strength, text, token) in moments.iter() {
            if seen.len() < 6 && !seen.contains(&text) {
                seen.push(text);
                let ids = &texts[text];
                let words = |from: usize, to: usize| self.tokens.text(&ids[from..to]);
                let (before, end) = (token.saturating_sub(7), (token + 4).min(ids.len()));
                println!(
                    "{strength:>7.2}  {}[{}]{}",
                    words(before, token),
                    words(token, token + 1),
                    words(token + 1, end)
                );
            }
        }
    }
}

/// Some numbers below `sides`, picked at random.
pub fn pick(count: usize, sides: usize, seed: u64) -> Vec<usize> {
    let mut dice = Dice(seed);
    (0..count).map(|_| dice.roll(sides)).collect()
}
