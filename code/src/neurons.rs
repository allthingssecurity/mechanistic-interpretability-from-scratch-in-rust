//! What makes a single neuron active?
use crate::model::{NEURONS, Place};
use crate::texts::{Moment, paragraphs, pick};
use crate::{Window, workers};

/// We look at the block of this layer.
const LAYER: usize = 14;

impl Window {
    /// Read our test paragraphs, and show where some neurons were strongest.
    pub fn neurons(&self, wanted: &[usize]) -> Result<(), String> {
        let wanted = if wanted.is_empty() { pick(8, NEURONS, 6) } else { wanted.to_vec() };
        let texts: Vec<Vec<u32>> =
            paragraphs(true)?.iter().map(|text| self.beginning(text)).collect();
        // For every paragraph: the strength of each wanted neuron at each token.
        let all = workers::for_each(&texts, |ids| {
            let mut strengths = vec![];
            self.model.lists(ids, LAYER + 1, &mut |place, numbers| {
                if place == Place::Neurons(LAYER) {
                    let one = |token: &[f32]| wanted.iter().map(|&n| token[n]).collect();
                    strengths = numbers.chunks(NEURONS).map(one).collect::<Vec<Vec<f32>>>();
                }
            });
            strengths
        });
        println!(
            "{} words in {} paragraphs",
            all.iter().map(Vec::len).sum::<usize>(),
            all.len()
        );
        for (k, neuron) in wanted.iter().enumerate() {
            let mut moments: Vec<Moment> = vec![];
            for (text, strengths) in all.iter().enumerate() {
                // The first token is special in this model, so we leave it out.
                let moment = |(token, s): (usize, &Vec<f32>)| (s[k], text, token);
                moments.extend(strengths.iter().enumerate().skip(1).map(moment));
            }
            println!("\nneuron {neuron}");
            self.show_strongest(&mut moments, &texts);
        }
        Ok(())
    }
}
