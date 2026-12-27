//! How much does each part push one answer ahead of the other, by itself?
use crate::model::{HEAD, HEADS, Place};
use crate::{Window, best_first};

impl Window {
    /// Take the lead at the end apart into what every part of the model has added to it.
    pub fn direct(&self, text: &str, answer: &str, other: &str) {
        let ids = self.tokens.cut(text);
        let [answer_id, other_id] = [answer, other].map(|w| self.tokens.cut(w)[0]);
        let mut parts: Vec<(String, Vec<f32>)> = vec![];
        let mut end = vec![];
        let scores = self.model.run_with(&ids, &mut |place, numbers| {
            let last = numbers.len() - numbers.len() / ids.len();
            match place {
                Place::Start => parts.push(("the start".into(), numbers[last..].to_vec())),
                Place::Heads(layer) => {
                    for head in 0..HEADS {
                        let brought = &numbers[last + head * HEAD..][..HEAD];
                        let list = self.model.brings((layer, head), brought);
                        parts.push((format!("head {layer}-{head}"), list));
                    }
                }
                Place::WorkedOut(layer) => {
                    parts.push((format!("block {layer}"), numbers[last..].to_vec()));
                }
                Place::After(_) => end = numbers[last..].to_vec(),
                _ => {}
            }
        });
        let pushes: Vec<f32> = parts
            .iter()
            .map(|(_, list)| self.model.push(list, &end, answer_id, other_id))
            .collect();
        let order = best_first(&pushes);
        println!("towards{answer:<13} towards{other}");
        for i in 0..6 {
            let cell = |i: usize| format!("{:<10} {:>5.2}", parts[i].0, pushes[i]);
            println!("{}     {}", cell(order[i]), cell(order[order.len() - 1 - i]));
        }
        let lead = scores[answer_id as usize] - scores[other_id as usize];
        println!("all {} parts together: {:.2}", parts.len(), pushes.iter().sum::<f32>());
        println!("lead in the answer of the model: {lead:.2}");
    }
}
