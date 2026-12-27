//! Read the list of a token in the middle of the model, as if it were finished.
use crate::model::{LAYERS, Place, WIDTH};
use crate::sums::shares;
use crate::{Window, best_first, workers};

/// What a list says if we read it now.
pub struct Reading {
    /// The first guess.
    pub first: String,
    /// The place of the token that we look for, and its share.
    pub place: usize,
    pub share: f32,
}

/// Countries and capitals, from `data/capitals.txt`.
pub fn capitals() -> Result<Vec<(String, String)>, String> {
    let file = std::fs::read_to_string("data/capitals.txt").map_err(|e| e.to_string())?;
    let line = |l: &str| l.split_once('|').map(|(a, b)| (a.to_string(), b.to_string()));
    Ok(file.lines().filter_map(line).collect())
}

impl Window {
    /// Read one list, and look for one token in the guesses.
    pub fn read(&self, list: &[f32], wanted: u32) -> Reading {
        let scores = self.model.scores(list);
        let guesses = best_first(&scores);
        Reading {
            first: self.tokens.text(&[guesses[0] as u32]),
            place: guesses.iter().position(|&g| g == wanted as usize).unwrap() + 1,
            share: shares(&scores)[wanted as usize],
        }
    }

    /// The lists of all tokens after every layer.
    pub fn record(&self, ids: &[u32]) -> Vec<Vec<f32>> {
        let mut all = vec![];
        self.model.run_with(ids, &mut |place, lists| {
            if let Place::After(_) = place {
                all.push(lists.to_vec());
            }
        });
        all
    }

    /// Read the list of the last word after every layer.
    pub fn halfway(&self, text: &str, answer: &str) {
        let wanted = self.tokens.cut(answer)[0];
        println!("layer  first guess     place of{answer}   share");
        for (layer, lists) in self.record(&self.tokens.cut(text)).iter().enumerate() {
            let r = self.read(&lists[lists.len() - WIDTH..], wanted);
            let first = format!("{:?}", r.first);
            println!(
                "{layer:>5}  {first:<14} {:>8}      {:6.1}%",
                r.place,
                100.0 * r.share
            );
        }
    }

    /// Read the lists of all the words after some of the layers.
    pub fn halfway_all(&self, text: &str) {
        let ids = self.tokens.cut(text);
        let all = self.record(&self.tokens.cut(text));
        println!(
            "layer {}",
            ids.iter()
                .map(|&i| format!("{:>14}", self.tokens.text(&[i])))
                .collect::<String>()
        );
        for layer in (0..LAYERS).step_by(3) {
            let line: String = all[layer]
                .chunks(WIDTH)
                .map(|list| format!("{:>14}", format!("{:?}", self.read(list, 0).first)))
                .collect();
            println!("{layer:>5} {line}");
        }
    }

    /// All our capitals: where does the right one stand, and where the capital of another country?
    pub fn halfway_capitals(&self) -> Result<(), String> {
        let capitals = capitals()?;
        let numbers: Vec<usize> = (0..capitals.len()).collect();
        let places = workers::for_each(&numbers, |&i| {
            let all = self
                .record(&self.tokens.cut(&format!("The capital of {} is", capitals[i].0)));
            let wanted =
                [i, (i + 1) % capitals.len()].map(|c| self.tokens.cut(&capitals[c].1)[0]);
            let place =
                |lists: &Vec<f32>, w| self.read(&lists[lists.len() - WIDTH..], w).place;
            all.iter().map(|lists| wanted.map(|w| place(lists, w))).collect::<Vec<_>>()
        });
        println!("layer   its own capital   another capital   own capital first");
        for layer in 0..LAYERS {
            let middle = |k: usize| {
                let mut column: Vec<usize> = places.iter().map(|p| p[layer][k]).collect();
                column.sort();
                column[column.len() / 2]
            };
            let first = places.iter().filter(|p| p[layer][0] == 1).count();
            println!(
                "{layer:>5} {:>17} {:>17} {first:>13} of {}",
                middle(0),
                middle(1),
                capitals.len()
            );
        }
        Ok(())
    }
}

#[test]
fn after_the_last_layer_we_read_the_answer() {
    // This test needs the model. Without it, there is nothing to compare.
    let Ok(window) = Window::open() else { return };
    let ids = window.tokens.cut("The capital of France is");
    let lists = window.record(&ids);
    let read = window.model.scores(&lists[LAYERS - 1][(ids.len() - 1) * WIDTH..]);
    assert_eq!(read, window.model.run(&ids));
}
