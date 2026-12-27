//! Which tokens does a head look at?
use crate::model::{HEADS, LAYERS, Place};
use crate::{Window, best_first};

/// A head: its layer, and its number in the layer.
pub type Head = (usize, usize);

impl Window {
    /// The attention of all heads: for each layer, for each token, 16 rows of shares.
    pub fn attention(&self, ids: &[u32]) -> Vec<Vec<f32>> {
        let mut all = vec![];
        self.model.run_with(ids, &mut |place, shares| {
            if let Place::Attention(_) = place {
                all.push(shares.to_vec());
            }
        });
        all
    }

    /// Everything that one head looks at, as a table and as a picture.
    pub fn look(&self, (layer, head): Head, text: &str) {
        let ids = self.tokens.cut(text);
        let shares = &self.attention(&ids)[layer];
        let names: Vec<String> = ids.iter().map(|&i| self.tokens.text(&[i])).collect();
        println!(
            "{:>12}{}",
            "",
            names.iter().map(|n| format!("{n:>9}")).collect::<String>()
        );
        for (t, name) in names.iter().enumerate() {
            let row = &shares[(t * HEADS + head) * ids.len()..][..=t];
            println!(
                "{name:>12}{}",
                row.iter().map(|s| format!("{:>8.0}%", 100.0 * s)).collect::<String>()
            );
        }
    }

    /// From the last word: which heads look most at each of the words?
    pub fn lookers(&self, text: &str) {
        let ids = self.tokens.cut(text);
        let n = ids.len();
        let all = self.attention(&ids);
        let share = |i: usize, token: usize| {
            all[i / HEADS][((n - 1) * HEADS + i % HEADS) * n + token]
        };
        println!("word        average    the heads that look at it most");
        for (token, &id) in ids.iter().enumerate() {
            let column: Vec<f32> = (0..LAYERS * HEADS).map(|i| share(i, token)).collect();
            let average = column.iter().sum::<f32>() / column.len() as f32;
            let best: Vec<String> = best_first(&column)[..4]
                .iter()
                .map(|&i| format!("{}-{} {:.0}%", i / HEADS, i % HEADS, 100.0 * column[i]))
                .collect();
            println!(
                "{:<10} {:>7.0}%    {}",
                self.tokens.text(&[id]),
                100.0 * average,
                best.join(", ")
            );
        }
    }
}
