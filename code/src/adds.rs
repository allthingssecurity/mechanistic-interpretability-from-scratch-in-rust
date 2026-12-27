//! Look at the lists themselves, and at what every half layer adds to them.
use crate::Window;
use crate::model::{Place, WIDTH};
use crate::sums::{add_some, length, pairs};

/// Do two lists point the same way? 1 is the same direction, 0 has nothing in common.
pub fn alike(a: &[f32], b: &[f32]) -> f32 {
    pairs(a, b) / (length(a) * length(b))
}

impl Window {
    /// Compare the first word with the others: the lists as they come from the table.
    pub fn compare(&self, words: &[&str]) {
        let row =
            |word: &str| self.model.lists(&self.tokens.cut(word)[..1], 0, &mut |_, _| {});
        let first = row(words[0]);
        let some: Vec<String> = first[..6].iter().map(|v| format!("{v:.3}")).collect();
        println!("{}: {} ... ({} numbers)", words[0], some.join("  "), first.len());
        for word in &words[1..] {
            println!("{:>8} and{:<9} {:.2}", words[0], word, alike(&first, &row(word)));
        }
    }

    /// What does each half layer add to the list of the last word?
    pub fn adds(&self, text: &str) {
        let ids = self.tokens.cut(text);
        let mut sum = vec![0.0; WIDTH];
        let mut end = vec![];
        println!("layer   heads add   block adds   the list is then");
        self.model.run_with(&ids, &mut |place, lists| {
            // The list of the last word is at the end.
            let last = &lists[lists.len().saturating_sub(WIDTH)..];
            match place {
                Place::Start => add_some(&mut sum, 1.0, last),
                Place::Fetched(layer) => {
                    add_some(&mut sum, 1.0, last);
                    print!("{layer:>5} {:>11.0}", length(last));
                }
                Place::WorkedOut(_) => {
                    add_some(&mut sum, 1.0, last);
                    print!(" {:>12.0}", length(last));
                }
                Place::After(_) => {
                    println!(" {:>12.0}   long", length(last));
                    end = last.to_vec();
                }
                _ => {}
            }
        });
        add_some(&mut sum, -1.0, &end);
        println!(
            "the start and all 56 additions, minus the last list: {:.3} long",
            length(&sum)
        );
    }
}

#[test]
fn directions() {
    assert_eq!(alike(&[1.0, 0.0], &[5.0, 0.0]), 1.0);
    assert_eq!(alike(&[1.0, 0.0], &[0.0, 2.0]), 0.0);
}
