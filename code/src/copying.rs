//! The heads that copy: show the model random tokens twice.
use crate::dice::Dice;
use crate::looks::Head;
use crate::model::{HEAD, HEADS, LAYERS, Place, VOCABULARY};
use crate::{Window, best_first, workers};

/// How many tokens before they repeat.
const LENGTH: usize = 40;

/// Set what these heads bring along to zero, for all tokens.
pub fn switch_off(off: &[Head], place: Place, numbers: &mut [f32]) {
    if let Place::Heads(layer) = place {
        for &(_, head) in off.iter().filter(|(l, _)| *l == layer) {
            for token in numbers.chunks_mut(HEADS * HEAD) {
                token[head * HEAD..][..HEAD].fill(0.0);
            }
        }
    }
}

/// Some heads, picked at random, but none of those in `but`.
pub fn random_heads(dice: &mut Dice, count: usize, but: &[Head]) -> Vec<Head> {
    let mut heads = vec![];
    while heads.len() < count {
        let head = (dice.roll(LAYERS), dice.roll(HEADS));
        if !but.contains(&head) && !heads.contains(&head) {
            heads.push(head);
        }
    }
    heads
}

impl Window {
    pub fn copying(&self) {
        let mut dice = Dice(11);
        let texts: Vec<Vec<u32>> = (0..4)
            .map(|_| {
                let once: Vec<u32> =
                    (0..LENGTH).map(|_| 1000 + dice.roll(40_000) as u32).collect();
                [once.clone(), once].concat()
            })
            .collect();

        // In the second half: how much does each head look at the token that came next last time?
        let mut score = vec![0.0; LAYERS * HEADS];
        for all in workers::for_each(&texts, |ids| self.attention(ids)) {
            for (i, score) in score.iter_mut().enumerate() {
                for t in LENGTH..2 * LENGTH {
                    let row = &all[i / HEADS][(t * HEADS + i % HEADS) * 2 * LENGTH..];
                    *score += row[t - LENGTH + 1] / (LENGTH * texts.len()) as f32;
                }
            }
        }
        let order = best_first(&score);
        let best: Vec<Head> = order.iter().map(|i| (i / HEADS, i % HEADS)).collect();
        println!("heads that look at the token that came next last time:");
        for row in 0..2 {
            let line: Vec<String> = (row * 8..row * 8 + 8)
                .map(|n| {
                    format!("{}-{} {:.0}%", best[n].0, best[n].1, 100.0 * score[order[n]])
                })
                .collect();
            println!("  {}", line.join("  "));
        }
        println!(
            "  a head in the middle of the list of 448: {:.1}%\n",
            100.0 * score[order[224]]
        );

        println!("switched off                 right, first time    right, second time");
        let show = |name: String, off: &[Head]| {
            let (first, second) = self.right_twice(&texts, off);
            println!("{name:<28} {first:>16.0}% {second:>20.0}%");
        };
        show("nothing".into(), &[]);
        for count in [4, 8, 16] {
            show(format!("the best {count}"), &best[..count]);
            show(
                format!("{count} others, picked at random"),
                &random_heads(&mut dice, count, &best[..32]),
            );
        }
    }

    /// How often is the first guess right, in the first half and in the second?
    fn right_twice(&self, texts: &[Vec<u32>], off: &[Head]) -> (f32, f32) {
        let right = workers::for_each(texts, |ids| {
            let lists = self
                .model
                .lists(ids, LAYERS, &mut |place, numbers| switch_off(off, place, numbers));
            let scores = self.model.scores(&lists);
            let right: Vec<bool> = scores
                .chunks(VOCABULARY)
                .zip(&ids[1..])
                .map(|(s, &next)| best_first(s)[0] == next as usize)
                .collect();
            let count = |half: &[bool]| {
                half.iter().filter(|r| **r).count() as f32 / half.len() as f32
            };
            (count(&right[..LENGTH - 1]), count(&right[LENGTH..]))
        });
        let average = |f: &dyn Fn(&(f32, f32)) -> f32| {
            100.0 * right.iter().map(f).sum::<f32>() / texts.len() as f32
        };
        (average(&|r| r.0), average(&|r| r.1))
    }
}
