//! From the country to the answer: which pieces of the model are enough?
use crate::dice::Dice;
use crate::model::{HEAD, HEADS, LAYERS, Place, WIDTH};
use crate::swap::{Pair, way};
use crate::{Window, best_first, workers};

/// One piece of the model at one token: a head, or the block of a layer.
#[derive(Clone, Copy, PartialEq)]
struct Piece {
    token: usize,
    layer: usize,
    head: Option<usize>,
}

/// What all pieces handed over while the model read one question.
type Record = Vec<Vec<f32>>;

/// A pair, with the record of its second question and the lead in both questions.
struct Known {
    pair: Pair,
    second: Record,
    before: f32,
    goal: f32,
}

impl Window {
    fn know(&self, pair: Pair) -> Known {
        let mut second = vec![];
        let scores = self.model.run_with(&pair.into, &mut |place, numbers| {
            if matches!(place, Place::Heads(_) | Place::WorkedOut(_)) {
                second.push(numbers.to_vec());
            }
        });
        let goal = pair.lead(&self.model.run(&pair.from));
        Known { second, before: pair.lead(&scores), goal, pair }
    }

    /// Run the first question. The pieces in `free` work as usual. All others are frozen:
    /// they hand over what they handed over in the second question.
    fn run_frozen(&self, known: &Known, free: &[Piece]) -> f32 {
        let mut second = known.second.iter();
        let scores = self.model.run_with(&known.pair.from, &mut |place, numbers| {
            let layer = match place {
                Place::Heads(layer) | Place::WorkedOut(layer) => layer,
                _ => return,
            };
            let mut frozen = second.next().unwrap().clone();
            for piece in free.iter().filter(|p| p.layer == layer) {
                let part = match (piece.head, place) {
                    (Some(head), Place::Heads(_)) => {
                        let start = (piece.token * HEADS + head) * HEAD;
                        start..start + HEAD
                    }
                    (None, Place::WorkedOut(_)) => {
                        piece.token * WIDTH..(piece.token + 1) * WIDTH
                    }
                    _ => continue,
                };
                frozen[part.clone()].copy_from_slice(&numbers[part]);
            }
            numbers.copy_from_slice(&frozen);
        });
        way(known.pair.lead(&scores), known.before, known.goal)
    }

    /// The pairs of neighbours in our list of capitals.
    fn known_capitals(&self, numbers: &[usize]) -> Result<Vec<Known>, String> {
        let capitals = crate::halfway::capitals()?;
        let question = |i: usize| format!("The capital of {} is", capitals[i].0);
        let pair = |&i: &usize| {
            let (a, b) = (2 * i, 2 * i + 1);
            self.pair(&question(a), &capitals[a].1, &question(b), &capitals[b].1)
        };
        let pairs = numbers.iter().map(pair).collect::<Result<Vec<_>, _>>()?;
        Ok(pairs.into_iter().map(|p| self.know(p)).collect())
    }

    pub fn path(&self) -> Result<(), String> {
        let search = self.known_capitals(&[0, 1, 2])?;
        let test = self.known_capitals(&[3, 4, 5, 6, 7, 8, 9, 10, 11])?;
        // The country is the token before the last one.
        let last = search[0].pair.into.len() - 1;
        let mut all = vec![];
        for (token, layer) in
            [last - 1, last].into_iter().flat_map(|t| (0..LAYERS).map(move |l| (t, l)))
        {
            all.extend((0..HEADS).map(|head| Piece { token, layer, head: Some(head) }));
            all.push(Piece { token, layer, head: None });
        }
        let average = |known: &[Known], free: &[Piece]| {
            let ways = known.iter().map(|k| self.run_frozen(k, free));
            100.0 * ways.sum::<f32>() / known.len() as f32
        };

        // Freeze one piece at a time. How much of the way is lost?
        let places: Vec<usize> = (0..all.len()).collect();
        let lost = workers::for_each(&places, |&i| {
            let rest: Vec<Piece> = all.iter().copied().filter(|p| *p != all[i]).collect();
            100.0 - average(&search, &rest)
        });
        let sizes: Vec<f32> = lost.iter().map(|l| l.abs()).collect();
        let order = best_first(&sizes);
        println!("{} pieces. Frozen alone, these cost most:", all.len());
        for &i in &order[..8] {
            println!("  {:<24} {:>4.0}%", all[i].name(last), lost[i]);
        }

        // Now keep only the best ones, and freeze all the others.
        println!("\nfree pieces     way in 3 pairs   way in 9 new pairs   random pieces");
        let counts = [0, 2, 10, 20, 40, 60, 80, 120, all.len()];
        let mut dice = Dice(3);
        let tries: Vec<(Vec<Piece>, Vec<Piece>)> = counts
            .iter()
            .map(|&n| {
                let mut bag = all.clone();
                let random =
                    (0..n).map(|_| bag.swap_remove(dice.roll(bag.len()))).collect();
                (order[..n].iter().map(|&i| all[i]).collect(), random)
            })
            .collect();
        let rows = workers::for_each(&tries, |(best, random)| {
            (average(&search, best), average(&test, best), average(&test, random))
        });
        for (n, (a, b, c)) in counts.iter().zip(rows) {
            println!("{n:>6} {a:>18.0}% {b:>18.0}% {c:>17.0}%");
        }

        println!("\nthe best 40, from top to bottom (minus: it pulls the other way)");
        println!("layer   at the country              at the last word");
        for layer in 0..LAYERS {
            let cell = |token: usize| {
                let here = order[..40]
                    .iter()
                    .filter(|&&i| all[i].layer == layer && all[i].token == token);
                here.map(|&i| {
                    let sign = if lost[i] < 0.0 { "-" } else { "" };
                    all[i].head.map_or(format!("{sign}block"), |h| format!("{sign}{h}"))
                })
                .collect::<Vec<_>>()
                .join(" ")
            };
            let (country, end) = (cell(last - 1), cell(last));
            if !(country.is_empty() && end.is_empty()) {
                println!("{}", format!("{layer:>5}   {country:<27} {end}").trim_end());
            }
        }
        Ok(())
    }
}

impl Piece {
    fn name(&self, last: usize) -> String {
        let place = if self.token == last { "last word" } else { "country" };
        match self.head {
            Some(head) => format!("head {}-{head}, {place}", self.layer),
            None => format!("block {}, {place}", self.layer),
        }
    }
}
