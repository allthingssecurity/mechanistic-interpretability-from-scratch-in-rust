//! Find features in the lists of the language model.
use crate::dice::Dice;
use crate::finder::{Feature, Finder};
use crate::model::{LAYERS, Model, Place, VOCABULARY, WIDTH};
use crate::sums::{Half, multiply, pairs, shares};
use crate::texts::{paragraphs, pick};
use crate::{Window, best_first, workers};
use std::fs;

/// We look at the lists after this layer.
pub const LAYER: usize = 14;

/// The lists of many tokens, evened out so that a finder can work with them.
struct Heap {
    lists: Vec<f32>,
    average: Vec<f32>,
    scale: f32,
}

fn read_heap(name: &str) -> Result<Heap, String> {
    let bytes = fs::read(format!("out/{name}"))
        .map_err(|e| format!("out/{name}: {e}. Run `collect` first."))?;
    let mut lists: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| Half(u16::from_le_bytes(b)).into())
        .collect();
    drop(bytes);
    let count = lists.len() / WIDTH;
    let mut average = vec![0.0; WIDTH];
    for list in lists.chunks(WIDTH) {
        average.iter_mut().zip(list).for_each(|(a, v)| *a += v / count as f32);
    }
    let mut sum = 0.0;
    for list in lists.chunks_mut(WIDTH) {
        list.iter_mut().zip(&average).for_each(|(v, a)| *v -= a);
        sum += pairs(list, list) / count as f32;
    }
    let scale = 1.0 / sum.sqrt();
    lists.iter_mut().for_each(|v| *v *= scale);
    Ok(Heap { lists, average, scale })
}

impl Window {
    pub fn collect(&mut self, name: &str) -> Result<(), String> {
        if name == "scrambled" {
            self.model.scramble(&mut Dice(9));
        }
        let paragraphs = paragraphs(false)?;
        let lists = workers::for_each(&paragraphs, |text| {
            let ids = self.beginning(text);
            let lists = self.model.lists(&ids, LAYER + 1, &mut |_, _| {});
            // The first token is left out: its numbers are huge in this model.
            lists[WIDTH..]
                .iter()
                .flat_map(|v| Half::near(*v).0.to_le_bytes())
                .collect::<Vec<u8>>()
        });
        fs::create_dir_all("out").map_err(|e| e.to_string())?;
        fs::write(format!("out/{name}"), lists.concat()).map_err(|e| e.to_string())?;
        println!(
            "{} paragraphs, {} tokens",
            paragraphs.len(),
            lists.iter().map(|l| l.len()).sum::<usize>() / 2 / WIDTH
        );
        Ok(())
    }
}

impl Model {
    /// Shuffle the numbers inside every table: the same numbers, all in wrong places.
    fn scramble(&mut self, dice: &mut Dice) {
        self.tables(&mut |table| {
            for i in (1..table.numbers.len()).rev() {
                table.numbers.swap(i, dice.roll(i + 1));
            }
        });
    }
}

pub fn learn(name: &str, features: usize, steps: usize, seed: usize) -> Result<(), String> {
    let heap = read_heap(name)?;
    let count = heap.lists.len() / WIDTH;
    let (test, lists) = heap.lists.split_at(count / 20 * WIDTH);
    let mut dice = Dice(seed as u64 + 100);
    let mut finder = Finder::new(WIDTH, features, 32, &mut dice);
    println!(" step   missing in lists that it hasn't seen");
    for step in 0..=steps {
        if step % (steps / 5) == 0 {
            println!("{step:>5} {:>8.1}%", 100.0 * finder.missing(test));
        }
        let some: Vec<f32> = (0..2048)
            .flat_map(|_| {
                lists[dice.roll(lists.len() / WIDTH) * WIDTH..][..WIDTH].iter().copied()
            })
            .collect();
        let left = 1.0 - step as f32 / steps as f32;
        finder.step(&some, 0.001 * (left / 0.3).min(1.0));
        if step % 100 == 99 && left > 0.35 {
            finder.wake_up(&some, 100);
        }
    }
    let mut numbers = vec![heap.scale];
    numbers.extend(&heap.average);
    for f in &finder.features {
        numbers.push(f.threshold);
        numbers.extend(f.detector.iter().chain(&f.direction));
    }
    let bytes: Vec<u8> = numbers.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(format!("out/finder-{name}-{seed}"), bytes).map_err(|e| e.to_string())
}

/// A trained finder, with what it needs to read the lists of the model.
pub struct Trained {
    pub finder: Finder,
    detectors: Vec<f32>,
    average: Vec<f32>,
    pub scale: f32,
}

impl Trained {
    pub fn read(name: &str) -> Result<Trained, String> {
        let bytes = fs::read(format!("out/finder-{name}"))
            .map_err(|e| format!("out/finder-{name}: {e}. Run `learn` first."))?;
        let numbers: Vec<f32> =
            bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        let (head, rest) = numbers.split_at(1 + WIDTH);
        let features = rest
            .chunks(1 + 2 * WIDTH)
            .map(|f| Feature::ready(f[0], &f[1..1 + WIDTH], &f[1 + WIDTH..]))
            .collect();
        let finder = Finder { features, active: 32 };
        Ok(Trained {
            detectors: finder.detectors(),
            finder,
            average: head[1..].to_vec(),
            scale: head[0],
        })
    }

    pub fn take_apart(&self, lists: &[f32]) -> Vec<Vec<(usize, f32)>> {
        let even = |list: &[f32]| {
            list.iter()
                .zip(&self.average)
                .map(|(v, a)| (v - a) * self.scale)
                .collect::<Vec<f32>>()
        };
        let lists: Vec<f32> = lists.chunks(WIDTH).flat_map(even).collect();
        self.finder.take_apart(&self.detectors, &lists)
    }

    /// Replace the lists by our copy of them.
    fn copy(&self, lists: &mut [f32]) {
        let active = self.take_apart(lists);
        for (list, active) in lists.chunks_mut(WIDTH).zip(&active) {
            let copy = self.finder.put_together(active);
            for ((v, c), a) in list.iter_mut().zip(&copy).zip(&self.average) {
                *v = c / self.scale + a;
            }
        }
    }
}

impl Window {
    /// Does the model still work if it has to go on with our copy of the lists?
    pub fn judge(&self, name: &str) -> Result<(), String> {
        let trained = Trained::read(name)?;
        let texts: Vec<Vec<u32>> =
            paragraphs(true)?.iter().step_by(4).map(|t| self.beginning(t)).collect();
        let tokens: usize = texts.iter().map(|t| t.len() - 1).sum();
        println!("{} paragraphs that the finder hasn't seen, {tokens} tokens", texts.len());
        println!("the model goes on with    surprise per token");
        let mut all = [0.0; 3];
        for (k, name) in
            ["its own lists", "our copies", "the average list"].iter().enumerate()
        {
            let sums = workers::for_each(&texts, |ids| {
                self.surprise(ids, &|lists| match k {
                    0 => {}
                    1 => trained.copy(lists),
                    _ => lists
                        .chunks_mut(WIDTH)
                        .for_each(|l| l.copy_from_slice(&trained.average)),
                })
            });
            all[k] = sums.iter().sum::<f32>() / tokens as f32;
            println!("{name:<20} {:>12.2}", all[k]);
        }
        let [own, copy, average] = all;
        println!(
            "our copies keep {:.1}% of the difference",
            100.0 * (average - copy) / (average - own)
        );
        Ok(())
    }

    /// Change the lists after our layer. How surprised is the model by the text then?
    /// A right token with a share of 1 is no surprise, and a tiny share is a large one.
    fn surprise(&self, ids: &[u32], change: &dyn Fn(&mut [f32])) -> f32 {
        let lists = self.model.lists(ids, LAYERS, &mut |place, lists| {
            if place == Place::After(LAYER) {
                change(&mut lists[WIDTH..]);
            }
        });
        let scores = self.model.scores(&lists);
        let right = scores.chunks(VOCABULARY).zip(&ids[1..]);
        right.map(|(scores, &next)| -shares(scores)[next as usize].max(1e-12).ln()).sum()
    }

    /// Read the direction of a feature as if it were a finished list: which tokens are on top?
    fn pushes_up(&self, direction: &[f32]) -> String {
        let best = best_first(&self.model.scores(direction));
        let words =
            best[..6].iter().map(|&t| format!("{:?}", self.tokens.text(&[t as u32])));
        words.collect::<Vec<_>>().join(" ")
    }

    /// Where is each of these features most active, in text that the finder hasn't seen?
    pub fn show_features(&self, name: &str, wanted: &[usize]) -> Result<(), String> {
        let trained = Trained::read(name)?;
        let texts: Vec<Vec<u32>> =
            paragraphs(true)?.iter().map(|t| self.beginning(t)).collect();
        let seen = workers::for_each(&texts, |ids| {
            trained.take_apart(&self.model.lists(ids, LAYER + 1, &mut |_, _| {})[WIDTH..])
        });
        let mut places = vec![vec![]; trained.finder.features.len()];
        for (t, active) in seen.iter().enumerate() {
            for (i, active) in active.iter().enumerate() {
                for &(f, strength) in active {
                    places[f].push((strength, t, i + 1));
                }
            }
        }
        let tokens: usize = seen.iter().map(|s| s.len()).sum();
        let used: Vec<usize> =
            (0..places.len()).filter(|&f| places[f].len() >= 8).collect();
        println!(
            "{tokens} tokens, {} of {} features were active at least 8 times",
            used.len(),
            places.len()
        );
        let wanted = if wanted.is_empty() {
            pick(12, used.len(), 6).iter().map(|&i| used[i]).collect()
        } else {
            wanted.to_vec()
        };
        for f in wanted {
            println!("\nfeature {f}, active at {} tokens", places[f].len());
            println!(
                "  pushes up {}",
                self.pushes_up(&trained.finder.features[f].direction)
            );
            self.show_strongest(&mut places[f], &texts);
        }
        Ok(())
    }
}

/// Did two trainings find the same features?
pub fn same(one: &str, two: &str) -> Result<(), String> {
    let (a, b) = (Trained::read(one)?, Trained::read(two)?);
    let mut dice = Dice(8);
    let random: Vec<Vec<f32>> =
        b.finder.features.iter().map(|f| dice.like(&f.direction)).collect();
    let b: Vec<Vec<f32>> = b.finder.features.into_iter().map(|f| f.direction).collect();
    for (name, others) in [("the other training", b), ("random directions", random)] {
        let table = others.concat();
        let best = workers::for_each(&a.finder.features, |f| {
            multiply(&table, WIDTH, &f.direction).into_iter().fold(0.0, f32::max)
        });
        let count = |limit: f32| {
            100.0 * best.iter().filter(|b| **b > limit).count() as f32 / best.len() as f32
        };
        println!(
            "compared with {name:<20} close twin (over 0.7): {:.0}%   rough twin (over 0.5): {:.0}%",
            count(0.7),
            count(0.5)
        );
    }
    Ok(())
}

/// Train a small finder and a large one: into how many features of the large one does a
/// feature of the small one fall?
pub fn split(small: &str, large: &str) -> Result<(), String> {
    let (small, large) = (Trained::read(small)?, Trained::read(large)?);
    let table: Vec<f32> =
        large.finder.features.iter().flat_map(|f| f.direction.iter().copied()).collect();
    let close = workers::for_each(&small.finder.features, |f| {
        let alike = multiply(&table, WIDTH, &f.direction);
        let mut close: Vec<(usize, f32)> =
            alike.into_iter().enumerate().filter(|(_, a)| *a > 0.5).collect();
        close.sort_by(|a, b| b.1.total_cmp(&a.1));
        close
    });
    let count = |from: usize, to: usize| {
        close.iter().filter(|c| c.len() >= from && c.len() <= to).count()
    };
    println!(
        "{} features in the small finder, {} in the large one",
        close.len(),
        large.finder.features.len()
    );
    println!(
        "no relative over 0.5: {}   one: {}   two or more: {}",
        count(0, 0),
        count(1, 1),
        count(2, usize::MAX)
    );
    let mut order: Vec<usize> = (0..close.len()).collect();
    order.sort_by_key(|&f| std::cmp::Reverse(close[f].len()));
    for f in &order[..5] {
        let list: Vec<String> =
            close[*f].iter().take(6).map(|(g, a)| format!("{g} ({a:.2})")).collect();
        println!("small {f}: {}", list.join(", "));
    }
    Ok(())
}
