//! Find the separate things in lists that are mixtures of them.
//! The usual name for this is a sparse autoencoder.
use crate::dice::Dice;
use crate::sums::length;
use crate::sums::{add_some, multiply, pairs};
use crate::{best_first, workers};
use std::thread::scope;

/// One thing that the finder can see.
#[derive(Clone)]
pub struct Feature {
    /// A list goes in here: how strongly is the thing in it?
    pub detector: Vec<f32>,
    pub threshold: f32,
    /// What the thing adds to a list.
    pub direction: Vec<f32>,
    /// The last steps of training, for the detector, the direction and the threshold.
    memory: Vec<[f32; 2]>,
    steps: i32,
    silent: usize,
}

pub struct Finder {
    pub features: Vec<Feature>,
    /// How many features may be active in one list.
    pub active: usize,
}

/// The features that are active in a list, and how strongly.
pub type Active = Vec<(usize, f32)>;

impl Finder {
    /// Begin with random directions.
    pub fn new(width: usize, features: usize, active: usize, dice: &mut Dice) -> Finder {
        let one = vec![1.0 / (width as f32).sqrt(); width];
        let feature = |_| {
            let direction = dice.like(&one);
            let memory = vec![[0.0; 2]; 2 * width + 1];
            Feature {
                detector: direction.clone(),
                threshold: 0.0,
                direction,
                memory,
                steps: 0,
                silent: 0,
            }
        };
        Finder { features: (0..features).map(feature).collect(), active }
    }

    /// All detectors in one long table, so that `multiply` can use them.
    pub fn detectors(&self) -> Vec<f32> {
        self.features.iter().flat_map(|f| f.detector.iter().copied()).collect()
    }

    /// Take a list apart: keep only the features that see something most strongly.
    pub fn take_apart(&self, detectors: &[f32], lists: &[f32]) -> Vec<Active> {
        let width = self.features[0].direction.len();
        let scores = multiply(detectors, width, lists);
        let strongest = |scores: &[f32]| {
            let mut all: Active = scores
                .iter()
                .zip(&self.features)
                .map(|(s, f)| s - f.threshold)
                .enumerate()
                .collect();
            if all.len() > self.active {
                all.select_nth_unstable_by(self.active, |a, b| b.1.total_cmp(&a.1));
            }
            all.truncate(self.active);
            all.retain(|(_, strength)| *strength > 0.0);
            all
        };
        scores.chunks(self.features.len()).map(strongest).collect()
    }

    /// Put the features together again.
    pub fn put_together(&self, active: &Active) -> Vec<f32> {
        let mut list = vec![0.0; self.features[0].direction.len()];
        for &(f, strength) in active {
            add_some(&mut list, strength, &self.features[f].direction);
        }
        list
    }

    /// The part of the lists that is missing after taking them apart and putting them together.
    pub fn missing(&self, lists: &[f32]) -> f32 {
        let width = self.features[0].direction.len();
        let detectors = self.detectors();
        let chunks: Vec<&[f32]> = lists.chunks(256 * width).collect();
        let sums = workers::for_each(&chunks, |chunk| {
            let mut sums = (0.0, 0.0);
            for (active, list) in
                self.take_apart(&detectors, chunk).iter().zip(chunk.chunks(width))
            {
                let copy = self.put_together(active);
                sums.0 +=
                    list.iter().zip(&copy).map(|(a, b)| (a - b) * (a - b)).sum::<f32>();
                sums.1 += pairs(list, list);
            }
            sums
        });
        sums.iter().map(|s| s.0).sum::<f32>() / sums.iter().map(|s| s.1).sum::<f32>()
    }

    /// One step of training on some lists: a tiny change for every feature that was active.
    pub fn step(&mut self, lists: &[f32], speed: f32) {
        let width = self.features[0].direction.len();
        let count = lists.len() / width;
        let detectors = self.detectors();
        let chunks: Vec<&[f32]> =
            lists.chunks(lists.len().div_ceil(8 * width) * width).collect();
        // For every list: the active features, and what is wrong with the copy.
        let results: Vec<(Active, Vec<f32>)> = workers::for_each(&chunks, |chunk| {
            let all = self.take_apart(&detectors, chunk);
            let wrong = |(active, list): (Active, &[f32])| {
                let mut wrong = self.put_together(&active);
                add_some(&mut wrong, -1.0, list);
                (active, wrong)
            };
            all.into_iter().zip(chunk.chunks(width)).map(wrong).collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        // For every feature: the lists in which it was active.
        let mut used = vec![vec![]; self.features.len()];
        for (i, (active, _)) in results.iter().enumerate() {
            for &(f, strength) in active {
                used[f].push((i, strength));
            }
        }
        let block = self.features.len().div_ceil(8);
        scope(|s| {
            for (features, used) in self.features.chunks_mut(block).zip(used.chunks(block))
            {
                let results = &results;
                s.spawn(move || {
                    for (feature, used) in features.iter_mut().zip(used) {
                        if used.is_empty() {
                            feature.silent += 1;
                            continue;
                        }
                        let mut slope = vec![0.0; 2 * width + 1];
                        for &(i, strength) in used {
                            let wrong = &results[i].1;
                            let pull = pairs(&feature.direction, wrong) / count as f32;
                            add_some(
                                &mut slope[..width],
                                pull,
                                &lists[i * width..][..width],
                            );
                            add_some(
                                &mut slope[width..2 * width],
                                strength / count as f32,
                                wrong,
                            );
                            slope[2 * width] -= pull;
                        }
                        feature.change(&slope, speed);
                    }
                });
            }
        });
    }

    /// A feature that was silent for a long time gets a new job:
    /// to look like one of the lists that are copied worst.
    pub fn wake_up(&mut self, lists: &[f32], patience: usize) -> usize {
        let width = self.features[0].direction.len();
        let silent: Vec<usize> = (0..self.features.len())
            .filter(|&f| self.features[f].silent >= patience)
            .collect();
        if silent.is_empty() {
            return 0;
        }
        let active = self.take_apart(&self.detectors(), lists);
        let left: Vec<Vec<f32>> = lists
            .chunks(width)
            .zip(&active)
            .map(|(list, active)| {
                let mut left = list.to_vec();
                add_some(&mut left, -1.0, &self.put_together(active));
                left
            })
            .collect();
        let sizes: Vec<f32> = left.iter().map(|l| length(l)).collect();
        for (&f, i) in silent.iter().zip(best_first(&sizes)) {
            let direction: Vec<f32> = left[i].iter().map(|v| v / sizes[i]).collect();
            let memory = vec![[0.0; 2]; 2 * width + 1];
            self.features[f] = Feature {
                detector: direction.clone(),
                threshold: 0.0,
                direction,
                memory,
                steps: 0,
                silent: 0,
            };
        }
        silent.len()
    }
}

impl Feature {
    /// A feature that was trained before.
    pub fn ready(threshold: f32, detector: &[f32], direction: &[f32]) -> Feature {
        Feature {
            detector: detector.to_vec(),
            threshold,
            direction: direction.to_vec(),
            memory: vec![],
            steps: 0,
            silent: 0,
        }
    }

    /// Move every number a little, against its slope. The method is called Adam:
    /// it remembers the last slopes, and takes steps of about the same size everywhere.
    fn change(&mut self, slope: &[f32], speed: f32) {
        self.silent = 0;
        self.steps += 1;
        let (early, late) =
            (1.0 - 0.9f32.powi(self.steps), 1.0 - 0.999f32.powi(self.steps));
        let numbers = self
            .detector
            .iter_mut()
            .chain(&mut self.direction)
            .chain([&mut self.threshold]);
        for ((number, memory), slope) in numbers.zip(&mut self.memory).zip(slope) {
            memory[0] = 0.9 * memory[0] + 0.1 * slope;
            memory[1] = 0.999 * memory[1] + 0.001 * slope * slope;
            *number -= speed * (memory[0] / early) / ((memory[1] / late).sqrt() + 1e-8);
        }
        // Only the direction counts, so its length stays 1.
        let size = length(&self.direction);
        self.direction.iter_mut().for_each(|v| *v /= size);
    }
}
