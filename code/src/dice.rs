//! Random numbers for the dull twins.
use crate::sums::length;

/// Random numbers that are the same in every run.
pub struct Dice(pub u64);

impl Dice {
    /// A random number from 0 to `sides` - 1.
    pub fn roll(&mut self, sides: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % sides
    }

    /// A list of random numbers, as long as `list` is.
    pub fn like(&mut self, list: &[f32]) -> Vec<f32> {
        // Twelve dice added up give a bell curve around zero.
        let mut bell =
            || (0..12).map(|_| self.roll(1000) as f32 / 1000.0).sum::<f32>() - 6.0;
        let random: Vec<f32> = list.iter().map(|_| bell()).collect();
        let scale = length(list) / length(&random);
        random.iter().map(|v| v * scale).collect()
    }
}

#[test]
fn a_random_list_has_the_same_length() {
    let list = Dice(1).like(&[3.0, 4.0, 0.0, 0.0]);
    assert!((length(&list) - 5.0).abs() < 1e-4);
}
