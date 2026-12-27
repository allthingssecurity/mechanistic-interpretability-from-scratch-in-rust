//! The arithmetic of the model: long rows of small sums.

/// A table of numbers from the model file, row after row. Each number
/// is stored in 16 bits, which is half of an `f32`.
pub struct Table {
    pub rows: usize,
    pub cols: usize,
    pub numbers: Vec<u16>,
}

impl Table {
    pub fn row(&self, r: usize) -> &[u16] {
        &self.numbers[r * self.cols..(r + 1) * self.cols]
    }
}

/// The missing half of the `f32` is filled with zeros.
pub fn widen(half: u16) -> f32 {
    f32::from_bits((half as u32) << 16)
}

/// Put every list in `x` through the table. A row and a list are multiplied
/// pair by pair and added up, and each row gives one number of the answer.
/// It works on four rows and four lists at a time, because that is faster.
pub fn through(table: &Table, x: &[f32]) -> Vec<f32> {
    let (rows, lists) = (table.rows, x.len() / table.cols);
    let list = |t: usize| &x[t * table.cols..(t + 1) * table.cols];
    let mut out = vec![0.0; lists * rows];
    for r in (0..rows).step_by(4) {
        // At the end there may be fewer than four left. Then the last one is repeated.
        let four_rows = [0, 1, 2, 3].map(|i| table.row((r + i).min(rows - 1)));
        for t in (0..lists).step_by(4) {
            let four_lists = [0, 1, 2, 3].map(|i| list((t + i).min(lists - 1)));
            let sums = sixteen_sums(four_rows, four_lists);
            for a in 0..4.min(rows - r) {
                for b in 0..4.min(lists - t) {
                    out[(t + b) * rows + r + a] = sums[a][b];
                }
            }
        }
    }
    out
}

/// The sums of four rows with four lists, side by side. The length of a row
/// can be divided by four in every table of this model.
fn sixteen_sums(rows: [&[u16]; 4], lists: [&[f32]; 4]) -> [[f32; 4]; 4] {
    let n = rows[0].len() / 4;
    let rows = rows.map(|r| &r.as_chunks::<4>().0[..n]);
    let lists = lists.map(|l| &l.as_chunks::<4>().0[..n]);
    let mut sums = [[[0.0; 4]; 4]; 4];
    for j in 0..n {
        let x = lists.map(|l| l[j]);
        for (row, line) in rows.iter().zip(&mut sums) {
            let w = row[j].map(widen);
            for (x, sum) in x.iter().zip(line) {
                for i in 0..4 {
                    sum[i] = add_product(sum[i], w[i], x[i]);
                }
            }
        }
    }
    sums.map(|line| line.map(|s| s[0] + s[1] + s[2] + s[3]))
}

/// `sum + a * b`, in one step on processors that have such a step.
#[inline(always)]
fn add_product(sum: f32, a: f32, b: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, sum)
    } else {
        sum + a * b
    }
}

/// Bring a list to a standard size, then multiply each number by its own weight.
pub fn even_out(list: &[f32], weights: &[f32]) -> Vec<f32> {
    let mean_square = list.iter().map(|v| v * v).sum::<f32>() / list.len() as f32;
    let scale = 1.0 / (mean_square + 1e-6).sqrt();
    list.iter().zip(weights).map(|(v, w)| w * (v * scale)).collect()
}

/// Turn scores into shares that add up to 1. One point more in the score
/// makes a share about 2.7 times as large.
pub fn shares(scores: &[f32]) -> Vec<f32> {
    let best = scores.iter().copied().fold(f32::MIN, f32::max);
    let sizes: Vec<f32> = scores.iter().map(|s| (s - best).exp()).collect();
    let total: f32 = sizes.iter().sum();
    sizes.iter().map(|size| size / total).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_with_leftover_rows_and_lists() {
        let number = |i: usize| (i % 7) as f32 - 3.0;
        let half = |v: f32| (v.to_bits() >> 16) as u16;
        let (rows, cols, lists) = (6, 8, 5);
        let table = Table {
            rows,
            cols,
            numbers: (0..rows * cols).map(|i| half(number(i))).collect(),
        };
        let x: Vec<f32> = (0..lists * cols).map(|i| number(i * 3)).collect();
        let out = through(&table, &x);
        for t in 0..lists {
            for r in 0..rows {
                let sum: f32 =
                    (0..cols).map(|c| number(r * cols + c) * x[t * cols + c]).sum();
                assert_eq!(out[t * rows + r], sum);
            }
        }
    }

    #[test]
    fn shares_add_up() {
        let s = shares(&[3.0, 2.0, 0.0]);
        assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((s[0] / s[1] - std::f32::consts::E).abs() < 0.001);
    }
}
