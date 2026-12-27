//! A small network that reads a day of measurements, keeps 16 numbers, and writes the day again.
use crate::dice::Dice;
use crate::sums::{add_some, pairs};
use crate::workers;

/// How many sensors, measurements in a day, and cells in the notebook.
pub const SENSORS: usize = 3;
pub const STEPS: usize = 48;
pub const CELLS: usize = 16;

/// A day: for every half hour, one number from each sensor.
pub type Day = Vec<[f32; SENSORS]>;

/// One notebook with its rules: a table for each of the four questions
/// "keep?", "write?", "show?" and "what?".
#[derive(Clone)]
struct Notebook {
    inputs: usize,
    rules: Vec<f32>,
}

/// What we must remember of one step, to find the slopes later.
struct Step {
    input: Vec<f32>,
    before: Vec<f32>,
    /// The answers to the four questions, for every cell.
    answers: [Vec<f32>; 4],
    notes: Vec<f32>,
}

fn squash(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Notebook {
    fn row(&self) -> usize {
        self.inputs + CELLS + 1
    }

    /// One step: read an input, and change the notes and what is shown of them.
    fn step(&self, input: &[f32], notes: &mut [f32], shown: &mut [f32]) -> Step {
        let all: Vec<f32> =
            input.iter().chain(shown.iter()).copied().chain([1.0]).collect();
        let before = notes.to_vec();
        let answers = [0, 1, 2, 3].map(|q| {
            let rules = self.rules[q * CELLS * self.row()..].chunks(self.row());
            let sums = rules.take(CELLS).map(|rule| pairs(rule, &all));
            sums.map(|s| if q == 3 { s.tanh() } else { squash(s) }).collect::<Vec<f32>>()
        });
        for k in 0..CELLS {
            notes[k] = answers[0][k] * notes[k] + answers[1][k] * answers[3][k];
            shown[k] = answers[2][k] * notes[k].tanh();
        }
        Step { input: all, before, answers, notes: notes.to_vec() }
    }

    /// The same step backwards: from the slopes of the results to those of rules and inputs.
    fn back(
        &self,
        s: &Step,
        notes: &mut [f32],
        shown: &mut [f32],
        slopes: &mut [f32],
    ) -> Vec<f32> {
        let mut inputs = vec![0.0; self.row()];
        let [keep, write, show, what] = &s.answers;
        for k in 0..CELLS {
            let open = s.notes[k].tanh();
            let note = notes[k] + shown[k] * show[k] * (1.0 - open * open);
            let pulls = [
                note * s.before[k] * keep[k] * (1.0 - keep[k]),
                note * what[k] * write[k] * (1.0 - write[k]),
                shown[k] * open * show[k] * (1.0 - show[k]),
                note * write[k] * (1.0 - what[k] * what[k]),
            ];
            for (q, pull) in pulls.into_iter().enumerate() {
                let rule = (q * CELLS + k) * self.row()..(q * CELLS + k + 1) * self.row();
                add_some(&mut slopes[rule.clone()], pull, &s.input);
                add_some(&mut inputs, pull, &self.rules[rule]);
            }
            notes[k] = note * keep[k];
        }
        shown.copy_from_slice(&inputs[self.inputs..self.inputs + CELLS]);
        inputs.truncate(self.inputs);
        inputs
    }
}

/// The reader, the writer, and a table that turns the writer's cells into measurements.
#[derive(Clone)]
pub struct Copier {
    reader: Notebook,
    writer: Notebook,
    out: Vec<f32>,
}

impl Copier {
    pub fn new(dice: &mut Dice) -> Copier {
        let mut table = |rows: usize, cols: usize| {
            let size = 1.0 / (cols as f32).sqrt();
            (0..rows).flat_map(|_| dice.like(&vec![size; cols])).collect::<Vec<f32>>()
        };
        let reader =
            Notebook { inputs: SENSORS, rules: table(4 * CELLS, SENSORS + CELLS + 1) };
        let writer = Notebook { inputs: CELLS, rules: table(4 * CELLS, 2 * CELLS + 1) };
        Copier { reader, writer, out: table(SENSORS, CELLS + 1) }
    }

    /// Read a day. What is left are the 16 numbers in the middle.
    pub fn read(&self, day: &Day) -> Vec<f32> {
        self.read_steps(day).1
    }

    fn read_steps(&self, day: &Day) -> (Vec<Step>, Vec<f32>) {
        let (mut notes, mut shown) = (vec![0.0; CELLS], vec![0.0; CELLS]);
        let steps =
            day.iter().map(|x| self.reader.step(x, &mut notes, &mut shown)).collect();
        (steps, shown)
    }

    /// Write a day from the 16 numbers.
    pub fn write(&self, middle: &[f32]) -> Day {
        self.write_steps(middle).1
    }

    fn write_steps(&self, middle: &[f32]) -> (Vec<(Step, Vec<f32>)>, Day) {
        let (mut notes, mut shown) = (vec![0.0; CELLS], vec![0.0; CELLS]);
        let (mut steps, mut day) = (vec![], vec![]);
        for _ in 0..STEPS {
            let step = self.writer.step(middle, &mut notes, &mut shown);
            let cells: Vec<f32> = shown.iter().copied().chain([1.0]).collect();
            let mut row = self.out.chunks(CELLS + 1).map(|rule| pairs(rule, &cells));
            day.push([0; SENSORS].map(|_| row.next().unwrap()));
            steps.push((step, cells));
        }
        (steps, day)
    }

    /// The slopes of all rules for one day: reader, writer, out.
    fn slopes(&self, day: &Day) -> (f32, Vec<f32>) {
        let (reading, middle) = self.read_steps(day);
        let (writing, copy) = self.write_steps(&middle);
        let mut r = vec![0.0; self.reader.rules.len()];
        let mut w = vec![0.0; self.writer.rules.len()];
        let mut o = vec![0.0; self.out.len()];
        let mut mistake = 0.0;
        let (mut notes, mut shown) = (vec![0.0; CELLS], vec![0.0; CELLS]);
        let mut middle_slopes = vec![0.0; CELLS];
        for t in (0..STEPS).rev() {
            let (step, cells) = &writing[t];
            for s in 0..SENSORS {
                let wrong = copy[t][s] - day[t][s];
                mistake += wrong * wrong / (STEPS * SENSORS) as f32;
                let rule = s * (CELLS + 1)..(s + 1) * (CELLS + 1);
                add_some(&mut o[rule.clone()], wrong, cells);
                add_some(&mut shown, wrong, &self.out[rule]);
            }
            let inputs = self.writer.back(step, &mut notes, &mut shown, &mut w);
            add_some(&mut middle_slopes, 1.0, &inputs);
        }
        let (mut notes, mut shown) = (vec![0.0; CELLS], middle_slopes);
        for step in reading.iter().rev() {
            self.reader.back(step, &mut notes, &mut shown, &mut r);
        }
        (mistake, [r, w, o].concat())
    }

    /// Learn from days. The steps are those of Adam, as in `finder.rs`.
    pub fn learn(&mut self, steps: i32, mut days: impl FnMut() -> Vec<Day>) {
        let size = self.reader.rules.len() + self.writer.rules.len() + self.out.len();
        let mut memory = vec![[0.0f32; 2]; size];
        for step in 1..=steps {
            let days = days();
            let results = workers::for_each(&days, |day| self.slopes(day));
            let mut slopes = vec![0.0; size];
            results
                .iter()
                .for_each(|(_, s)| add_some(&mut slopes, 1.0 / days.len() as f32, s));
            // One very steep place must not throw us far away.
            let steep = pairs(&slopes, &slopes).sqrt().max(1.0);
            let speed = 0.004 * (1.0 - step as f32 / steps as f32).max(0.05);
            let (early, late) = (1.0 - 0.9f32.powi(step), 1.0 - 0.999f32.powi(step));
            let numbers = self
                .reader
                .rules
                .iter_mut()
                .chain(&mut self.writer.rules)
                .chain(&mut self.out);
            for ((number, m), slope) in numbers.zip(&mut memory).zip(&slopes) {
                let slope = slope / steep;
                *m = [0.9 * m[0] + 0.1 * slope, 0.999 * m[1] + 0.001 * slope * slope];
                *number -= speed * (m[0] / early) / ((m[1] / late).sqrt() + 1e-8);
            }
            if step % (steps / 5) == 0 {
                let mistake = results.iter().map(|r| r.0).sum::<f32>() / days.len() as f32;
                println!("{step:>6}   {mistake:.4}");
            }
        }
    }
}

#[test]
fn the_slopes_are_right() {
    let mut dice = Dice(2);
    let mut copier = Copier::new(&mut dice);
    let day: Day =
        (0..STEPS).map(|t| [0.3, (t as f32 / 5.0).sin(), 0.1 * (t % 3) as f32]).collect();
    let (_, slopes) = copier.slopes(&day);
    let mistake = |c: &Copier| {
        let copy = c.write(&c.read(&day));
        let wrong =
            copy.iter().flatten().zip(day.iter().flatten()).map(|(a, b)| (a - b) as f64);
        wrong.map(|w| w * w / 2.0).sum::<f64>()
    };
    // Change one rule a little, both ways, and see whether the mistake moves as the slope says.
    for place in [0, 5, 130, 700] {
        copier.reader.rules[place] += 0.01;
        let up = mistake(&copier);
        copier.reader.rules[place] -= 0.02;
        let down = mistake(&copier);
        copier.reader.rules[place] += 0.01;
        let measured = ((up - down) / 0.02) as f32;
        assert!(
            (measured - slopes[place]).abs() < 0.02 + 0.05 * measured.abs(),
            "{place}: {measured} {}",
            slopes[place]
        );
    }
}
