//! A pump, an alarm, and the question why it went off.
use crate::dice::Dice;
use crate::lstm::{CELLS, Copier, Day, SENSORS, STEPS};
use crate::sums::{add_some, length, pairs};
use crate::workers;

/// What can go wrong. A fault lasts from half hour 20 to 27.
/// The number is the sensor that shows it: 0 is the load, 1 the temperature, 2 the vibration.
const FAULTS: [(&str, usize); 4] = [
    ("hot without load", 1),
    ("shaking", 2),
    ("stuck thermometer", 1),
    ("load drops out", 0),
];
const HOURS: std::ops::Range<usize> = 20..28;

/// A day of the pump, and the same day with a fault.
fn day(dice: &mut Dice, fault: Option<usize>) -> (Day, Day) {
    let mut any = |from: f32, to: f32| from + (to - from) * dice.roll(1000) as f32 / 1000.0;
    // The load is low at night and has a hill during the day, not always at the same hour.
    let (height, middle, width) = (any(0.6, 1.2), any(20.0, 30.0), any(5.0, 9.0));
    let mut warm = 0.0;
    let mut healthy = vec![];
    for t in 0..STEPS {
        let load =
            height * (-((t as f32 - middle) / width).powi(2)).exp() + any(-0.03, 0.03);
        // The pump gets warm slowly, and cools down slowly.
        warm += 0.25 * (load - warm);
        healthy.push([load, warm + any(-0.03, 0.03), 0.5 * load + any(-0.05, 0.05)]);
    }
    let mut sick = healthy.clone();
    for t in HOURS {
        match fault {
            Some(0) => sick[t][1] += 0.6,
            Some(1) => sick[t][2] += any(-0.7, 0.7),
            Some(2) => sick[t][1] = healthy[HOURS.start][1],
            Some(3) => sick[t][0] = 0.0,
            _ => {}
        }
    }
    (healthy, sick)
}

/// The mistake in the copy: for each half hour, for each sensor.
fn mistakes(day: &Day, copy: &Day) -> Vec<[f32; SENSORS]> {
    let one = |(a, b): (&[f32; SENSORS], &[f32; SENSORS])| {
        let mut m = [0.0; SENSORS];
        (0..SENSORS).for_each(|s| m[s] = (a[s] - b[s]) * (a[s] - b[s]));
        m
    };
    day.iter().zip(copy).map(one).collect()
}

fn average(m: &[[f32; SENSORS]]) -> f32 {
    m.iter().flatten().sum::<f32>() / (m.len() * SENSORS) as f32
}

/// A trained copier, and what is usual for it.
struct Watch {
    copier: Copier,
    /// A day with a larger mistake than this raises the alarm.
    limit: f32,
    /// The average of each cell on normal days, and how far it usually is from that.
    average: Vec<f32>,
    spread: Vec<f32>,
}

impl Watch {
    fn train() -> Watch {
        let mut dice = Dice(8);
        let mut copier = Copier::new(&mut dice);
        println!("  step   mistake");
        copier.learn(3000, || (0..32).map(|_| day(&mut dice, None).0).collect());
        // 400 new normal days show what is usual. Four of them may lie above the limit.
        let days: Vec<Day> = (0..400).map(|_| day(&mut dice, None).0).collect();
        let middles = workers::for_each(&days, |d| copier.read(d));
        let mut all: Vec<f32> = days
            .iter()
            .zip(&middles)
            .map(|(d, m)| average(&mistakes(d, &copier.write(m))))
            .collect();
        all.sort_by(f32::total_cmp);
        let column = |k: usize| middles.iter().map(move |m| m[k]);
        let average: Vec<f32> =
            (0..CELLS).map(|k| column(k).sum::<f32>() / 400.0).collect();
        let far =
            |k: usize| column(k).map(|v| (v - average[k]).powi(2)).sum::<f32>() / 400.0;
        let spread = (0..CELLS).map(|k| far(k).sqrt()).collect();
        Watch { copier, limit: all[395], average, spread }
    }

    /// How far is each cell from its average, measured in usual distances?
    fn odd(&self, middle: &[f32]) -> Vec<f32> {
        let cells = middle.iter().zip(self.average.iter().zip(&self.spread));
        cells.map(|(v, (a, s))| (v - a).abs() / s).collect()
    }

    /// Write the day from this middle. The mistake in the hours of the fault, and in the others.
    fn judge(&self, day: &Day, middle: &[f32]) -> [f32; 3] {
        let m = mistakes(day, &self.copier.write(middle));
        let others = [&m[..HOURS.start], &m[HOURS.end..]].concat();
        [average(&m), average(&m[HOURS]), average(&others)]
    }
}

pub fn alarm() {
    let watch = Watch::train();
    println!("the alarm goes off above {:.4}\n", watch.limit);
    let mut dice = Dice(1234);
    println!("                     alarm     right sensor   cells out of range");
    let mut faults = vec![];
    for (f, (name, sensor)) in FAULTS.iter().enumerate() {
        let days: Vec<(Day, Day)> = (0..200).map(|_| day(&mut dice, Some(f))).collect();
        let (mut alarms, mut right, mut out) = (0, 0, 0);
        for (_, sick) in &days {
            let middle = watch.copier.read(sick);
            let m = mistakes(sick, &watch.copier.write(&middle));
            alarms += (average(&m) > watch.limit) as usize;
            let of_sensor = |s: usize| m.iter().map(|row| row[s]).sum::<f32>();
            let worst = (0..SENSORS).max_by(|&a, &b| of_sensor(a).total_cmp(&of_sensor(b)));
            right += (worst == Some(*sensor)) as usize;
            out += watch.odd(&middle).iter().filter(|o| **o > 3.0).count();
        }
        println!(
            "{name:<18} {alarms:>3} of 200 {right:>8} of 200 {:>12.1} of {CELLS}",
            out as f32 / 200.0
        );
        faults.push(days);
    }

    println!(
        "\nmistake x 10000 with a changed middle      whole day   fault hours   other hours"
    );
    let days: Vec<&(Day, Day)> = faults.iter().flatten().collect();
    // Each of these takes the middle of the sick day and of the healthy one, and changes the first.
    type Change<'a> = &'a (dyn Fn(&mut [f32], &[f32], usize) + Sync);
    let odd_cells = |middle: &[f32]| crate::best_first(&watch.odd(middle));
    let tries: [(&str, Change); 5] = [
        ("nothing changed", &|_, _, _| {}),
        ("the 3 oddest cells to their average", &|m, _, _| {
            odd_cells(m)[..3].iter().for_each(|&k| m[k] = watch.average[k])
        }),
        ("3 random cells to their average", &|m, _, i| {
            let mut dice = Dice(i as u64 + 1);
            let mut order: Vec<usize> = (0..CELLS).collect();
            for _ in 0..3 {
                let k = order.swap_remove(dice.roll(order.len()));
                m[k] = watch.average[k];
            }
        }),
        ("3 oddest cells from the healthy day", &|m, h, _| {
            odd_cells(m)[..3].iter().for_each(|&k| m[k] = h[k])
        }),
        ("all cells from the healthy day", &|m, h, _| m.copy_from_slice(h)),
    ];
    let numbers: Vec<usize> = (0..days.len()).collect();
    for (name, change) in tries {
        let rows = workers::for_each(&numbers, |&i| {
            let (healthy, sick) = days[i];
            let mut middle = watch.copier.read(sick);
            change(&mut middle, &watch.copier.read(healthy), i);
            watch.judge(sick, &middle)
        });
        let cell = |k: usize| {
            10_000.0 * rows.iter().map(|r| r[k]).sum::<f32>() / rows.len() as f32
        };
        println!("{name:<38} {:>13.0} {:>13.0} {:>13.0}", cell(0), cell(1), cell(2));
    }
    kinds(&watch, &faults, &mut dice);
}

/// One day with the fault "hot without load": the temperature, and two copies of it.
pub fn alarm_day() {
    let watch = Watch::train();
    let (healthy, sick) = day(&mut Dice(77), Some(0));
    let copy = watch.copier.write(&watch.copier.read(&sick));
    let should = watch.copier.write(&watch.copier.read(&healthy));
    println!("\nhalf hour   measured   copy   copy from the healthy middle");
    for t in 0..STEPS {
        println!("{t:>9} {:>10.2} {:>6.2} {:>9.2}", sick[t][1], copy[t][1], should[t][1]);
    }
}

/// Can the 16 cells tell which fault it was? For each fault we take the average change that it
/// makes to the cells, on the first 100 days, and test on the other 100.
fn kinds(watch: &Watch, faults: &[Vec<(Day, Day)>], dice: &mut Dice) {
    let change = |(healthy, sick): &(Day, Day)| {
        let mut change = watch.copier.read(sick);
        add_some(&mut change, -1.0, &watch.copier.read(healthy));
        // Cells that always move a lot must not drown the others.
        change.iter().zip(&watch.spread).map(|(c, s)| c / s).collect::<Vec<f32>>()
    };
    let changes: Vec<Vec<Vec<f32>>> =
        faults.iter().map(|days| workers::for_each(days, change)).collect();
    let arrow = |days: &[&Vec<f32>]| {
        let mut sum = vec![0.0; CELLS];
        days.iter().for_each(|d| add_some(&mut sum, 1.0 / days.len() as f32, d));
        sum
    };
    let right = |arrows: &[Vec<f32>]| {
        let mut right = 0;
        for (f, days) in changes.iter().enumerate() {
            for d in &days[100..] {
                let fit = |a: &Vec<f32>| pairs(a, d) / (length(a) * length(d));
                let best = (0..arrows.len())
                    .max_by(|&a, &b| fit(&arrows[a]).total_cmp(&fit(&arrows[b])));
                right += (best == Some(f)) as usize;
            }
        }
        right
    };
    let arrows: Vec<Vec<f32>> =
        changes.iter().map(|d| arrow(&d[..100].iter().collect::<Vec<_>>())).collect();
    println!(
        "\nwhich fault? by the change in all 16 cells: {} of 400 right",
        right(&arrows)
    );
    // The dull twin: the same, with the names of the faults mixed up.
    let all: Vec<&Vec<f32>> = changes.iter().flat_map(|d| &d[..100]).collect();
    let mixed: Vec<usize> = (0..20)
        .map(|_| {
            let some =
                |_| arrow(&(0..100).map(|_| all[dice.roll(all.len())]).collect::<Vec<_>>());
            right(&(0..FAULTS.len()).map(some).collect::<Vec<_>>())
        })
        .collect();
    println!(
        "with mixed-up names, 20 tries: {} on average, at most {}",
        mixed.iter().sum::<usize>() / 20,
        mixed.iter().max().unwrap()
    );
}
