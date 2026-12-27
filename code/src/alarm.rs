//! Strange days on a motorway, and why they are strange.
use crate::best_first;
use crate::dice::Dice;
use crate::lstm::{CELLS, Copier, Day};

/// A day from `data/traffic.txt`. The numbers are cars in one hour, 0 is 3,000 cars and 1 is 6,000.
struct Date {
    date: String,
    weekday: String,
    special: String,
    cars: Day,
}

/// The holidays on which most people don't go to work.
const BIG: [&str; 6] =
    ["New", "Memorial", "Independence", "Labor", "Thanksgiving", "Christmas"];

impl Date {
    fn is_ordinary(&self) -> bool {
        self.special == "-"
    }
    fn is_big(&self) -> bool {
        BIG.iter().any(|name| self.special.starts_with(name))
    }
    fn is_working_day(&self) -> bool {
        self.is_ordinary() && self.weekday != "Sat" && self.weekday != "Sun"
    }
    /// The network learns from the days before 2017, and is tested on those after.
    fn is_old(&self) -> bool {
        self.date.as_str() < "2017"
    }
}

fn dates() -> Result<Vec<Date>, String> {
    let text = std::fs::read_to_string("data/traffic.txt").map_err(|e| e.to_string())?;
    let date = |line: &str| {
        let mut words = line.split(' ').map(str::to_string);
        let mut next = || words.next().ok_or("a line in data/traffic.txt is too short");
        let (date, weekday, special) = (next()?, next()?, next()?);
        let cars = words.map(|w| w.parse::<f32>().map(|n| n / 3000.0 - 1.0));
        let cars = cars.collect::<Result<Day, _>>().map_err(|e| e.to_string())?;
        Ok(Date { date, weekday, special, cars })
    };
    text.lines().filter(|l| !l.starts_with('#')).map(date).collect()
}

/// Cars from 5 to 9 in the morning, in one hour, on average.
fn morning(day: &Day) -> f32 {
    day[5..9].iter().map(|n| (n + 1.0) * 3000.0).sum::<f32>() / 4.0
}

fn mistake(day: &Day, copy: &Day) -> f32 {
    day.iter().zip(copy).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / day.len() as f32
}

/// The number that has this part of the others below it.
fn at(part: f32, numbers: impl Iterator<Item = f32>) -> f32 {
    let mut all: Vec<f32> = numbers.collect();
    all.sort_by(f32::total_cmp);
    all[(all.len() as f32 * part) as usize]
}

/// A trained copier, and what is usual for it.
struct Watch {
    copier: Copier,
    /// The usual value of each cell on working days and on Sundays.
    work: Vec<f32>,
    sunday: Vec<f32>,
    /// Two of three working days are no further from the usual value than this.
    spread: Vec<f32>,
    /// Two of 100 old days are above these limits.
    copy_limit: f32,
    cell_limit: f32,
    /// The cells, sorted by what they do to the mornings of old Sundays.
    order: Vec<usize>,
}

impl Watch {
    fn train(dates: &[Date], seed: u64, talk: bool) -> Watch {
        let old: Vec<&Date> =
            dates.iter().filter(|d| d.is_ordinary() && d.is_old()).collect();
        let mut dice = Dice(seed);
        let mut copier = Copier::new(&mut dice);
        if talk {
            println!("{} ordinary days to learn from\n  step   mistake", old.len());
        }
        copier.learn(3000, talk, || {
            (0..32).map(|_| old[dice.roll(old.len())].cars.clone()).collect()
        });

        let middles =
            |days: &[&Date]| days.iter().map(|d| copier.read(&d.cars)).collect::<Vec<_>>();
        let working: Vec<&Date> =
            old.iter().filter(|d| d.is_working_day()).copied().collect();
        let sundays: Vec<&Date> =
            old.iter().filter(|d| d.weekday == "Sun").copied().collect();
        let (on_work, on_sunday) = (middles(&working), middles(&sundays));
        let usual = |m: &[Vec<f32>], k: usize| at(0.5, m.iter().map(|m| m[k]));
        let work: Vec<f32> = (0..CELLS).map(|k| usual(&on_work, k)).collect();
        let sunday = (0..CELLS).map(|k| usual(&on_sunday, k)).collect();
        let far = |k: usize| at(0.67, on_work.iter().map(|m| (m[k] - work[k]).abs()));
        let spread = (0..CELLS).map(|k| far(k).max(0.02)).collect();

        let mut watch = Watch {
            copier,
            work,
            sunday,
            spread,
            copy_limit: 0.0,
            cell_limit: 0.0,
            order: vec![],
        };
        watch.copy_limit = at(0.98, old.iter().map(|d| watch.copy_mistake(d)));
        watch.cell_limit = at(0.98, working.iter().map(|d| watch.oddest(d).1));
        let work = &watch.work;
        let gain =
            |k: usize| sundays.iter().map(|d| morning(&watch.clamped(d, &[k], work))).sum();
        watch.order = best_first(&(0..CELLS).map(gain).collect::<Vec<f32>>());
        watch
    }

    fn copy_mistake(&self, d: &Date) -> f32 {
        mistake(&d.cars, &self.clamped(d, &[], &self.work))
    }

    /// How far is each cell from its value on working days, measured in usual distances?
    fn odd(&self, d: &Date) -> Vec<f32> {
        let middle = self.copier.read(&d.cars);
        (0..CELLS).map(|k| (middle[k] - self.work[k]).abs() / self.spread[k]).collect()
    }

    fn oddest(&self, d: &Date) -> (usize, f32) {
        let odd = self.odd(d);
        let k = best_first(&odd)[0];
        (k, odd[k])
    }

    /// Read a day, hold some cells at the given values, and write the day.
    fn clamped(&self, d: &Date, cells: &[usize], values: &[f32]) -> Day {
        let mut middle = self.copier.read(&d.cars);
        cells.iter().for_each(|&k| middle[k] = values[k]);
        self.copier.write(&middle)
    }
}

/// The start that the book uses. It is seventh of the twelve in `twelve`.
const SEED: u64 = 12;

/// Which days raise the alarm?
pub fn alarm() -> Result<(), String> {
    let dates = dates()?;
    let watch = Watch::train(&dates, SEED, true);
    let new: Vec<&Date> = dates.iter().filter(|d| !d.is_old()).collect();
    // The simple way, without a network: how far is a day from the average working day?
    let working: Vec<&Date> =
        dates.iter().filter(|d| d.is_old() && d.is_working_day()).collect();
    let hour =
        |h: usize| working.iter().map(|d| d.cars[h]).sum::<f32>() / working.len() as f32;
    let average: Day = (0..24).map(hour).collect();
    let simple_limit = at(0.98, working.iter().map(|d| mistake(&d.cars, &average)));

    println!("\n2017 and 2018          days   bad copy   odd cell   far from average");
    let count = |name: &str, group: &dyn Fn(&Date) -> bool| {
        let group: Vec<&&Date> = new.iter().filter(|d| group(d)).collect();
        let bad = group.iter().filter(|d| watch.copy_mistake(d) > watch.copy_limit).count();
        let odd = group.iter().filter(|d| watch.oddest(d).1 > watch.cell_limit).count();
        let far =
            group.iter().filter(|d| mistake(&d.cars, &average) > simple_limit).count();
        println!("{name:<22} {:>4} {bad:>10} {odd:>10} {far:>18}", group.len());
    };
    count("ordinary working days", &|d| d.is_working_day());
    count("big holidays", &|d| d.is_big());
    count("other special days", &|d| !d.is_ordinary() && !d.is_big());

    println!("\nworst copies among the working days");
    let mut worst: Vec<&&Date> = new.iter().filter(|d| d.is_working_day()).collect();
    worst.sort_by(|a, b| watch.copy_mistake(b).total_cmp(&watch.copy_mistake(a)));
    worst[..3].iter().for_each(|d| println!("  {} {}", d.date, d.weekday));
    println!("working days with an odd cell");
    let odd =
        new.iter().filter(|d| d.is_working_day() && watch.oddest(d).1 > watch.cell_limit);
    odd.for_each(|d| println!("  {} {}   cell {}", d.date, d.weekday, watch.oddest(d).0));
    Ok(())
}

/// The cells on working days, on Sundays, and on the big holidays.
pub fn cells() -> Result<(), String> {
    let dates = dates()?;
    let watch = Watch::train(&dates, SEED, false);
    println!("cell   working day   usual distance   Sunday");
    for k in 0..CELLS {
        println!(
            "{k:>4} {:>13.2} {:>16.2} {:>8.2}",
            watch.work[k], watch.spread[k], watch.sunday[k]
        );
    }
    println!(
        "\n                                   oddest cell   usual distances away   (limit {:.1})",
        watch.cell_limit
    );
    for d in dates.iter().filter(|d| !d.is_old() && !d.is_ordinary()) {
        let (k, far) = watch.oddest(d);
        let mark = if far > watch.cell_limit { "alarm" } else { "" };
        let name: String = d.special.replace('_', " ").chars().take(25).collect();
        println!("{} {} {name:<25} {k:>5} {far:>22.1}   {mark}", d.date, d.weekday);
    }
    Ok(())
}

/// The morning traffic in the copies of some days, with one cell after the other clamped.
struct Mornings {
    seen: f32,
    copy: f32,
    /// For every cell, in the order of the watch.
    clamped: Vec<f32>,
    all: f32,
}

fn mornings(watch: &Watch, days: &[&Date], values: &[f32]) -> Mornings {
    let average = |f: &dyn Fn(&Date) -> f32| {
        days.iter().map(|d| f(d)).sum::<f32>() / days.len() as f32
    };
    let with = |cells: &[usize]| average(&|d| morning(&watch.clamped(d, cells, values)));
    Mornings {
        seen: average(&|d| morning(&d.cars)),
        copy: with(&[]),
        clamped: watch.order.iter().map(|&k| with(&[k])).collect(),
        all: with(&watch.order),
    }
}

fn big_and_working(dates: &[Date]) -> [Vec<&Date>; 2] {
    let new = || dates.iter().filter(|d| !d.is_old());
    [new().filter(|d| d.is_big()).collect(), new().filter(|d| d.is_working_day()).collect()]
}

/// Clamp single cells on holidays to what is usual on working days, and the other way round.
pub fn clamp() -> Result<(), String> {
    let dates = dates()?;
    let watch = Watch::train(&dates, SEED, false);
    let [big, working] = big_and_working(&dates);
    let holiday = mornings(&watch, &big, &watch.work);
    let ordinary = mornings(&watch, &working, &watch.sunday);
    println!("cars in an hour, 5 to 9 in the morning");
    println!("                    10 holidays,     431 working days,");
    println!("                    cell as on a     cell as on a");
    println!("                    working day      Sunday");
    let line = |name: &str, a: f32, b: f32| println!("{name:<16} {a:>12.0} {b:>16.0}");
    line("counted", holiday.seen, ordinary.seen);
    line("copy", holiday.copy, ordinary.copy);
    for (i, k) in watch.order.iter().enumerate() {
        line(&format!("cell {k} clamped"), holiday.clamped[i], ordinary.clamped[i]);
    }
    line("all clamped", holiday.all, ordinary.all);
    Ok(())
}

/// One day by the hour: what was counted, the copy, and the copy with the first cell clamped.
pub fn by_the_hour(date: &str) -> Result<(), String> {
    let dates = dates()?;
    let day =
        dates.iter().find(|d| d.date == date).ok_or(format!("{date} isn't in the file"))?;
    let watch = Watch::train(&dates, SEED, false);
    let copy = watch.clamped(day, &[], &watch.work);
    let clamped = watch.clamped(day, &watch.order[..1], &watch.work);
    println!("hour   counted     copy   cell {} clamped", watch.order[0]);
    for h in 0..24 {
        let [a, b, c] = [&day.cars, &copy, &clamped].map(|d| (d[h] + 1.0) * 3000.0);
        println!("{h:>4} {a:>9.0} {b:>8.0} {c:>16.0}");
    }
    Ok(())
}

/// Is it luck? Twelve networks from twelve random starts.
pub fn twelve() -> Result<(), String> {
    let dates = dates()?;
    let [big, _] = big_and_working(&dates);
    println!("         holidays        cars in the morning of a holiday");
    println!("start    with alarm      copy   best cell clamped   other cells, average");
    for seed in 1..=12 {
        let watch = Watch::train(&dates, seed, false);
        let alarms = big.iter().filter(|d| watch.oddest(d).1 > watch.cell_limit).count();
        let m = mornings(&watch, &big, &watch.work);
        let others = m.clamped[1..].iter().sum::<f32>() / (CELLS - 1) as f32;
        println!(
            "{seed:>5} {alarms:>7} of 10 {:>9.0} {:>19.0} {others:>22.0}",
            m.copy, m.clamped[0]
        );
    }
    Ok(())
}

#[test]
fn every_day_has_24_hours() {
    let dates = dates().unwrap();
    assert_eq!(dates.len(), 1491);
    assert!(dates.iter().all(|d| d.cars.len() == 24));
    assert_eq!(dates.iter().filter(|d| !d.is_old() && d.is_big()).count(), 10);
}
