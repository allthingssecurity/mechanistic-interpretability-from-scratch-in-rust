//! "a" or "an": does the model choose the small word for the word that comes after it?
use crate::model::{LAYERS, WIDTH};
use crate::{Window, workers};

/// What we find out about one job.
struct Row {
    name: String,
    /// How far is "an" ahead of "a" after "is"?
    lead: f32,
    /// The place of the job among the guesses after "is a" or "is an".
    then: usize,
    /// Its best place at the word "is", read halfway in the upper half of the model.
    halfway: usize,
    /// The same two places for another job from the list.
    other_then: usize,
    other_halfway: usize,
}

impl Window {
    pub fn jobs(&self) -> Result<(), String> {
        let file = std::fs::read_to_string("data/jobs.txt").map_err(|e| e.to_string())?;
        for part in file.split("\n\n") {
            let (small, lines) = part.split_once('\n').unwrap();
            let jobs: Vec<(&str, &str)> =
                lines.lines().filter_map(|l| l.split_once('|')).collect();
            let numbers: Vec<usize> = (0..jobs.len()).collect();
            let rows = workers::for_each(&numbers, |&i| {
                self.job(jobs[i], small, jobs[(i + 7) % jobs.len()].1)
            });
            println!(
                "                          place after {:<10} place at \"is\"",
                format!("\"{small}\"")
            );
            println!("job            lead of an    job   other job    job   other job");
            for r in &rows {
                println!(
                    "{:<14} {:>10.1} {:>6} {:>11} {:>6} {:>11}",
                    r.name, r.lead, r.then, r.other_then, r.halfway, r.other_halfway
                );
            }
            let ahead = rows.iter().filter(|r| r.lead > 0.0).count();
            let average = rows.iter().map(|r| r.lead).sum::<f32>() / rows.len() as f32;
            let ten =
                |place: fn(&Row) -> usize| rows.iter().filter(|r| place(r) <= 10).count();
            println!(
                "\"an\" is ahead in {ahead} of {}, average lead {average:.1}",
                rows.len()
            );
            println!(
                "after \"{small}\", the job is among the first 10 in {} cases, the other job in {}\n",
                ten(|r| r.then),
                ten(|r| r.other_then)
            );
        }
        Ok(())
    }

    fn job(&self, (what, job): (&str, &str), small: &str, other: &str) -> Row {
        let id = |word: &str| self.tokens.cut(&format!(" {word}"))[0];
        let place = |scores: &[f32], word: &str| {
            let score = scores[id(word) as usize];
            scores.iter().filter(|s| **s > score).count() + 1
        };
        let question = format!("Someone who {what} is");
        let ids = self.tokens.cut(&question);
        let scores = self.model.run(&ids);
        let then = self.model.run(&self.tokens.cut(&format!("{question} {small}")));
        let halfway: Vec<Vec<f32>> = self.record(&ids)[LAYERS / 2..]
            .iter()
            .map(|lists| self.model.scores(&lists[lists.len() - WIDTH..]))
            .collect();
        let best = |word| halfway.iter().map(|scores| place(scores, word)).min().unwrap();
        Row {
            name: job.to_string(),
            lead: scores[id("an") as usize] - scores[id("a") as usize],
            then: place(&then, job),
            halfway: best(job),
            other_then: place(&then, other),
            other_halfway: best(other),
        }
    }
}
