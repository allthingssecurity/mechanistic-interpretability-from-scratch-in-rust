//! Hold one feature at a fixed strength while the model works.
use crate::features::{LAYER, Trained};
use crate::model::{Place, WIDTH};
use crate::push::BEGINNINGS;
use crate::sums::{add_some, shares};
use crate::texts::pick;
use crate::{Window, best_first, workers};

impl Window {
    /// Run the model with one feature held at `strength`, at every token but the first.
    pub fn run_clamped(
        &self,
        ids: &[u32],
        trained: &Trained,
        feature: usize,
        strength: f32,
    ) -> Vec<f32> {
        self.model.run_with(ids, &mut |place, lists| {
            if place != Place::After(LAYER) {
                return;
            }
            let active = trained.take_apart(&lists[WIDTH..]);
            for (list, active) in lists.chunks_mut(WIDTH).skip(1).zip(&active) {
                // How strong is the feature now? We add only what is missing.
                let now = active.iter().find(|(f, _)| *f == feature).map_or(0.0, |a| a.1);
                let direction = &trained.finder.features[feature].direction;
                add_some(list, (strength - now) / trained.scale, direction);
            }
        })
    }

    /// Write on with a clamped feature. The best guess always wins.
    pub fn clamp(
        &self,
        name: &str,
        feature: usize,
        strength: f32,
        count: usize,
        text: &str,
    ) -> Result<(), String> {
        let trained = Trained::read(name)?;
        if feature >= trained.finder.features.len() {
            return Err(format!("there is no feature {feature}"));
        }
        let mut ids = self.tokens.cut(text);
        for _ in 0..count {
            let scores = self.run_clamped(&ids, &trained, feature, strength);
            ids.push(best_first(&scores)[0] as u32);
        }
        println!(
            "{feature} at {strength}: {}",
            self.tokens.text(&ids).replace('\n', " / ")
        );
        Ok(())
    }

    /// How strong is one feature at each word of a text, without any clamp?
    pub fn active(&self, name: &str, feature: usize, text: &str) -> Result<(), String> {
        let trained = Trained::read(name)?;
        let ids = self.tokens.cut(text);
        let lists = self.model.lists(&ids, LAYER + 1, &mut |_, _| {});
        for (id, active) in ids[1..].iter().zip(trained.take_apart(&lists[WIDTH..])) {
            let now = active.iter().find(|(f, _)| *f == feature).map_or(0.0, |a| a.1);
            println!("{now:.2} {}", self.tokens.text(&[*id]));
        }
        Ok(())
    }

    /// Clamp a feature at six beginnings. What share do these words get then, all together?
    /// The dull twins are 20 other features at the same strength.
    pub fn clamp_test(
        &self,
        name: &str,
        feature: usize,
        strength: f32,
        words: &[&str],
    ) -> Result<(), String> {
        let trained = Trained::read(name)?;
        let words: Vec<usize> =
            words.iter().map(|w| self.tokens.cut(w)[0] as usize).collect();
        let beginnings = BEGINNINGS.map(|text| self.tokens.cut(text));
        let share = |scores: Vec<f32>| {
            let shares = shares(&scores);
            100.0 * words.iter().map(|&w| shares[w]).sum::<f32>() / 6.0
        };
        let before: f32 = beginnings.iter().map(|ids| share(self.model.run(ids))).sum();
        let mut features = vec![feature];
        features.extend(pick(20, trained.finder.features.len(), 12));
        let results = workers::for_each(&features, |&f| {
            let runs =
                beginnings.iter().map(|ids| self.run_clamped(ids, &trained, f, strength));
            runs.map(share).sum::<f32>()
        });
        let others = &results[1..];
        println!("share of these words without a clamp: {before:.1}%");
        println!("feature {feature} at {strength}: {:.1}%", results[0]);
        println!(
            "20 other features: {:.1}% on average, at most {:.1}%",
            others.iter().sum::<f32>() / 20.0,
            others.iter().copied().fold(0.0, f32::max)
        );
        Ok(())
    }
}
