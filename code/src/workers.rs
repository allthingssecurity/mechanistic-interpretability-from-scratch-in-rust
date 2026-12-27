//! Do many independent jobs, eight at a time.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::scope;

/// Run `job` on every item. The answers come back in the order of the items.
pub fn for_each<T: Sync, A: Send>(items: &[T], job: impl Fn(&T) -> A + Sync) -> Vec<A> {
    let next = AtomicUsize::new(0);
    let worker = || {
        let mut done = vec![];
        loop {
            // Each worker takes the next item that nobody has taken yet.
            let i = next.fetch_add(1, Ordering::Relaxed);
            match items.get(i) {
                Some(item) => done.push((i, job(item))),
                None => return done,
            }
        }
    };
    let mut all: Vec<(usize, A)> = scope(|s| {
        let workers: Vec<_> = (0..8).map(|_| s.spawn(worker)).collect();
        workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    all.sort_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, answer)| answer).collect()
}

#[test]
fn the_order_stays() {
    let items: Vec<usize> = (0..100).collect();
    assert_eq!(for_each(&items, |i| i * 2), (0..200).step_by(2).collect::<Vec<_>>());
}
