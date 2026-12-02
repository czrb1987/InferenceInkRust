//! `Engine::mark` / `Engine::rewind_to_mark`: `feed A; mark; feed B; rewind; feed C` must give
//! logits and tokens bit-identical to `reset; feed A; feed C` (token by token), and identical
//! greedy tokens through the batched prefill, also when a sliding-cache compaction happens
//! between the mark and the rewind. The sliding caches are the tightest the compaction
//! supports (`2 * (window - 1)` rows), so that compactions come early.

use inkling::model::engine::{Engine, EngineOptions, Model, Want};

const TIGHT_ROWS: usize = 2046;
/// Tokens after the continuation whose arg-max is compared (greedy run on from `C`).
const GREEDY: usize = 12;

fn tokens(seed: u32, n: usize) -> Vec<i32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            100 + ((x >> 8) % 40000) as i32
        })
        .collect()
}

fn engine(model: &Model, sliding_rows: Option<usize>) -> Engine<'_> {
    let options = EngineOptions {
        sliding_rows,
        ..EngineOptions::default()
    };
    Engine::new(model, options).unwrap()
}

#[derive(Clone, Copy)]
enum Feed {
    Steps,
    Batched,
}

fn feed(e: &mut Engine, how: Feed, tokens: &[i32]) {
    match how {
        Feed::Steps => {
            for &t in tokens {
                e.step(t, Want::Nothing).unwrap();
            }
        }
        Feed::Batched => {
            e.prefill(tokens, Want::Nothing).unwrap();
        }
    }
}

/// Feeds `c` and then runs greedily; returns every logits vector of the first `c` steps and
/// all arg-max tokens.
fn continuation(e: &mut Engine, how: Feed, c: &[i32]) -> (Vec<Vec<f32>>, Vec<i32>) {
    let mut logits = Vec::new();
    let mut out = Vec::new();
    let mut last = match how {
        Feed::Steps => {
            let mut last = 0;
            for &t in c {
                let r = e.step(t, Want::Logits).unwrap();
                logits.push(r.logits.unwrap());
                last = r.token.unwrap();
                out.push(last);
            }
            last
        }
        Feed::Batched => {
            let r = e.prefill(c, Want::Logits).unwrap();
            logits.push(r.logits.unwrap());
            let last = r.token.unwrap();
            out.push(last);
            last
        }
    };
    for _ in 0..GREEDY {
        last = e.step(last, Want::Token).unwrap().token.unwrap();
        out.push(last);
    }
    (logits, out)
}

fn bits(logits: &[Vec<f32>]) -> Vec<Vec<u32>> {
    logits
        .iter()
        .map(|l| l.iter().map(|v| v.to_bits()).collect())
        .collect()
}

/// `reset; A; C` against `reset; A; mark; B; rewind; C` (and a second `B; rewind; C` round).
fn check(e: &mut Engine, name: &str, how: [Feed; 3], len: [usize; 3]) {
    let [a, b, c] = [tokens(1, len[0]), tokens(2, len[1]), tokens(3, len[2])];
    e.reset().unwrap();
    feed(e, how[0], &a);
    let (want_logits, want_tokens) = continuation(e, how[2], &c);

    e.reset().unwrap();
    feed(e, how[0], &a);
    e.mark().unwrap();
    assert_eq!(e.marked_position(), Some(a.len()));
    for round in 0..2 {
        feed(e, how[1], &b);
        e.rewind_to_mark().unwrap();
        assert_eq!(e.position(), a.len(), "{name}: position after rewind");
        let (logits, got) = continuation(e, how[2], &c);
        assert_eq!(got, want_tokens, "{name} (round {round}): tokens differ");
        assert!(
            bits(&logits) == bits(&want_logits),
            "{name} (round {round}): logits are not bit-identical"
        );
        e.rewind_to_mark().unwrap();
    }
}

fn open() -> Model {
    Model::open(&inkling::default_model_dir()).expect("opening the checkpoint")
}

#[test]
fn errors_and_contract() {
    if inkling::skip_without_checkpoint("errors_and_contract") {
        return;
    }
    let model = open();
    let mut e = engine(&model, Some(TIGHT_ROWS));
    assert!(e.rewind_to_mark().is_err(), "rewind without a mark");
    e.reset().unwrap();
    feed(&mut e, Feed::Steps, &tokens(1, 5));
    e.mark().unwrap();
    e.reset().unwrap();
    assert_eq!(e.marked_position(), None, "reset clears the mark");
    assert!(e.rewind_to_mark().is_err());
    // A mark may not be taken while a speculative step is in flight; a rewind drops it.
    feed(&mut e, Feed::Steps, &tokens(1, 5));
    e.mark().unwrap();
    let mut t = e.step_chained(7).unwrap().token.unwrap();
    assert!(e.mark().is_err());
    for _ in 0..3 {
        t = e.step_chained(t).unwrap().token.unwrap();
    }
    e.rewind_to_mark().unwrap();
    assert_eq!(e.position(), 5);
    // A second mark replaces the first.
    feed(&mut e, Feed::Steps, &tokens(4, 3));
    e.mark().unwrap();
    assert_eq!(e.marked_position(), Some(8));
    feed(&mut e, Feed::Steps, &tokens(5, 3));
    e.rewind_to_mark().unwrap();
    assert_eq!(e.position(), 8);
}

#[test]
fn rewind_without_compaction() {
    if inkling::skip_without_checkpoint("rewind_without_compaction") {
        return;
    }
    let model = open();
    let mut e = engine(&model, Some(TIGHT_ROWS));
    let s = Feed::Steps;
    check(&mut e, "short", [s, s, s], [10, 20, 10]);
    check(
        &mut e,
        "window full before the mark",
        [s, s, s],
        [1100, 150, 20],
    );
    let b = Feed::Batched;
    check(&mut e, "batched", [b, b, b], [300, 500, 200]);
    check(&mut e, "mixed", [b, s, b], [200, 40, 100]);
    check(&mut e, "mixed 2", [s, b, s], [30, 300, 25]);
}

/// Chained greedy steps after the mark, then a rewind (the speculative step is discarded).
#[test]
fn rewind_after_a_chained_run() {
    if inkling::skip_without_checkpoint("rewind_after_a_chained_run") {
        return;
    }
    let model = open();
    let mut e = engine(&model, Some(TIGHT_ROWS));
    let a = tokens(1, 40);
    let c = tokens(3, 6);
    e.reset().unwrap();
    feed(&mut e, Feed::Steps, &a);
    let (want_logits, want_tokens) = continuation(&mut e, Feed::Steps, &c);
    e.reset().unwrap();
    feed(&mut e, Feed::Steps, &a);
    e.mark().unwrap();
    let mut t = 11;
    for _ in 0..50 {
        t = e.step_chained(t).unwrap().token.unwrap();
    }
    e.rewind_to_mark().unwrap();
    let (logits, got) = continuation(&mut e, Feed::Steps, &c);
    assert_eq!(got, want_tokens);
    assert!(bits(&logits) == bits(&want_logits));
}

/// Marks before and after compactions, compactions between the mark and the rewind (token by
/// token and as a prefill chunk), a second compaction after the first.
#[test]
#[ignore = "long: feeds several thousand tokens through the real model"]
fn rewind_across_compactions() {
    let model = open();
    let mut e = engine(&model, Some(TIGHT_ROWS));
    let (s, b) = (Feed::Steps, Feed::Batched);
    check(
        &mut e,
        "mark near the end, compaction in B",
        [s, s, s],
        [2000, 120, 30],
    );
    check(
        &mut e,
        "mark early, compaction in B",
        [s, s, s],
        [100, 2000, 30],
    );
    check(&mut e, "mark after a compaction", [s, s, s], [2100, 80, 30]);
    check(&mut e, "two compactions in B", [s, s, s], [100, 4100, 30]);
    check(
        &mut e,
        "batched chunk compaction",
        [b, b, b],
        [1500, 1000, 100],
    );
    check(
        &mut e,
        "batched mark, stepwise compaction",
        [b, s, b],
        [2040, 60, 50],
    );
    check(
        &mut e,
        "stepwise mark, batched compaction",
        [s, b, s],
        [1900, 900, 30],
    );
}

/// The default cache (two windows) as well.
#[test]
#[ignore = "long: feeds several thousand tokens through the real model"]
fn rewind_across_compactions_default_cache() {
    let model = open();
    let mut e = engine(&model, None);
    let (s, b) = (Feed::Steps, Feed::Batched);
    check(&mut e, "default cache", [s, s, s], [2040, 100, 30]);
    check(
        &mut e,
        "default cache batched",
        [b, b, b],
        [1200, 1500, 100],
    );
}
