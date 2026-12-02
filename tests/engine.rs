//! The engine end to end: the parity gates of SPEC section 4 on the "riddle" golden (the other
//! two goldens run through `VERIFY_PARITY=1 ./verify.sh`), reproducibility after a reset, and
//! the sliding-window compaction.
//!
//! One engine over one `Model` serves every test in this file, sequentially: the checkpoint is
//! made resident once (several GB), so the checks share a single test function.

use inkling::model::engine::{Engine, EngineOptions, Model, Want};
use inkling::model::parity;

/// Tokens fed to the compaction check: more than one window (1024) so the sliding caches wrap.
const LONG_RUN: usize = 1100;
/// A tiny cache so that compaction runs on nearly every token of the long run.
const TIGHT_ROWS: usize = 1025;

fn model() -> Model {
    Model::open(&inkling::default_model_dir()).expect("opening the checkpoint")
}

/// Deterministic pseudo-random token ids below the vocabulary.
fn token_stream(count: usize) -> Vec<i32> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 200_000) as i32
        })
        .collect()
}

/// Arg-max tokens of `tokens` fed one by one, reading the token back every `every` steps.
fn run(engine: &mut Engine, tokens: &[i32], every: usize) -> Vec<(usize, i32)> {
    engine.reset().unwrap();
    let mut out = Vec::new();
    for (i, &token) in tokens.iter().enumerate() {
        if i % every == every - 1 {
            let step = engine.step(token, Want::Token).unwrap();
            out.push((i, step.token.unwrap()));
        } else {
            engine.step(token, Want::Nothing).unwrap();
        }
    }
    out
}

#[test]
fn engine_matches_the_reference() {
    if inkling::skip_without_checkpoint("engine_matches_the_reference") {
        return;
    }
    let model = model();
    let mut engine = Engine::new(&model, EngineOptions::default()).unwrap();

    // The gates, on a golden the engine has never been tuned against.
    let report = parity::run(
        &mut engine,
        &inkling::golden_dir().join("riddle.safetensors"),
        false,
        false,
        false,
    )
    .unwrap();
    print!("{report}");
    let again = parity::run(
        &mut engine,
        &inkling::golden_dir().join("riddle.safetensors"),
        false,
        false,
        false,
    )
    .unwrap();
    assert_eq!(
        report.gates.iter().map(|g| g.measured).collect::<Vec<_>>(),
        again.gates.iter().map(|g| g.measured).collect::<Vec<_>>(),
        "a second run after reset must reproduce the first bit for bit"
    );
    assert!(report.passed(), "parity gates failed:\n{report}");
}

/// Compaction of the sliding caches must not change a single result. Slow (about two long
/// runs); run with `cargo test --release --test engine -- --ignored`.
#[test]
#[ignore = "two 1100-token runs"]
fn sliding_window_compaction_is_invisible() {
    let model = model();
    let tokens = token_stream(LONG_RUN);
    let mut roomy = Engine::new(&model, EngineOptions::default()).unwrap();
    let reference = run(&mut roomy, &tokens, 50);
    drop(roomy);
    let mut tight = Engine::new(
        &model,
        EngineOptions {
            sliding_rows: Some(TIGHT_ROWS),
            ..EngineOptions::default()
        },
    )
    .unwrap();
    assert_eq!(run(&mut tight, &tokens, 50), reference);
}
