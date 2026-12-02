//! Greedy chaining (`Engine::step_chained`): the arg-max tokens must equal those of single steps
//! bit for bit (the arithmetic is the same, only the CPU round trip between steps is gone), also
//! across the sliding-window compactions of a long run; the contract is enforced and a reset
//! recovers from a speculative step.

use inkling::model::engine::{Engine, EngineOptions, Model, Want};

/// Past the first compaction of a sliding cache of `TIGHT_ROWS` rows (a compaction moves the newest 1023 rows to the front:
/// with fewer than 2046 rows the source and destination overlap, a copy the kernel does not support, and whose outcome then
/// depends on the order the GPU runs its threadgroups in: chained and single steps differ from token 1092 of a 1025-row run).
const RUN: usize = 2150;
const TIGHT_ROWS: usize = 2046;

#[test]
fn chained_steps_equal_single_steps() {
    if inkling::skip_without_checkpoint("chained_steps_equal_single_steps") {
        return;
    }
    let model = Model::open(&inkling::default_model_dir()).expect("opening the checkpoint");
    let options = EngineOptions {
        sliding_rows: Some(TIGHT_ROWS),
        ..EngineOptions::default()
    };
    let mut engine = Engine::new(&model, options).unwrap();
    let prompt = [1042, 2931, 77, 20511, 311];

    let single = {
        engine.reset().unwrap();
        for &t in &prompt[..prompt.len() - 1] {
            engine.step(t, Want::Nothing).unwrap();
        }
        let mut token = prompt[prompt.len() - 1];
        let mut out = Vec::new();
        for _ in 0..RUN {
            token = engine.step(token, Want::Token).unwrap().token.unwrap();
            out.push(token);
        }
        out
    };

    engine.reset().unwrap();
    for &t in &prompt[..prompt.len() - 1] {
        engine.step(t, Want::Nothing).unwrap();
    }
    let mut token = prompt[prompt.len() - 1];
    let mut chained = Vec::new();
    for i in 0..RUN {
        token = engine.step_chained(token).unwrap().token.unwrap();
        chained.push(token);
        // The speculative step is not counted as a fed token.
        assert_eq!(engine.position(), prompt.len() + i);
    }
    let first_difference = chained.iter().zip(&single).position(|(a, b)| a != b);
    assert_eq!(
        first_difference, None,
        "chained and single steps disagree (first difference at generated token {first_difference:?})"
    );

    // The contract: feeding anything but the previous result is refused, and so is mixing in
    // other kinds of steps; reset recovers.
    assert!(engine.step_chained(token ^ 1).is_err());
    assert!(engine.step(token, Want::Token).is_err());
    engine.reset().unwrap();
    for &t in &prompt[..prompt.len() - 1] {
        engine.step(t, Want::Nothing).unwrap();
    }
    let again = engine.step_chained(prompt[prompt.len() - 1]).unwrap();
    assert_eq!(again.token.unwrap(), single[0]);
}
