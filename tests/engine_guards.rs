//! What the engine refuses, and what it does after a failure part-way through a step: poisoned
//! state, the context limit, token ids outside the vocabulary, reads that race a speculative
//! chained step, profiling together with chaining.
//!
//! These tests share the process-wide profiling switch and one GPU, so they run one at a time.

use std::sync::{Mutex, MutexGuard};

use inkling::config::Config;
use inkling::gpu::Gpu;
use inkling::model::engine::{Engine, EngineOptions, Model, Want};
use inkling::model::state::{Copier, State};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn model() -> Model {
    Model::open(&inkling::default_model_dir()).expect("opening the checkpoint")
}

/// Deterministic token ids well inside the vocabulary.
fn tokens(seed: u32, n: usize) -> Vec<i32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            100 + ((x >> 8) % 40000) as i32
        })
        .collect()
}

fn small(model: &Model, context: usize) -> Engine<'_> {
    let options = EngineOptions {
        context,
        prefill_chunk: 16,
        ..EngineOptions::default()
    };
    Engine::new(model, options).unwrap()
}

fn mentions_reset(e: &anyhow::Error) -> bool {
    format!("{e:#}").contains("reset")
}

/// Runs the compaction pass of a chunk and, if `complete`, advances the host state past it. A
/// mark taken before is not restorable by `rewind_to_mark` unless the mutation completed.
fn compacting_chunk_on_state(complete: bool) {
    let dir = inkling::default_model_dir();
    let gpu = Gpu::new().unwrap();
    let config = Config::load(&dir).unwrap();
    let copier = Copier::new(&gpu).unwrap();
    let window = config.text.sliding_window_size;
    let mut state = State::new(&gpu, &config, 8 * window, None).unwrap();
    // Host bookkeeping only: feed 2 * window - 48 tokens (no GPU work), mark, then a chunk
    // that no longer fits the sliding caches and compacts them.
    let feed = |state: &mut State, n: usize| {
        let slots = state.next_chunk(n).unwrap();
        state.advance_chunk(&slots);
    };
    feed(&mut state, window - 24);
    feed(&mut state, window - 24);
    state.mark(&gpu).unwrap();
    let marked = state.position();
    assert!(!state.mark_is_saved());

    let slots = state.next_chunk(100).unwrap();
    assert!(slots.compact, "the chunk was meant to compact");
    state.poison();
    let scratch = gpu.alloc::<u8>(state.compaction_scratch_bytes()).unwrap();
    {
        let mut pass = gpu.pass().unwrap();
        state
            .encode_chunk_compaction(&mut pass, &copier, &scratch, &slots)
            .unwrap();
        pass.finish().unwrap();
    }
    state.note_compaction();
    assert!(
        state.mark_is_saved(),
        "the pass that moved the rows saved the mark's rows"
    );
    if complete {
        state.advance_chunk(&slots);
        assert!(!state.is_poisoned());
        state.rewind_to_mark(&gpu, &copier).unwrap();
        assert_eq!(state.position(), marked);
        return;
    }
    // The advance is skipped: the failure of a later pass of the chunk.
    assert!(state.is_poisoned());
    let e = state.rewind_to_mark(&gpu, &copier).unwrap_err();
    assert!(mentions_reset(&e), "{e:#}");
    assert!(state.next_token().is_err());
    assert!(state.next_chunk(1).is_err());
    assert!(state.mark(&gpu).is_err());
    assert_eq!(state.position(), marked, "the host state did not advance");
    state.reset().unwrap();
    assert!(!state.is_poisoned());
    assert!(state.next_token().is_ok());
}

#[test]
fn a_failed_chunk_leaves_the_state_poisoned() {
    if inkling::skip_without_checkpoint("a_failed_chunk_leaves_the_state_poisoned") {
        return;
    }
    let _guard = serial();
    compacting_chunk_on_state(false);
}

#[test]
fn a_completed_chunk_clears_the_poison_and_rewinds() {
    if inkling::skip_without_checkpoint("a_completed_chunk_clears_the_poison_and_rewinds") {
        return;
    }
    let _guard = serial();
    compacting_chunk_on_state(true);
}

#[test]
fn engine_refuses_everything_after_a_failed_mutation_until_reset() {
    if inkling::skip_without_checkpoint(
        "engine_refuses_everything_after_a_failed_mutation_until_reset",
    ) {
        return;
    }
    let _guard = serial();
    let model = model();
    let mut e = small(&model, 256);
    let prompt = tokens(1, 40);

    e.reset().unwrap();
    e.prefill(&prompt, Want::Nothing).unwrap();
    let reference = e.step(7, Want::Logits).unwrap();
    e.reset().unwrap();
    e.prefill(&prompt, Want::Nothing).unwrap();
    e.mark().unwrap();

    let refuses = |e: &mut Engine| {
        for result in [
            e.step(7, Want::Token).map(|_| ()),
            e.step_chained(7).map(|_| ()),
            e.prefill(&[7, 8, 9], Want::Nothing).map(|_| ()),
            e.mark(),
            e.rewind_to_mark(),
        ] {
            let error = result.unwrap_err();
            assert!(mentions_reset(&error), "{error:#}");
        }
    };

    // A token that fails after it began.
    e.fail_next_mutation();
    assert!(e.step(7, Want::Token).is_err());
    assert_eq!(e.position(), 40, "the host state did not advance");
    refuses(&mut e);

    // A chunk that fails after its first command buffer completed.
    e.reset().unwrap();
    e.fail_next_mutation();
    assert!(e.prefill(&prompt, Want::Nothing).is_err());
    assert_eq!(e.position(), 0);
    refuses(&mut e);

    // `reset` recovers completely: the same tokens give the same logits as before.
    e.reset().unwrap();
    e.prefill(&prompt, Want::Nothing).unwrap();
    let again = e.step(7, Want::Logits).unwrap();
    assert_eq!(again.token, reference.token);
    assert_eq!(again.logits, reference.logits);
}

#[test]
fn prefill_beyond_the_context_changes_nothing() {
    if inkling::skip_without_checkpoint("prefill_beyond_the_context_changes_nothing") {
        return;
    }
    let _guard = serial();
    let model = model();
    let mut e = small(&model, 64);
    e.reset().unwrap();
    e.prefill(&tokens(2, 10), Want::Nothing).unwrap();
    // 10 fed, 55 more would end past 64; with chunks of 16 the first three would have fit.
    let error = e.prefill(&tokens(3, 55), Want::Nothing).err().unwrap();
    assert!(format!("{error:#}").contains("context"), "{error:#}");
    assert_eq!(e.position(), 10, "no chunk ran");
    // Not poisoned: exactly filling the context works, one more token does not.
    e.prefill(&tokens(3, 54), Want::Nothing).unwrap();
    assert_eq!(e.position(), 64);
    assert!(e.prefill(&tokens(4, 1), Want::Nothing).is_err());
    assert!(e.step(5, Want::Nothing).is_err());
    assert_eq!(e.position(), 64);
}

#[test]
fn getters_after_a_chained_step_wait_for_the_speculative_step() {
    if inkling::skip_without_checkpoint(
        "getters_after_a_chained_step_wait_for_the_speculative_step",
    ) {
        return;
    }
    let _guard = serial();
    let model = model();
    let mut chained = small(&model, 64);
    let mut single = small(&model, 64);
    let prompt = tokens(5, 6);
    for e in [&mut chained, &mut single] {
        e.reset().unwrap();
        e.prefill(&prompt, Want::Nothing).unwrap();
    }
    let first = chained.step_chained(11).unwrap().token.unwrap();
    // The speculative step (feeding `first`) is in flight now; the getters settle it first, so
    // they hold exactly what the same two single steps leave.
    let hidden = chained.hidden();
    let stream = chained.stream();
    let routes = chained.routes();
    let tail = chained.cache_tail(0, 3);
    assert_eq!(single.step(11, Want::Token).unwrap().token, Some(first));
    single.step(first, Want::Token).unwrap();
    assert_eq!(hidden, single.hidden());
    assert_eq!(stream, single.stream());
    assert_eq!(routes, single.routes());
    assert_eq!(tail, single.cache_tail(0, 3));
}

#[test]
fn tokens_outside_the_vocabulary_are_refused() {
    if inkling::skip_without_checkpoint("tokens_outside_the_vocabulary_are_refused") {
        return;
    }
    let _guard = serial();
    let model = model();
    let mut e = small(&model, 64);
    let vocab = model.config().text.unpadded_vocab_size as i32;
    e.reset().unwrap();
    e.prefill(&tokens(6, 4), Want::Nothing).unwrap();
    for bad in [-1, vocab, vocab + 1, i32::MAX, i32::MIN] {
        assert!(e.step(bad, Want::Nothing).is_err(), "step {bad}");
        assert!(e.step_chained(bad).is_err(), "step_chained {bad}");
        assert!(
            e.prefill(&[5, 6, bad], Want::Nothing).is_err(),
            "prefill {bad}"
        );
    }
    // Nothing ran and nothing is poisoned: the last valid id still works.
    assert_eq!(e.position(), 4);
    e.step(vocab - 1, Want::Token).unwrap();
    assert_eq!(e.position(), 5);
}

#[test]
fn contexts_beyond_the_32_bit_row_arithmetic_are_refused() {
    if inkling::skip_without_checkpoint("contexts_beyond_the_32_bit_row_arithmetic_are_refused") {
        return;
    }
    let _guard = serial();
    let model = model();
    assert!(Engine::new(
        &model,
        EngineOptions {
            context: 1 << 22,
            ..EngineOptions::default()
        }
    )
    .is_err());
    let gpu = Gpu::new().unwrap();
    let config = Config::load(&inkling::default_model_dir()).unwrap();
    assert!(State::new(&gpu, &config, 1 << 22, None).is_err());
    assert!(State::new(&gpu, &config, 4096, Some(1 << 22)).is_err());
}

#[test]
fn chained_steps_are_refused_while_profiling_before_anything_changes() {
    if inkling::skip_without_checkpoint(
        "chained_steps_are_refused_while_profiling_before_anything_changes",
    ) {
        return;
    }
    let _guard = serial();
    let model = model();
    let mut e = small(&model, 64);
    e.reset().unwrap();
    e.prefill(&tokens(7, 4), Want::Nothing).unwrap();
    inkling::gpu::set_profiling(true);
    let refused = e.step_chained(9);
    inkling::gpu::set_profiling(false);
    let error = refused.err().expect("refused while profiling");
    assert!(format!("{error:#}").contains("profiling"), "{error:#}");
    assert_eq!(e.position(), 4, "nothing was encoded or advanced");
    // Not poisoned either: the same step runs once profiling is off, as do the others.
    let first = e.step_chained(9).unwrap().token.unwrap();
    e.reset().unwrap();
    e.prefill(&tokens(7, 4), Want::Nothing).unwrap();
    assert_eq!(e.step(9, Want::Token).unwrap().token, Some(first));
}
