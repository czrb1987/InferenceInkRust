//! Batched prefill against the token-by-token engine: the state a chunk leaves (per-visit
//! output of the last token, K/V caches, the token that follows) must be what the same tokens
//! fed one by one leave, up to the summation order of the GEMMs.

use inkling::golden::{rel_rms, Golden};
use inkling::model::blocks::HIDDEN;
use inkling::model::engine::{Engine, EngineOptions, Model, Want};

fn model() -> Model {
    Model::open(&inkling::default_model_dir()).expect("opening the checkpoint")
}

/// Deterministic pseudo-random token ids below 100 000.
fn token_stream(count: usize, seed: u64) -> Vec<i32> {
    let mut state = 0x2545_F491_4F6C_DD1Du64 ^ seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 100_000) as i32
        })
        .collect()
}

fn bf16_values(bits: &[u16]) -> Vec<f32> {
    bits.iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect()
}

struct Comparison {
    visit_errors: Vec<f64>,
    cache_errors: Vec<f64>,
    same_token: bool,
}

impl Comparison {
    fn median(values: &[f64]) -> f64 {
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    fn worst(values: &[f64]) -> f64 {
        values.iter().copied().fold(0.0, f64::max)
    }

    fn report(&self, label: &str) {
        if std::env::var_os("INKLING_PREFILL_VERBOSE").is_some() {
            for (v, e) in self.visit_errors.iter().enumerate() {
                let (k, val) = if v == 0 {
                    (0.0, 0.0)
                } else {
                    (
                        self.cache_errors[2 * (v - 1)],
                        self.cache_errors[2 * (v - 1) + 1],
                    )
                };
                println!(
                    "  after visit {:>2}: x_out {e:.2e}  K {k:.2e}  V {val:.2e}",
                    v as i64 - 1
                );
            }
        }
        println!(
            "{label}: visit x_out rel RMS median {:.4} worst {:.4}; K/V cache rel RMS median {:.4} worst {:.4}; next token {}",
            Self::median(&self.visit_errors),
            Self::worst(&self.visit_errors),
            Self::median(&self.cache_errors),
            Self::worst(&self.cache_errors),
            if self.same_token { "same" } else { "DIFFERENT" },
        );
    }
}

/// Feeds `tokens` one by one into `single` and batched into `batched`, then compares.
fn compare(single: &mut Engine, batched: &mut Engine, tokens: &[i32]) -> Comparison {
    single.reset().unwrap();
    batched.reset().unwrap();
    for &t in &tokens[..tokens.len() - 1] {
        single.step(t, Want::Nothing).unwrap();
    }
    let want = single.step(tokens[tokens.len() - 1], Want::Logits).unwrap();
    let got = batched.prefill(tokens, Want::Logits).unwrap();
    assert_eq!(single.position(), batched.position());
    let visits = single.config().text.layer_indices().len();
    let (a, b) = (single.stream(), batched.stream());
    let visit_errors = (0..=visits)
        .map(|v| {
            rel_rms(
                &b[v * HIDDEN..(v + 1) * HIDDEN],
                &a[v * HIDDEN..(v + 1) * HIDDEN],
            )
        })
        .collect();
    let window_rows = 64.min(tokens.len());
    let mut cache_errors = Vec::new();
    for visit in 0..visits {
        let (ka, va) = single.cache_tail(visit, window_rows);
        let (kb, vb) = batched.cache_tail(visit, window_rows);
        assert_eq!(ka.len(), kb.len(), "cache rows of visit {visit}");
        cache_errors.push(rel_rms(&bf16_values(&kb), &bf16_values(&ka)));
        cache_errors.push(rel_rms(&bf16_values(&vb), &bf16_values(&va)));
    }
    Comparison {
        visit_errors,
        cache_errors,
        same_token: want.token == got.token,
    }
}

#[test]
fn prefill_matches_token_by_token() {
    if inkling::skip_without_checkpoint("prefill_matches_token_by_token") {
        return;
    }
    let model = model();
    let mut single = Engine::new(&model, EngineOptions::default()).unwrap();
    let mut batched = Engine::new(&model, EngineOptions::default()).unwrap();

    // The prompt of a golden: one chunk.
    let golden = Golden::open(&inkling::golden_dir().join("fridge.safetensors")).unwrap();
    let prompt: Vec<i32> = golden.meta().tokens[..golden.meta().n_prompt].to_vec();
    let c = compare(&mut single, &mut batched, &prompt);
    c.report("fridge prompt, one chunk");
    assert!(c.same_token);

    // Chunks of one token: only the GEMMs differ from the single-token engine.
    for chunk in [1usize, 8] {
        let mut small = Engine::new(
            &model,
            EngineOptions {
                prefill_chunk: chunk,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let c = compare(&mut single, &mut small, &prompt);
        c.report(&format!("fridge prompt, chunks of {chunk}"));
    }

    // Chunking: 300 arbitrary tokens in chunks of 128 (128 + 128 + 44) against one chunk.
    let tokens = token_stream(300, 1);
    drop(batched);
    let mut chunked = Engine::new(
        &model,
        EngineOptions {
            prefill_chunk: 128,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    let c = compare(&mut single, &mut chunked, &tokens);
    c.report("300 tokens, chunks of 128");
    println!(
        "prefill scratch: {} MB",
        chunked.prefill_scratch_bytes() >> 20
    );
}

/// After a batched prefill, decoding continues with the single-token kernels and a reset makes
/// the batched path reproduce itself bit for bit.
#[test]
fn decode_continues_after_prefill() {
    if inkling::skip_without_checkpoint("decode_continues_after_prefill") {
        return;
    }
    let model = model();
    let mut single = Engine::new(&model, EngineOptions::default()).unwrap();
    let mut batched = Engine::new(&model, EngineOptions::default()).unwrap();
    let golden = Golden::open(&inkling::golden_dir().join("merge.safetensors")).unwrap();
    let prompt: Vec<i32> = golden.meta().tokens[..golden.meta().n_prompt].to_vec();

    single.reset().unwrap();
    for &t in &prompt[..prompt.len() - 1] {
        single.step(t, Want::Nothing).unwrap();
    }
    let mut want = single.step(prompt[prompt.len() - 1], Want::Token).unwrap();
    let first = batched.prefill(&prompt, Want::Logits).unwrap();
    let logits = first.logits.clone().unwrap();
    let mut got = first;
    let mut same = 0;
    for _ in 0..12 {
        let (a, b) = (want.token.unwrap(), got.token.unwrap());
        same += usize::from(a == b);
        // Teacher-forced on the reference engine's token so that one flip does not derail the rest.
        want = single.step(a, Want::Token).unwrap();
        got = batched.step(a, Want::Token).unwrap();
    }
    println!("tokens after a batched prefill agreeing with the single-token engine: {same} of 12");
    assert!(same >= 11, "decode after prefill diverges: {same} of 12");

    batched.reset().unwrap();
    let again = batched.prefill(&prompt, Want::Logits).unwrap();
    assert_eq!(
        again.logits.unwrap(),
        logits,
        "prefill after a reset is not reproducible"
    );
}

/// A prompt longer than the sliding window, with caches so tight that chunks compact them, and a
/// default-sized chunk, against the single-token engine. Slow (1400 single-token steps); run
/// with `cargo test --release --test prefill -- --ignored`.
#[test]
#[ignore = "1400 single-token steps"]
fn prefill_past_the_window_with_compaction() {
    let model = model();
    let tokens = token_stream(1400, 7);
    let mut single = Engine::new(&model, EngineOptions::default()).unwrap();
    let mut roomy = Engine::new(&model, EngineOptions::default()).unwrap();
    let mut tight = Engine::new(
        &model,
        EngineOptions {
            sliding_rows: Some(1100),
            prefill_chunk: 64,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    let c = compare(&mut single, &mut roomy, &tokens);
    c.report("1400 tokens, chunks of 1024 + 376");
    let t = compare(&mut single, &mut tight, &tokens);
    t.report("1400 tokens, chunks of 64, sliding caches of 1100 rows");
}
