use std::sync::Arc;
use std::time::Instant;

use inkling::gpu::{Binding, Gpu, Kernel, Library, Weights, TEST_SHADER};
use inkling::weights::{Checkpoint, Dtype};

const UP_PROJ: &str = "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight";
const FOUR_GIB: usize = 1 << 32;
/// The two tensors of the checkpoint that T104 found misaligned in a way no other test hit.
const LM_HEAD: &str = "language_model.lm_head.weight";
const LAYER17_DOWN: &str = "language_model.model.layers.17.mlp.switch_mlp.down_proj.weight";

fn gpu() -> Gpu {
    Gpu::new().expect("Metal device")
}

fn checkpoint() -> Arc<Checkpoint> {
    Arc::new(Checkpoint::open(&inkling::default_model_dir()).expect("open checkpoint"))
}

fn test_kernel(gpu: &Gpu, name: &str, buffers: usize) -> (Library, Kernel) {
    let library = gpu.library(TEST_SHADER).expect("compile test shaders");
    let kernel = library.kernel(name, buffers).expect("build pipeline");
    (library, kernel)
}

fn cpu_word_sum(bytes: &[u8]) -> u64 {
    bytes
        .chunks_exact(4)
        .map(|c| u64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .fold(0, u64::wrapping_add)
}

/// Sums the `n_words` u32 words at `binding` on the GPU with a plain aligned `uint` load, and
/// reduces the per-thread partials on the CPU.
fn gpu_word_sum(gpu: &Gpu, binding: Binding<'_>, n_words: usize) -> u64 {
    const GROUPS: usize = 64;
    const THREADS: usize = 256;
    let (_library, kernel) = test_kernel(gpu, "sum_words", 2);
    let partials = gpu.alloc::<u64>(GROUPS * THREADS).unwrap();
    let mut pass = gpu.pass().unwrap();
    pass.dispatch(
        &kernel,
        &[binding, partials.at(0)],
        &[n_words as u64],
        [GROUPS, 1, 1],
        [THREADS, 1, 1],
    )
    .unwrap();
    pass.finish().unwrap();
    partials
        .read::<u64>()
        .into_iter()
        .fold(0, u64::wrapping_add)
}

/// Counts tensors by (dtype, file offset modulo 4): this checkpoint's safetensors headers are
/// not padded, so raw tensor offsets have no alignment guarantee. That is what `Weights` fixes.
#[test]
fn raw_tensor_offsets_are_not_aligned() {
    if inkling::skip_without_checkpoint("raw_tensor_offsets_are_not_aligned") {
        return;
    }
    let ckpt = checkpoint();
    let mut census = std::collections::BTreeMap::new();
    for name in ckpt.names() {
        let t = ckpt.get(name).unwrap();
        *census.entry((t.shard, t.offset % 4)).or_insert(0usize) += 1;
    }
    println!("tensors by (shard, offset % 4): {census:?}");
    assert!(
        census.keys().any(|&(_, residue)| residue != 0),
        "this checkpoint has misaligned tensors"
    );
}

#[test]
fn device_limits_are_reported() {
    let limits = gpu().limits();
    println!("{limits:#?}");
    // A requirement of the model, not of the device: without a checkpoint (CI's virtual GPU allows 3.5 GiB
    // buffers on some runners) there is nothing to bind.
    if limits.max_buffer_length <= 5 << 30
        && inkling::skip_without_checkpoint("device_limits_are_reported (buffer limit)")
    {
        return;
    }
    assert!(
        limits.max_buffer_length > 5 << 30,
        "shards must fit one buffer"
    );
}

/// Checksums through `Weights` match the CPU: an aligned-shard tensor, the smallest U32 tensor
/// past the 4 GiB mark of its shard, and the two tensors T104 found misaligned.
#[test]
fn checksum_over_bound_weights_matches_cpu() {
    if inkling::skip_without_checkpoint("checksum_over_bound_weights_matches_cpu") {
        return;
    }
    let gpu = gpu();
    let ckpt = checkpoint();
    let weights = Weights::new(&gpu, &ckpt).unwrap();
    let beyond_4gib = ckpt
        .names()
        .map(|n| (n, ckpt.get(n).unwrap()))
        .filter(|(_, t)| {
            t.offset >= FOUR_GIB && t.dtype == Dtype::U32 && t.nbytes.is_multiple_of(4)
        })
        .min_by_key(|(_, t)| (t.nbytes, t.offset))
        .map(|(n, _)| n.to_owned())
        .expect("a U32 tensor beyond the 4 GiB mark of its shard");
    println!("beyond 4 GiB: {beyond_4gib}");

    for name in [UP_PROJ, beyond_4gib.as_str(), LM_HEAD, LAYER17_DOWN] {
        let tensor = ckpt.get(name).unwrap();
        assert!(tensor.nbytes.is_multiple_of(4), "{name}");
        let want = cpu_word_sum(ckpt.bytes(name).unwrap());
        let got = gpu_word_sum(&gpu, weights.tensor(name).unwrap(), tensor.nbytes / 4);
        assert_eq!(got, want, "{name} (raw offset % 4 = {})", tensor.offset % 4);
    }
}

/// Every one of the checkpoint's tensors binds at a multiple of 4, whatever its shard, and an
/// inner offset keeps that property; misuse of the inner offset is an error.
#[test]
fn every_tensor_binds_aligned() {
    if inkling::skip_without_checkpoint("every_tensor_binds_aligned") {
        return;
    }
    let gpu = gpu();
    let ckpt = checkpoint();
    let weights = Weights::new(&gpu, &ckpt).unwrap();
    assert_eq!(ckpt.len(), 1627);
    let start = Instant::now();
    let loads = weights.load_all().unwrap();
    println!("load_all: {:?}", start.elapsed());
    for load in &loads {
        println!(
            "shard {}: pad {}, copied {} bytes ({:.2} GiB), {:?}",
            load.shard,
            load.pad,
            load.copied_bytes,
            load.copied_bytes as f64 / f64::from(1u32 << 30),
            load.elapsed
        );
    }
    assert!(loads.iter().any(|l| l.pad != 0), "a shifted shard exists");
    assert!(
        loads.iter().any(|l| l.pad == 0 && l.copied_bytes == 0),
        "an aligned shard stays zero-copy"
    );
    let mut bound = 0;
    for name in ckpt.names() {
        let binding = weights.tensor(name).unwrap();
        assert!(binding.offset().is_multiple_of(4), "{name}");
        bound += 1;
    }
    assert_eq!(bound, 1627);

    let inner = weights.tensor_at(LM_HEAD, 4096).unwrap();
    assert_eq!(
        inner.offset(),
        weights.tensor(LM_HEAD).unwrap().offset() + 4096
    );
    assert!(
        weights.tensor_at(LM_HEAD, 2).is_err(),
        "not a multiple of 4"
    );
    let nbytes = ckpt.get(LM_HEAD).unwrap().nbytes;
    assert!(
        weights.tensor_at(LM_HEAD, nbytes + 4).is_err(),
        "past the tensor"
    );
    assert!(weights.tensor("no.such.tensor").is_err());
}

#[test]
fn simd_sum_over_32x2_threadgroups() {
    let gpu = gpu();
    let (_library, kernel) = test_kernel(&gpu, "simd_probe", 1);
    let out = gpu.alloc::<f32>(8).unwrap();
    let mut pass = gpu.pass().unwrap();
    pass.dispatch::<u32>(&kernel, &[out.at(0)], &[], [4, 1, 1], [32, 2, 1])
        .unwrap();
    pass.finish().unwrap();
    // Lane sum is 0 + 1 + ... + 31 = 496; SIMD group 1 adds 1000 on each of 32 lanes.
    let want = [
        496.0, 496.0, 496.0, 496.0, 32496.0, 32496.0, 32496.0, 32496.0,
    ];
    assert_eq!(out.read::<f32>(), want);

    let single = gpu.alloc::<f32>(8).unwrap();
    let mut pass = gpu.pass().unwrap();
    pass.dispatch::<u32>(&kernel, &[single.at(0)], &[], [4, 1, 1], [32, 1, 1])
        .unwrap();
    pass.finish().unwrap();
    assert_eq!(single.read::<f32>()[..4], [496.0; 4]);
}

#[test]
fn fast_math_is_off() {
    let gpu = gpu();
    let (_library, kernel) = test_kernel(&gpu, "nan_probe", 2);
    let bits = gpu.alloc::<u32>(1).unwrap();
    bits.write(&[0x7fc0_0000u32]).unwrap();
    let out = gpu.alloc::<u32>(1).unwrap();
    let mut pass = gpu.pass().unwrap();
    pass.dispatch::<u32>(&kernel, &[bits.at(0), out.at(0)], &[], [1, 1, 1], [1, 1, 1])
        .unwrap();
    pass.finish().unwrap();
    assert_eq!(
        out.read::<u32>(),
        [1],
        "isnan(NaN) must be true without fast math"
    );
}

#[test]
fn many_dispatches_in_one_pass_and_pipeline_reuse() {
    const DISPATCHES: u32 = 480;
    let gpu = gpu();
    let compile_start = Instant::now();
    let (_library, kernel) = test_kernel(&gpu, "bump", 2);
    println!("compile + pipeline build: {:?}", compile_start.elapsed());
    let input = gpu.alloc::<u32>(1).unwrap();
    input.write(&[1u32]).unwrap();
    let counter = gpu.alloc::<u32>(1).unwrap();

    let mut per_dispatch = Vec::new();
    for round in 1..=2u32 {
        let mut pass = gpu.pass().unwrap();
        for _ in 0..DISPATCHES {
            pass.dispatch(
                &kernel,
                &[input.at(0), counter.at(0)],
                &[3u32],
                [1, 1, 1],
                [1, 1, 1],
            )
            .unwrap();
        }
        let timing = pass.finish().unwrap();
        assert_eq!(
            counter.read::<u32>(),
            [3 * DISPATCHES * round],
            "pass {round}"
        );
        let micros = |d: std::time::Duration| d.as_secs_f64() * 1e6 / f64::from(DISPATCHES);
        println!(
            "pass {round}: {DISPATCHES} dispatches, {:.2} us GPU per dispatch, {:.2} us wall per dispatch",
            micros(timing.gpu),
            micros(timing.wall)
        );
        per_dispatch.push(micros(timing.gpu));
    }
    assert!(
        per_dispatch.iter().all(|&us| us < 200.0),
        "{per_dispatch:?}"
    );
}

#[test]
fn misuse_is_an_error_not_a_crash() {
    if inkling::skip_without_checkpoint("misuse_is_an_error_not_a_crash") {
        return;
    }
    let gpu = gpu();
    let ckpt = checkpoint();
    let weights = Weights::new(&gpu, &ckpt).unwrap();
    let aligned = weights.tensor(UP_PROJ).unwrap();
    let shifted = weights.tensor(LM_HEAD).unwrap();
    assert!(
        aligned.buffer().write(&[0u8]).is_err() && shifted.buffer().write(&[0u8]).is_err(),
        "checkpoint views are read-only"
    );

    let (_library, kernel) = test_kernel(&gpu, "bump", 2);
    let scratch = gpu.alloc::<u32>(4).unwrap();
    let mut pass = gpu.pass().unwrap();
    let one = [1, 1, 1];
    let unaligned = pass.dispatch(&kernel, &[scratch.at(2), scratch.at(0)], &[1u32], one, one);
    assert!(unaligned.is_err(), "offset 2 must be rejected");
    let past_end = pass.dispatch(&kernel, &[scratch.at(20), scratch.at(0)], &[1u32], one, one);
    assert!(past_end.is_err(), "offset past the end must be rejected");
    let missing = pass.dispatch(&kernel, &[scratch.at(0)], &[1u32], one, one);
    assert!(missing.is_err(), "wrong buffer count must be rejected");
    let too_wide = pass.dispatch(
        &kernel,
        &[scratch.at(0), scratch.at(0)],
        &[1u32],
        one,
        [4096, 1, 1],
    );
    assert!(too_wide.is_err(), "oversized threadgroup must be rejected");
    drop(pass);
    assert!(gpu.library("kernel void broken( {").is_err());
}
