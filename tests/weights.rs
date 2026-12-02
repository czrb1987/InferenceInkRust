use std::collections::HashMap;

use inkling::config::{Config, QuantMode};
use inkling::weights::Checkpoint;
use serde_json::Value;

fn crc32(data: &[u8]) -> u32 {
    let table: Vec<u32> = (0..256u32)
        .map(|mut c| {
            for _ in 0..8 {
                c = if c & 1 == 1 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            c
        })
        .collect();
    !data.iter().fold(!0u32, |crc, &b| {
        table[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8)
    })
}

fn open() -> Checkpoint {
    Checkpoint::open(&inkling::default_model_dir()).expect("open checkpoint")
}

#[test]
fn every_tensor_matches_the_golden_index() {
    if inkling::skip_without_checkpoint("every_tensor_matches_the_golden_index") {
        return;
    }
    let ckpt = open();
    let raw = std::fs::read(inkling::golden_dir().join("tensor_index.json")).unwrap();
    let index: HashMap<String, Value> = serde_json::from_slice(&raw).unwrap();
    assert_eq!(index.len(), 1627);
    assert_eq!(ckpt.len(), index.len());

    for (name, want) in &index {
        let t = ckpt.get(name).unwrap();
        let shape: Vec<usize> = want["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(t.shape, shape, "{name} shape");
        assert_eq!(
            t.dtype.as_str(),
            want["dtype"].as_str().unwrap(),
            "{name} dtype"
        );
        assert_eq!(
            t.nbytes as u64,
            want["nbytes"].as_u64().unwrap(),
            "{name} nbytes"
        );
        let shard = format!("model-{:05}-of-00004.safetensors", t.shard + 1);
        assert_eq!(shard, want["shard"].as_str().unwrap(), "{name} shard");
        let bytes = ckpt.bytes(name).unwrap();
        let head = &bytes[..bytes.len().min(65536)];
        assert_eq!(
            u64::from(crc32(head)),
            want["crc32_head"].as_u64().unwrap(),
            "{name} crc32"
        );
    }
}

#[test]
fn layer_schedule_and_sliding_layers() {
    if inkling::skip_without_checkpoint("layer_schedule_and_sliding_layers") {
        return;
    }
    let cfg = Config::load(&inkling::default_model_dir()).unwrap().text;
    let want: Vec<usize> = (0..6)
        .chain((0..3).flat_map(|_| 6..18))
        .chain(18..24)
        .collect();
    assert_eq!(cfg.layer_indices().len(), 48);
    assert_eq!(cfg.layer_indices(), want);
    let global: Vec<usize> = (0..24).filter(|&i| !cfg.layer_is_sliding(i)).collect();
    assert_eq!(global, [5, 11, 17, 23]);
}

#[test]
fn quantization_table() {
    if inkling::skip_without_checkpoint("quantization_table") {
        return;
    }
    let q = Config::load(&inkling::default_model_dir())
        .unwrap()
        .quantization;
    let up = q.get("language_model.model.layers.0.mlp.switch_mlp.up_proj");
    assert_eq!((up.mode, up.bits, up.group_size), (QuantMode::Nvfp4, 4, 16));
    let mxfp8_layers = (0..24)
        .filter(|i| {
            q.get(&format!(
                "language_model.model.layers.{i}.mlp.switch_mlp.down_proj"
            ))
            .mode
                == QuantMode::Mxfp8
        })
        .count();
    assert_eq!(mxfp8_layers, 4);
    for path in [
        "language_model.model.layers.3.self_attn.q_proj",
        "language_model.lm_head",
    ] {
        let a = q.get(path);
        assert_eq!(
            (a.mode, a.bits, a.group_size),
            (QuantMode::Affine, 4, 64),
            "{path}"
        );
    }
}

#[test]
fn small_tensor_accessors() {
    if inkling::skip_without_checkpoint("small_tensor_accessors") {
        return;
    }
    let ckpt = open();
    let norm = ckpt
        .bf16_as_f32("language_model.model.norm.weight")
        .unwrap();
    assert_eq!(norm.len(), 2304);
    assert!(norm.iter().all(|v| v.is_finite()));
    assert!(ckpt.f32_vec("language_model.model.norm.weight").is_err());
    assert!(ckpt.bytes("no.such.tensor").is_err());
}

// ---- hostile and mismatched checkpoints (synthetic, tiny) ----

/// A safetensors file: header JSON `{"t": {...}}` and `data` bytes.
fn safetensors(entry: &str, data: &[u8]) -> Vec<u8> {
    let header = format!("{{\"t\":{entry}}}");
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(data);
    file
}

const GOOD: &str = r#"{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;

#[test]
fn header_numbers_that_overflow_are_errors_not_wraps() {
    use inkling::weights::parse_header;
    assert!(parse_header(&safetensors(GOOD, &[0; 4]), 0).is_ok());
    // 2^40 * 2^40 * 4 wraps to 0 in 64 bits, which would "fill" the 0 bytes of an empty range.
    let shape = format!(
        r#"{{"dtype":"F32","shape":[{0},{0}],"data_offsets":[0,0]}}"#,
        1u64 << 40
    );
    assert!(parse_header(&safetensors(&shape, &[]), 0).is_err());
    // Offsets near u64::MAX wrap back into the file when the data start is added.
    let near = u64::MAX - 3;
    let offsets = format!(r#"{{"dtype":"U8","shape":[0],"data_offsets":[{near},{near}]}}"#);
    assert!(parse_header(&safetensors(&offsets, &[0; 8]), 0).is_err());
}

fn temp_checkpoint(name: &str, shards: &[&str], index: Option<&[&str]>) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("inkling-weights-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for shard in shards {
        std::fs::write(dir.join(shard), safetensors(GOOD, &[0; 4])).unwrap();
    }
    if let Some(listed) = index {
        let map: serde_json::Map<String, Value> = listed
            .iter()
            .enumerate()
            .map(|(i, s)| (format!("t{i}"), Value::from(*s)))
            .collect();
        let index = serde_json::json!({"weight_map": map});
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    }
    dir
}

#[test]
fn a_missing_or_extra_shard_is_named() {
    // Each shard has a tensor called `t`, so only the first of them may be loaded at all; the
    // diagnosis must come before that matters.
    let missing = temp_checkpoint(
        "missing",
        &["a.safetensors"],
        Some(&["a.safetensors", "b.safetensors"]),
    );
    let error = Checkpoint::open(&missing)
        .err()
        .expect("a shard is missing");
    let text = format!("{error:#}");
    assert!(text.contains("missing [b.safetensors]"), "{text}");

    let extra = temp_checkpoint(
        "extra",
        &["a.safetensors", "z.safetensors"],
        Some(&["a.safetensors"]),
    );
    let error = Checkpoint::open(&extra)
        .err()
        .expect("a shard is not listed");
    assert!(
        format!("{error:#}").contains("not listed [z.safetensors]"),
        "{error:#}"
    );

    // Without an index there is nothing to compare with; matching ones open.
    let plain = temp_checkpoint("plain", &["a.safetensors"], None);
    assert!(Checkpoint::open(&plain).is_ok());
    let listed = temp_checkpoint("listed", &["a.safetensors"], Some(&["a.safetensors"]));
    assert!(Checkpoint::open(&listed).is_ok());
    for dir in [missing, extra, plain, listed] {
        let _ = std::fs::remove_dir_all(dir);
    }
}
