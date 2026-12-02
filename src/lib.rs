//! InferenceInkRust (crate `inkling-native`): a Rust + Metal inference engine for Inkling 2 Mini. See `SPEC.md`.

use std::path::PathBuf;

/// Checkpoint directory: `INKLING_MODEL_DIR`, or the LM Studio location of the 4-bit build.
pub fn default_model_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("INKLING_MODEL_DIR") {
        return PathBuf::from(dir);
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join(".lmstudio/models/lmstudio-community/Inkling-2-Mini-MLX-4bit")
}

/// For a test run where the checkpoint is not installed (CI): true, after saying so, when
/// `INKLING_SKIP_CHECKPOINT` is set and [`default_model_dir`] holds no checkpoint. Without the
/// variable a missing checkpoint fails the tests that need it, so a local run cannot pass by
/// skipping them unnoticed.
#[doc(hidden)]
pub fn skip_without_checkpoint(test: &str) -> bool {
    if std::env::var_os("INKLING_SKIP_CHECKPOINT").is_none()
        || default_model_dir().join("config.json").is_file()
    {
        return false;
    }
    eprintln!("skipped {test}: no checkpoint (INKLING_SKIP_CHECKPOINT is set)");
    true
}

/// Directory holding the golden tensors: `INKLING_GOLDEN_DIR`, or `golden/` in the crate.
pub fn golden_dir() -> PathBuf {
    std::env::var_os("INKLING_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("golden"))
}
pub mod config;
pub mod golden;
pub mod gpu;
pub mod layout;
pub mod model;
pub mod sample;
pub mod weights;

pub mod anthropic;
pub mod app_api;
pub mod archive;
pub mod archiving;
pub mod chat;
pub mod generate;
pub mod server;
pub mod tokenizer;
