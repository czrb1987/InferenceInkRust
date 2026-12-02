//! Reader for the golden tensors written by `tools/dump_golden.py`, and the error metrics the
//! parity gates of `SPEC.md` section 4 use.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;

use crate::weights::{map_file, parse_header, Dtype, TensorRef};

/// `<name>.json` next to the tensors.
#[derive(Debug, Clone, Deserialize)]
pub struct Meta {
    pub prompt: String,
    pub rendered: String,
    pub n_prompt: usize,
    pub n_generate: usize,
    pub recorded_steps: Vec<usize>,
    pub tokens: Vec<i32>,
    pub generated_text: String,
}

/// One golden file: `<name>.safetensors` (memory-mapped), with `<name>.json` when opened by
/// [`Golden::open`]. Trace files (`tools/dump_trace.py`) carry no metadata.
pub struct Golden {
    meta: Option<Meta>,
    map: Mmap,
    index: HashMap<String, TensorRef>,
}

/// Key of a per-visit tensor, e.g. `s0.v12.x_out`.
pub fn visit_key(step: usize, visit: usize, name: &str) -> String {
    format!("s{step}.v{visit}.{name}")
}

impl Golden {
    /// `path` is the `.safetensors` file; the metadata is read from the `.json` beside it.
    pub fn open(path: &Path) -> Result<Self> {
        let json_path = path.with_extension("json");
        let meta = serde_json::from_slice(
            &std::fs::read(&json_path)
                .with_context(|| format!("reading {}", json_path.display()))?,
        )
        .with_context(|| format!("parsing {}", json_path.display()))?;
        let mut golden = Self::open_tensors(path)?;
        golden.meta = Some(meta);
        Ok(golden)
    }

    /// Opens a tensor file that has no `.json` beside it (a trace). [`Golden::meta`] panics
    /// on such a file.
    pub fn open_tensors(path: &Path) -> Result<Self> {
        let map = map_file(path)?;
        let index = parse_header(&map, 0)
            .with_context(|| format!("reading header of {}", path.display()))?;
        Ok(Self {
            meta: None,
            map,
            index,
        })
    }

    /// Metadata of a file opened with [`Golden::open`].
    pub fn meta(&self) -> &Meta {
        self.meta
            .as_ref()
            .expect("Golden::meta called on a file opened with open_tensors")
    }

    /// Shape of a tensor as stored (traces keep natural shapes such as `[1, 24, 1, 128]`).
    pub fn shape(&self, key: &str) -> Result<&[usize]> {
        self.index
            .get(key)
            .map(|t| t.shape.as_slice())
            .with_context(|| format!("golden tensor {key} not found"))
    }

    pub fn has(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    fn raw(&self, key: &str, want: Dtype) -> Result<&[u8]> {
        let t = self
            .index
            .get(key)
            .with_context(|| format!("golden tensor {key} not found"))?;
        ensure!(
            t.dtype == want,
            "golden tensor {key} is {}, expected {}",
            t.dtype.as_str(),
            want.as_str()
        );
        Ok(&self.map[t.offset..t.offset + t.nbytes])
    }

    pub fn f32(&self, key: &str) -> Result<Vec<f32>> {
        Ok(self
            .raw(key, Dtype::F32)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn i32(&self, key: &str) -> Result<Vec<i32>> {
        Ok(self
            .raw(key, Dtype::I32)?
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

/// `sqrt(sum((got - want)^2) / sum(want^2))`; 0 when both are all zero, infinite when only
/// `want` is.
pub fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "rel_rms: length mismatch");
    let (mut err, mut norm) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        err += d * d;
        norm += f64::from(w) * f64::from(w);
    }
    if err == 0.0 {
        0.0
    } else {
        (err / norm).sqrt()
    }
}

pub fn max_abs_diff(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "max_abs_diff: length mismatch");
    got.iter()
        .zip(want)
        .map(|(&g, &w)| (f64::from(g) - f64::from(w)).abs())
        .fold(0.0, f64::max)
}
