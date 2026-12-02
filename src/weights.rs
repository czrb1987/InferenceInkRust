//! Zero-copy access to the safetensors shards of a checkpoint.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use memmap2::Mmap;
use serde_json::Value;

use crate::layout::{self, Format};

/// Element type of a stored tensor (safetensors spelling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    Bf16,
    I32,
    U32,
    U8,
}

impl Dtype {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "F32" => Self::F32,
            "BF16" => Self::Bf16,
            "I32" => Self::I32,
            "U32" => Self::U32,
            "U8" => Self::U8,
            other => bail!("unsupported dtype {other}"),
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Bf16 => "BF16",
            Self::I32 => "I32",
            Self::U32 => "U32",
            Self::U8 => "U8",
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::Bf16 => 2,
            Self::U8 => 1,
        }
    }
}

/// Location of one tensor inside a shard file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorRef {
    pub shard: usize,
    /// Absolute byte offset in the shard file.
    pub offset: usize,
    pub nbytes: usize,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

/// Maps a file read-only.
pub fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: the file is opened read-only and the checkpoint is never modified while the
    // process runs; truncating it underneath us would be a violation of that contract.
    unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))
}

/// Parses a safetensors header (8-byte little-endian length + JSON) and returns every tensor,
/// tagged with `shard`. Offsets are made absolute and checked against `file.len()`.
pub fn parse_header(file: &[u8], shard: usize) -> Result<HashMap<String, TensorRef>> {
    let len_bytes: [u8; 8] = file
        .get(..8)
        .context("file shorter than the 8-byte header length")?
        .try_into()?;
    let header_len = usize::try_from(u64::from_le_bytes(len_bytes))?;
    let data_start = header_len
        .checked_add(8)
        .filter(|&end| end <= file.len())
        .context("header length exceeds file size")?;
    let header: Value =
        serde_json::from_slice(&file[8..data_start]).context("parsing safetensors header")?;
    let entries = header.as_object().context("header is not a JSON object")?;

    let mut tensors = HashMap::with_capacity(entries.len());
    for (name, entry) in entries.iter().filter(|(k, _)| *k != "__metadata__") {
        let tensor = parse_entry(entry, shard, data_start, file.len())
            .with_context(|| format!("tensor {name}"))?;
        tensors.insert(name.clone(), tensor);
    }
    Ok(tensors)
}

fn parse_entry(
    entry: &Value,
    shard: usize,
    data_start: usize,
    file_len: usize,
) -> Result<TensorRef> {
    let dtype = Dtype::parse(entry["dtype"].as_str().context("missing dtype")?)?;
    let shape = entry["shape"]
        .as_array()
        .context("missing shape")?
        .iter()
        .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
        .collect::<Option<Vec<_>>>()
        .context("invalid shape")?;
    let range = entry["data_offsets"]
        .as_array()
        .context("missing data_offsets")?;
    let bound = |i: usize| {
        range
            .get(i)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .context("invalid data_offsets")
    };
    let (begin, end) = (bound(0)?, bound(1)?);
    ensure!(begin <= end, "data_offsets are reversed");
    // Header values are untrusted numbers: no arithmetic on them may wrap.
    let (offset, stop) = data_start
        .checked_add(begin)
        .zip(data_start.checked_add(end))
        .context("data_offsets overflow")?;
    ensure!(
        stop <= file_len,
        "data ends at {stop}, past the end of the file ({file_len}): truncated shard"
    );
    let nbytes = end - begin;
    let expected = shape
        .iter()
        .try_fold(dtype.size(), |acc, &d| acc.checked_mul(d))
        .context("shape overflows")?;
    ensure!(
        expected == nbytes,
        "shape {shape:?} of {} does not fill {nbytes} bytes",
        dtype.as_str()
    );
    Ok(TensorRef {
        shard,
        offset,
        nbytes,
        shape,
        dtype,
    })
}

/// The bundled draft model of the oQ3e conversion, not part of the text model.
const DRAFT_SHARD: &str = "mtp.safetensors";

/// Compares the shard files found with the ones `model.safetensors.index.json` lists (when the
/// checkpoint has that file), so that a missing or an extra shard is named instead of showing up
/// as a missing tensor or a duplicated one.
///
/// The oQ3e conversion ships its speculative-decoding draft as `mtp.safetensors`, which its index does
/// not list and the text path never reads: that one file is dropped from `paths` instead of
/// being reported as an extra shard.
fn verify_shards(dir: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    let index_path = dir.join("model.safetensors.index.json");
    let raw = match std::fs::read(&index_path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", index_path.display())),
    };
    let index: Value = serde_json::from_slice(&raw)
        .with_context(|| format!("parsing {}", index_path.display()))?;
    let listed: BTreeSet<&str> = index
        .get("weight_map")
        .and_then(Value::as_object)
        .with_context(|| format!("{} has no weight_map", index_path.display()))?
        .values()
        .filter_map(Value::as_str)
        .collect();
    if !listed.contains(DRAFT_SHARD) {
        paths.retain(|p| p.file_name().is_none_or(|n| n != DRAFT_SHARD));
    }
    let found: BTreeSet<&str> = paths
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
        .collect();
    let join = |names: Vec<&str>| names.join(", ");
    let missing = join(listed.difference(&found).copied().collect());
    let extra = join(found.difference(&listed).copied().collect());
    ensure!(
        missing.is_empty() && extra.is_empty(),
        "the shards in {} do not match {}: missing [{missing}], not listed [{extra}]",
        dir.display(),
        index_path.display()
    );
    Ok(())
}

/// The memory-mapped shards of a checkpoint and the tensor index over them.
pub struct Checkpoint {
    dir: PathBuf,
    paths: Vec<PathBuf>,
    shards: Vec<Mmap>,
    /// Converted and gathered tensors of a [`Format::Oq`] checkpoint: shard number
    /// `shards.len()`, kept in memory (see [`layout`]).
    synthetic: Vec<u8>,
    index: HashMap<String, TensorRef>,
    format: Format,
}

impl Checkpoint {
    /// Maps every `*.safetensors` file in `dir`, in file-name order.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("listing {}", dir.display()))?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<_>>()?;
        paths.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
        paths.sort();
        ensure!(
            !paths.is_empty(),
            "no .safetensors files in {}",
            dir.display()
        );
        verify_shards(dir, &mut paths)?;

        let mut shards = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (i, path) in paths.iter().enumerate() {
            let map = map_file(path)?;
            for (name, tensor) in parse_header(&map, i)
                .with_context(|| format!("reading header of {}", path.display()))?
            {
                if index.insert(name.clone(), tensor).is_some() {
                    bail!("tensor {name} appears in more than one shard");
                }
            }
            shards.push(map);
        }
        let format = Format::detect(index.keys().map(String::as_str));
        let synthetic = match format {
            Format::LmStudio => Vec::new(),
            Format::Oq => layout::add_canonical_names(&mut index, &shards)?.bytes,
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            paths,
            shards,
            synthetic,
            index,
            format,
        })
    }

    /// Which conversion of the model this is.
    pub fn format(&self) -> Format {
        self.format
    }

    /// Whether shard `i` is the in-memory shard of converted tensors, not a file.
    pub fn is_synthetic(&self, i: usize) -> bool {
        i == self.shards.len() && !self.synthetic.is_empty()
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Result<&TensorRef> {
        self.index
            .get(name)
            .ok_or_else(|| anyhow!("tensor {name} not in checkpoint {}", self.dir.display()))
    }

    /// Whole mapping of shard `i`, e.g. to wrap in one no-copy GPU buffer.
    pub fn shard_bytes(&self, i: usize) -> &[u8] {
        if self.is_synthetic(i) {
            &self.synthetic
        } else {
            &self.shards[i]
        }
    }

    /// File path of shard `i`.
    pub fn shard_path(&self, i: usize) -> &Path {
        &self.paths[i]
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len() + usize::from(!self.synthetic.is_empty())
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.get(name)?;
        Ok(&self.shard_bytes(t.shard)[t.offset..t.offset + t.nbytes])
    }

    fn typed_bytes(&self, name: &str, want: Dtype) -> Result<&[u8]> {
        let t = self.get(name)?;
        ensure!(
            t.dtype == want,
            "tensor {name} is {}, expected {}",
            t.dtype.as_str(),
            want.as_str()
        );
        self.bytes(name)
    }

    /// Copy of an `F32` tensor.
    pub fn f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self
            .typed_bytes(name, Dtype::F32)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Copy of a `BF16` tensor widened to f32 (BF16 is the upper half of an IEEE f32).
    pub fn bf16_as_f32(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self
            .typed_bytes(name, Dtype::Bf16)?
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect())
    }
}
