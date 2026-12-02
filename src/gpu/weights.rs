//! The one entry point for binding checkpoint tensors (decision D-005).

use std::cell::OnceCell;
use std::fs::File;
use std::io::Read;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Context, Result};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use super::{Binding, Buffer, Gpu, BINDING_ALIGNMENT};
use crate::weights::Checkpoint;

/// Read size when filling a shifted shard buffer.
const READ_CHUNK: usize = 64 << 20;

/// How one shard was made available to the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardLoad {
    pub shard: usize,
    /// Bytes the data is shifted by inside its buffer (0 for a zero-copy shard).
    pub pad: usize,
    /// Bytes of memory added on top of the page cache (0 for a zero-copy shard).
    pub copied_bytes: usize,
    /// Time spent making the shard bindable.
    pub elapsed: Duration,
}

struct LoadedShard {
    buffer: Buffer,
    info: ShardLoad,
}

/// GPU-resident view of a checkpoint. Bind tensors with [`Weights::tensor`] and
/// [`Weights::tensor_at`] only: the returned [`Binding`] is always 4-byte aligned.
///
/// Shards are made resident on first use (or all at once by [`Weights::load_all`]), which for
/// a misaligned shard means reading the whole file into memory; do that at start-up.
pub struct Weights {
    gpu: Gpu,
    checkpoint: Arc<Checkpoint>,
    /// Per shard: bytes to shift the file contents by so every tensor is 4-byte aligned.
    pads: Vec<usize>,
    shards: Vec<OnceCell<LoadedShard>>,
}

impl Weights {
    /// Indexes the checkpoint and checks that every tensor of a shard has the same offset
    /// residue modulo 4 (so one shift fixes the whole shard). Loads nothing yet.
    pub fn new(gpu: &Gpu, checkpoint: &Arc<Checkpoint>) -> Result<Self> {
        let shard_count = checkpoint.shard_count();
        let mut residues: Vec<Option<usize>> = vec![None; shard_count];
        for name in checkpoint.names() {
            let tensor = checkpoint.get(name)?;
            let residue = tensor.offset % BINDING_ALIGNMENT;
            let seen = residues[tensor.shard].get_or_insert(residue);
            ensure!(
                *seen == residue,
                "tensors of shard {} have different offsets modulo {BINDING_ALIGNMENT} \
                 ({seen} and {residue}, the latter at {name}); one shift cannot align them",
                tensor.shard
            );
        }
        let pads = residues
            .iter()
            .map(|r| (BINDING_ALIGNMENT - r.unwrap_or(0)) % BINDING_ALIGNMENT)
            .collect();
        Ok(Self {
            gpu: gpu.clone(),
            checkpoint: Arc::clone(checkpoint),
            pads,
            shards: (0..shard_count).map(|_| OnceCell::new()).collect(),
        })
    }

    /// Binds tensor `name` at its first byte.
    pub fn tensor(&self, name: &str) -> Result<Binding<'_>> {
        self.tensor_at(name, 0)
    }

    /// Binds tensor `name` `byte_offset` bytes in (a multiple of 4, at most the tensor size),
    /// e.g. to address one expert of a stacked weight.
    pub fn tensor_at(&self, name: &str, byte_offset: usize) -> Result<Binding<'_>> {
        let tensor = self.checkpoint.get(name)?;
        ensure!(
            byte_offset.is_multiple_of(BINDING_ALIGNMENT) && byte_offset <= tensor.nbytes,
            "offset {byte_offset} into tensor {name} ({} bytes) must be a multiple of \
             {BINDING_ALIGNMENT} within the tensor",
            tensor.nbytes
        );
        let shard = self.shard(tensor.shard)?;
        Ok(shard
            .buffer
            .at(tensor.offset + self.pads[tensor.shard] + byte_offset))
    }

    /// The whole of shard `index` as one binding (resident after this call).
    pub fn shard_binding(&self, index: usize) -> Result<Binding<'_>> {
        Ok(self.shard(index)?.buffer.at(0))
    }

    /// Number of shards.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// All `N` shards as bindings, for kernels that take the whole checkpoint and pick tensors
    /// by offset ([`Weights::locate`]). Fails if the checkpoint has more than `N` shards.
    pub fn shard_bindings<const N: usize>(&self) -> Result<[Binding<'_>; N]> {
        ensure!(
            (1..=N).contains(&self.shards.len()),
            "kernel binds {N} shards, the checkpoint has {}",
            self.shards.len()
        );
        // A checkpoint with fewer shards fills the unused slots with shard 0: no tensor
        // table entry refers to them.
        let bindings = (0..N)
            .map(|i| self.shard_binding(i.min(self.shards.len() - 1)))
            .collect::<Result<Vec<_>>>()?;
        bindings
            .try_into()
            .map_err(|_| anyhow!("shard binding count changed"))
    }

    /// Where a binding returned by this object lives: `(shard, byte offset in the shard
    /// buffer)`. Lets a kernel receive all shards and pick tensors by offset.
    pub fn locate(&self, binding: Binding<'_>) -> Result<(usize, usize)> {
        let found = self.shards.iter().position(|cell| {
            cell.get()
                .is_some_and(|s| std::ptr::eq(&raw const s.buffer, binding.buffer()))
        });
        found
            .map(|shard| (shard, binding.offset()))
            .ok_or_else(|| anyhow!("binding does not point into a checkpoint shard"))
    }

    /// Makes every shard resident and reports how each was loaded.
    pub fn load_all(&self) -> Result<Vec<ShardLoad>> {
        (0..self.shards.len())
            .map(|i| self.shard(i).map(|s| s.info))
            .collect()
    }

    /// Load reports of the shards made resident so far.
    pub fn loaded(&self) -> Vec<ShardLoad> {
        self.shards
            .iter()
            .filter_map(|s| s.get().map(|s| s.info))
            .collect()
    }

    fn shard(&self, index: usize) -> Result<&LoadedShard> {
        let cell = self
            .shards
            .get(index)
            .ok_or_else(|| anyhow!("shard {index} out of range"))?;
        if let Some(loaded) = cell.get() {
            return Ok(loaded);
        }
        let start = Instant::now();
        let pad = self.pads[index];
        let buffer = if self.checkpoint.is_synthetic(index) {
            self.synthetic_buffer(index)?
        } else if pad == 0 {
            self.gpu.shard_buffer(&self.checkpoint, index)?
        } else {
            self.read_shifted(index, pad)?
        };
        let info = ShardLoad {
            shard: index,
            pad,
            copied_bytes: if pad == 0 && !self.checkpoint.is_synthetic(index) {
                0
            } else {
                buffer.len()
            },
            elapsed: start.elapsed(),
        };
        // Single-threaded cell: `set` cannot lose a race, and if it somehow did, the first
        // value is the one returned below.
        let _ = cell.set(LoadedShard { buffer, info });
        cell.get()
            .ok_or_else(|| anyhow!("shard {index} failed to initialise"))
    }

    /// The in-memory shard of converted tensors (see `layout`) as a buffer of its own.
    fn synthetic_buffer(&self, index: usize) -> Result<Buffer> {
        let bytes = self.checkpoint.shard_bytes(index);
        let buffer = self.gpu.alloc::<u8>(bytes.len())?;
        buffer.write(bytes)?;
        Ok(buffer)
    }

    /// Reads shard `index` from disk into a fresh shared buffer, `pad` bytes from its start.
    /// Bypasses the mapping so its pages stay untouched.
    fn read_shifted(&self, index: usize, pad: usize) -> Result<Buffer> {
        let path = self.checkpoint.shard_path(index);
        let file_len = self.checkpoint.shard_bytes(index).len();
        let len = file_len + pad;
        let page = objc2_foundation::NSPageSize();
        let allocated = len.next_multiple_of(page);
        ensure!(
            allocated <= self.gpu.device.maxBufferLength(),
            "shard {index} ({allocated} bytes) exceeds the device maximum buffer length"
        );
        let raw = self
            .gpu
            .device
            .newBufferWithLength_options(allocated, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                anyhow!("Metal could not allocate {allocated} bytes for shard {index}")
            })?;
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: `contents()` points at `allocated >= pad + file_len` writable bytes of
        // shared storage, exclusively ours: no command buffer has seen this buffer yet and
        // the `Buffer` wrapper is created only after this slice is dropped.
        let target = unsafe {
            std::slice::from_raw_parts_mut(raw.contents().as_ptr().cast::<u8>().add(pad), file_len)
        };
        for chunk in target.chunks_mut(READ_CHUNK) {
            file.read_exact(chunk)
                .with_context(|| format!("reading {}", path.display()))?;
        }
        Ok(Buffer::new(raw, len, None, false))
    }
}
