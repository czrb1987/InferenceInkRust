//! Metal compute runtime: device, buffers (including zero-copy views of the checkpoint),
//! runtime-compiled kernels and single-command-buffer passes.
//!
//! All `unsafe` of the GPU layer lives in this module tree; the public API is safe.
//!
//! # Offset rules (Apple silicon, macOS)
//!
//! A binding offset is a byte offset into a buffer and must be a multiple of 4
//! ([`BINDING_ALIGNMENT`]). Measured on the M1 Max: the Metal validation layer asserts on any
//! other offset, and without it the hardware silently rounds the offset (and any misaligned
//! pointer a shader forms from it) down to a multiple of 4, so the kernel reads the wrong
//! bytes. `Pass::dispatch` therefore rejects such bindings.
//!
//! The safetensors headers of this checkpoint are not padded, so the data region of a shard
//! can start at any file offset modulo 4 (decision D-005). [`Weights`] is the only way to bind
//! checkpoint tensors: a shard whose data is aligned stays a zero-copy view of the mapping; a
//! misaligned shard is read once into an aligned buffer, shifted by the missing 1..=3 bytes,
//! and every binding it hands out already includes that shift. Kernels never see the skew.

mod buffer;
mod kernel;
mod pass;
mod weights;

use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions};

use crate::weights::Checkpoint;

pub use buffer::{Binding, Buffer, Element, BINDING_ALIGNMENT};
pub use kernel::{Kernel, Library};
pub use pass::{profiling_enabled, set_profiling, take_profile, InFlight, Pass, Timing};
pub use weights::{ShardLoad, Weights};

/// Source prepended to every shader file: headers and helpers shared by all kernels.
pub const COMMON_SHADER: &str = include_str!("../../shaders/common.metal");

/// Kernels used by the GPU tests only.
pub const TEST_SHADER: &str = include_str!("../../shaders/test.metal");

/// Device limits the kernels are designed against, as reported by Metal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    pub device_name: String,
    /// Largest `MTLBuffer` in bytes.
    pub max_buffer_length: usize,
    /// Threads per threadgroup, per axis and in total, as reported by the device.
    pub max_threads_per_threadgroup: [usize; 3],
    /// Threadgroup memory per threadgroup in bytes.
    pub max_threadgroup_memory: usize,
    /// Memory the OS recommends keeping resident, in bytes.
    pub recommended_working_set: u64,
    /// Page size Metal requires for no-copy buffers.
    pub page_size: usize,
}

/// The system GPU and its command queue.
#[derive(Clone)]
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl Gpu {
    /// Opens the system default Metal device and creates one command queue on it.
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| anyhow!("Metal device refused to create a command queue"))?;
        Ok(Self { device, queue })
    }

    /// Limits of the device, for sizing grids and buffers.
    pub fn limits(&self) -> Limits {
        let threads = self.device.maxThreadsPerThreadgroup();
        Limits {
            device_name: self.device.name().to_string(),
            max_buffer_length: self.device.maxBufferLength(),
            max_threads_per_threadgroup: [threads.width, threads.height, threads.depth],
            max_threadgroup_memory: self.device.maxThreadgroupMemoryLength(),
            recommended_working_set: self.device.recommendedMaxWorkingSetSize(),
            page_size: objc2_foundation::NSPageSize(),
        }
    }

    /// Zero-initialised shared-storage buffer of `len` elements of `T`, readable and
    /// writable from the CPU through [`Buffer::read`] and [`Buffer::write`].
    pub fn alloc<T: Element>(&self, len: usize) -> Result<Buffer> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .filter(|&b| b > 0)
            .with_context(|| {
                format!("cannot allocate {len} elements of {} bytes", size_of::<T>())
            })?;
        let raw = self
            .device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("Metal could not allocate a {bytes}-byte buffer"))?;
        // `newBufferWithLength` hands out zero-filled memory.
        Ok(Buffer::new(raw, bytes, None, true))
    }

    /// One no-copy buffer over the whole mapping of shard `shard`; `Checkpoint` offsets are
    /// valid byte offsets into it, so only a shard whose data is 4-byte aligned may be bound
    /// through it (checked by [`Weights`], the public entry point). Read-only.
    pub(crate) fn shard_buffer(
        &self,
        checkpoint: &Arc<Checkpoint>,
        shard: usize,
    ) -> Result<Buffer> {
        anyhow::ensure!(
            shard < checkpoint.shard_count(),
            "shard {shard} out of range (checkpoint has {})",
            checkpoint.shard_count()
        );
        let bytes = checkpoint.shard_bytes(shard);
        let page = objc2_foundation::NSPageSize();
        let mapped = bytes.len().next_multiple_of(page);
        anyhow::ensure!(
            (bytes.as_ptr() as usize).is_multiple_of(page),
            "shard {shard} mapping is not page-aligned"
        );
        anyhow::ensure!(
            mapped <= self.device.maxBufferLength(),
            "shard {shard} ({mapped} bytes) exceeds the device maximum buffer length"
        );
        let pointer = std::ptr::NonNull::from(bytes).cast();
        // SAFETY: `pointer` is the start of a read-only file mapping, page-aligned (checked
        // above). The kernel maps whole pages, so the `mapped` bytes (the file length rounded
        // up to the page size) are all addressable; the tail of the last page reads as zero.
        // The mapping is owned by `checkpoint`, which the returned `Buffer` keeps alive and
        // drops after the `MTLBuffer`, so the memory outlives every use of the buffer. No
        // deallocator is installed because Metal does not own the memory. The GPU only reads
        // through this buffer: `Buffer::write` refuses to touch it.
        let raw = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pointer,
                    mapped,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or_else(|| anyhow!("Metal refused the no-copy buffer over shard {shard}"))?;
        Ok(Buffer::new(
            raw,
            bytes.len(),
            Some(Arc::clone(checkpoint)),
            false,
        ))
    }

    /// Compiles `source` (preceded by [`COMMON_SHADER`]) with fast math off.
    pub fn library(&self, source: &str) -> Result<Library> {
        Library::compile(&self.device, source)
    }

    /// Starts a command buffer with one compute encoder; see [`Pass`].
    pub fn pass(&self) -> Result<Pass<'_>> {
        Pass::new(&self.queue, false)
    }

    /// Like [`Gpu::pass`], but the command buffer retains what it uses (a little more CPU per
    /// dispatch), so that [`Pass::commit`] can hand it to the GPU without waiting.
    pub fn pass_retained(&self) -> Result<Pass<'_>> {
        Pass::new(&self.queue, true)
    }
}
