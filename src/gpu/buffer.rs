use std::sync::Arc;

use anyhow::{ensure, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::weights::Checkpoint;

/// Alignment Metal requires of every binding offset in `device` address space.
pub const BINDING_ALIGNMENT: usize = 4;

mod sealed {
    pub trait Sealed {}
}

/// Plain scalar types that are valid for every bit pattern and have no padding, so a buffer
/// can be viewed as a slice of them. Implemented for the Metal scalar types the kernels use.
pub trait Element: sealed::Sealed + Copy + 'static {}

macro_rules! element {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {}
    )*};
}
element!(u8, u16, u32, u64, i32, f32);

/// A Metal buffer in shared storage: scratch memory from `Gpu::alloc`, or a read-only
/// view of a checkpoint shard owned by [`Weights`](super::Weights).
pub struct Buffer {
    // Field order matters: the `MTLBuffer` must drop before the memory it may view.
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    writable: bool,
    _backing: Option<Arc<Checkpoint>>,
}

/// A buffer plus the byte offset at which a kernel's pointer starts.
#[derive(Clone, Copy)]
pub struct Binding<'b> {
    pub(crate) buffer: &'b Buffer,
    pub(crate) offset: usize,
}

impl Buffer {
    pub(crate) fn new(
        raw: Retained<ProtocolObject<dyn MTLBuffer>>,
        len: usize,
        backing: Option<Arc<Checkpoint>>,
        writable: bool,
    ) -> Self {
        Self {
            raw,
            len,
            writable,
            _backing: backing,
        }
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    /// Usable length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Binds the buffer at `offset` bytes from its start.
    pub fn at(&self, offset: usize) -> Binding<'_> {
        Binding {
            buffer: self,
            offset,
        }
    }

    /// Copies the buffer contents out as `T`s. The GPU must not be writing the buffer. Every pass
    /// is waited for by `Pass::finish`; the exception is a committed `InFlight` (the speculative
    /// step of `Engine::step_chained`), which the owner of the buffers must wait for before
    /// calling this (the engine's getters do).
    pub fn read<T: Element>(&self) -> Vec<T> {
        let count = self.len / size_of::<T>();
        let mut out = Vec::with_capacity(count);
        // SAFETY: `contents()` points at `self.len` readable bytes of shared storage, aligned
        // to at least 16 bytes, which covers `T`. `out` has room for `count` elements and
        // `T: Element` is valid for any bit pattern. The GPU is idle (the contract above).
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.raw.contents().as_ptr().cast::<T>(),
                out.as_mut_ptr(),
                count,
            );
            out.set_len(count);
        }
        out
    }

    /// Appends `len` bytes starting at byte `offset` to `out` (one copy, no zero-filling of the
    /// destination first). Same contract as [`Buffer::read_at`].
    pub fn extend_vec(&self, offset: usize, len: usize, out: &mut Vec<u8>) -> Result<()> {
        ensure!(
            offset.checked_add(len).is_some_and(|end| end <= self.len),
            "reading {len} bytes at {offset} from a {}-byte buffer",
            self.len
        );
        out.reserve(len);
        let at = out.len();
        // SAFETY: the source range is inside the buffer (checked) and the GPU is not writing it;
        // `out` has room for `len` more bytes (reserved) which the copy initialises before the
        // length covers them; CPU memory cannot overlap the buffer's shared storage.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.raw.contents().as_ptr().cast::<u8>().add(offset),
                out.as_mut_ptr().add(at),
                len,
            );
            out.set_len(at + len);
        }
        Ok(())
    }

    /// Copies `out.len()` bytes starting at byte `offset` out of the buffer. The GPU must not be
    /// writing that range (see [`Buffer::read`]); other ranges may be in use.
    pub fn read_at(&self, offset: usize, out: &mut [u8]) -> Result<()> {
        ensure!(
            offset
                .checked_add(out.len())
                .is_some_and(|end| end <= self.len),
            "reading {} bytes at {offset} from a {}-byte buffer",
            out.len(),
            self.len
        );
        // SAFETY: the range is inside the buffer (checked), `out` is CPU memory that cannot
        // overlap the buffer's shared storage, and the GPU is not writing the range.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.raw.contents().as_ptr().cast::<u8>().add(offset),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        Ok(())
    }

    /// Overwrites `data.len()` bytes starting at byte `offset`. Fails for read-only checkpoint
    /// views and when the range does not fit. The GPU must not be using that range.
    pub fn write_at(&self, offset: usize, data: &[u8]) -> Result<()> {
        ensure!(self.writable, "buffer is a read-only view of a checkpoint");
        ensure!(
            offset
                .checked_add(data.len())
                .is_some_and(|end| end <= self.len),
            "writing {} bytes at {offset} into a {}-byte buffer",
            data.len(),
            self.len
        );
        // SAFETY: the range is inside the writable scratch buffer (checked); `data` is CPU
        // memory and cannot overlap it; the GPU is not using the range (see `write`).
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.raw.contents().as_ptr().cast::<u8>().add(offset),
                data.len(),
            );
        }
        Ok(())
    }

    /// Overwrites the start of the buffer with `data`. Fails for read-only checkpoint views
    /// and when `data` does not fit.
    pub fn write<T: Element>(&self, data: &[T]) -> Result<()> {
        ensure!(self.writable, "buffer is a read-only view of a checkpoint");
        let bytes = std::mem::size_of_val(data);
        ensure!(
            bytes <= self.len,
            "writing {bytes} bytes into a {}-byte buffer",
            self.len
        );
        // SAFETY: `contents()` points at `self.len >= bytes` writable bytes of shared
        // storage (the buffer is scratch, so the memory is writable) and does not overlap
        // `data`, which lives in CPU-owned memory. The GPU is idle (see `read`).
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                self.raw.contents().as_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(())
    }
}

impl<'b> Binding<'b> {
    /// The buffer this binding points into.
    pub fn buffer(&self) -> &'b Buffer {
        self.buffer
    }

    /// Byte offset of the binding from the start of its buffer.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Checks the offset rules; the offset arithmetic is `u64`-safe on this 64-bit target.
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.offset.is_multiple_of(BINDING_ALIGNMENT),
            "binding offset {} is not {BINDING_ALIGNMENT}-byte aligned",
            self.offset
        );
        ensure!(
            self.offset <= self.buffer.len,
            "binding offset {} is past the end of a {}-byte buffer",
            self.offset,
            self.buffer.len
        );
        Ok(())
    }
}
