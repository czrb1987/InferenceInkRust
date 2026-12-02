use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, ensure, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLSize,
};

use super::buffer::{Binding, Element};
use super::kernel::Kernel;
use crate::weights::Checkpoint;

/// Largest constant payload Metal accepts through `setBytes`.
const MAX_PARAM_BYTES: usize = 4096;

/// Profiling mode: every dispatch runs in a command buffer of its own and its GPU time is
/// added to its kernel's row. Slow (one commit and wait per dispatch); measurement only.
static PROFILING: AtomicBool = AtomicBool::new(false);
static PROFILE: Mutex<BTreeMap<String, (usize, f64)>> = Mutex::new(BTreeMap::new());

/// Turns per-kernel profiling on or off for every pass created afterwards.
pub fn set_profiling(on: bool) {
    PROFILING.store(on, Ordering::Relaxed);
}

/// Whether per-kernel profiling is on ([`set_profiling`]): such passes cannot be committed
/// without waiting, so a caller that chains steps checks this before it encodes anything.
pub fn profiling_enabled() -> bool {
    PROFILING.load(Ordering::Relaxed)
}

/// Takes the profile collected so far: kernel name -> (dispatches, GPU seconds).
pub fn take_profile() -> BTreeMap<String, (usize, f64)> {
    std::mem::take(
        &mut *PROFILE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    )
}

/// Time spent by a finished [`Pass`].
#[derive(Debug, Clone, Copy)]
pub struct Timing {
    /// `GPUEndTime - GPUStartTime` of the command buffer.
    pub gpu: Duration,
    /// From `Gpu::pass` to the command buffer completing: encoding, commit, GPU, wake-up.
    pub wall: Duration,
}

/// One command buffer with one serial compute encoder. Dispatches execute in order; each
/// sees the writes of the previous ones.
///
/// The command buffer does not retain the buffers and kernels it uses (that costs CPU per
/// dispatch), so `'b` ties their lifetime to the pass: they cannot be dropped before
/// [`Pass::finish`] has waited for the GPU.
pub struct Pass<'b> {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    profiling: bool,
    profiled_gpu: f64,
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    started: Instant,
    /// The command buffer retains every buffer it uses (needed to commit it without waiting).
    retained: bool,
    /// Identity of the pipeline last bound, to skip redundant binds. Never dereferenced.
    last_pipeline: usize,
    dispatches: usize,
    ended: bool,
    resources: PhantomData<&'b ()>,
}

impl<'b> Pass<'b> {
    pub(crate) fn new(
        queue: &Retained<ProtocolObject<dyn MTLCommandQueue>>,
        retained: bool,
    ) -> Result<Self> {
        let started = Instant::now();
        let command_buffer = if retained {
            queue.commandBuffer()
        } else {
            queue.commandBufferWithUnretainedReferences()
        }
        .ok_or_else(|| anyhow!("Metal refused to create a command buffer"))?;
        let encoder = command_buffer
            .computeCommandEncoder()
            .ok_or_else(|| anyhow!("Metal refused to create a compute encoder"))?;
        Ok(Self {
            queue: queue.clone(),
            profiling: PROFILING.load(Ordering::Relaxed),
            profiled_gpu: 0.0,
            command_buffer,
            encoder,
            started,
            retained,
            last_pipeline: 0,
            dispatches: 0,
            ended: false,
            resources: PhantomData,
        })
    }

    /// Encodes one dispatch of `threadgroups` thread groups of `threads_per_group` threads.
    ///
    /// `bindings` go to buffer indices `0..n` and must match the kernel's declared count.
    /// `params`, if non-empty, is passed by value (`setBytes`) at buffer index `n`; the
    /// shader declares it as `constant T& p [[buffer(n)]]` with a struct of 4- or 8-byte
    /// scalars laid out like the slice.
    pub fn dispatch<P: Element>(
        &mut self,
        kernel: &'b Kernel,
        bindings: &[Binding<'b>],
        params: &[P],
        threadgroups: [usize; 3],
        threads_per_group: [usize; 3],
    ) -> Result<()> {
        ensure!(
            bindings.len() == kernel.buffer_count,
            "kernel {} takes {} buffers, got {}",
            kernel.name(),
            kernel.buffer_count,
            bindings.len()
        );
        let threads: usize = threads_per_group.iter().product();
        ensure!(
            threads > 0 && threads <= kernel.max_threads,
            "kernel {}: {threads} threads per group, pipeline allows 1..={}",
            kernel.name(),
            kernel.max_threads
        );
        ensure!(
            threadgroups.iter().all(|&n| n > 0),
            "kernel {}: empty grid {threadgroups:?}",
            kernel.name()
        );
        let param_bytes = std::mem::size_of_val(params);
        ensure!(
            param_bytes <= MAX_PARAM_BYTES,
            "kernel {}: {param_bytes} parameter bytes exceed the {MAX_PARAM_BYTES} limit",
            kernel.name()
        );

        let pipeline_id =
            std::ptr::from_ref::<ProtocolObject<_>>(&*kernel.pipeline) as *const () as usize;
        if pipeline_id != self.last_pipeline {
            self.encoder.setComputePipelineState(&kernel.pipeline);
            self.last_pipeline = pipeline_id;
        }
        for (index, binding) in bindings.iter().enumerate() {
            binding.validate()?;
            // SAFETY: the offset is within the buffer (`validate`) and 4-byte aligned. The
            // buffer outlives the pass (`'b`), which is what the unretained command buffer
            // requires.
            unsafe {
                self.encoder.setBuffer_offset_atIndex(
                    Some(binding.buffer.raw()),
                    binding.offset,
                    index,
                );
            }
        }
        if param_bytes > 0 {
            // SAFETY: `params` is `param_bytes` readable bytes; Metal copies them during
            // the call, so they need not outlive it.
            unsafe {
                self.encoder.setBytes_length_atIndex(
                    std::ptr::NonNull::from(params).cast(),
                    param_bytes,
                    bindings.len(),
                );
            }
        }
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            size(threadgroups),
            size(threads_per_group),
        );
        self.dispatches += 1;
        if self.profiling {
            self.flush_profiled(kernel.name())?;
        }
        Ok(())
    }

    /// Profiling mode: runs what is encoded (one dispatch), books its GPU time and opens a
    /// fresh command buffer.
    fn flush_profiled(&mut self, name: &str) -> Result<()> {
        self.encoder.endEncoding();
        self.command_buffer.commit();
        self.command_buffer.waitUntilCompleted();
        ensure!(
            self.command_buffer.status() == MTLCommandBufferStatus::Completed,
            "command buffer failed in kernel {name}"
        );
        let gpu = (self.command_buffer.GPUEndTime() - self.command_buffer.GPUStartTime()).max(0.0);
        self.profiled_gpu += gpu;
        {
            let mut profile = PROFILE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let row = profile.entry(name.to_owned()).or_insert((0, 0.0));
            row.0 += 1;
            row.1 += gpu;
        }
        self.command_buffer = self
            .queue
            .commandBufferWithUnretainedReferences()
            .ok_or_else(|| anyhow!("Metal refused to create a command buffer"))?;
        self.encoder = self
            .command_buffer
            .computeCommandEncoder()
            .ok_or_else(|| anyhow!("Metal refused to create a compute encoder"))?;
        self.last_pipeline = 0;
        Ok(())
    }

    /// Dispatches encoded so far.
    pub fn dispatches(&self) -> usize {
        self.dispatches
    }

    /// Commits the command buffer without waiting for it. Only a pass made by
    /// `Gpu::pass_retained` can be committed this way: its command buffer retains the buffers
    /// it uses, so they may be dropped or the engine moved while the GPU is still running it.
    /// The weights are no-copy views of the checkpoint's file mapping, which a retained Metal
    /// buffer does not keep alive: `checkpoint` goes into the [`InFlight`] and is released only
    /// after the GPU has finished. Not available in profiling mode (which runs every dispatch
    /// to completion).
    pub fn commit(mut self, checkpoint: Arc<Checkpoint>) -> Result<InFlight> {
        ensure!(
            self.retained,
            "only a retained pass can be committed without waiting"
        );
        ensure!(!self.profiling, "profiling passes cannot be committed");
        self.encoder.endEncoding();
        self.ended = true;
        self.command_buffer.commit();
        Ok(InFlight {
            command_buffer: self.command_buffer.clone(),
            started: self.started,
            dispatches: self.dispatches,
            waited: false,
            _checkpoint: checkpoint,
        })
    }

    /// Commits the command buffer, waits for it and returns its timing. Nothing else in this
    /// module blocks, except [`InFlight::wait`].
    pub fn finish(mut self) -> Result<Timing> {
        self.encoder.endEncoding();
        self.ended = true;
        self.command_buffer.commit();
        self.command_buffer.waitUntilCompleted();
        let wall = self.started.elapsed();
        if self.command_buffer.status() != MTLCommandBufferStatus::Completed {
            let cause = self.command_buffer.error().map_or_else(
                || "no error object".into(),
                |e| e.localizedDescription().to_string(),
            );
            return Err(anyhow!("command buffer failed: {cause}"));
        }
        let gpu = self.command_buffer.GPUEndTime() - self.command_buffer.GPUStartTime();
        Ok(Timing {
            gpu: Duration::from_secs_f64(gpu.max(0.0) + self.profiled_gpu),
            wall,
        })
    }
}

/// A committed, retained command buffer (see [`Pass::commit`]).
pub struct InFlight {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    started: Instant,
    dispatches: usize,
    waited: bool,
    /// Keeps the mapping the weight views point into alive until the GPU is done (fields drop
    /// after `Drop::drop`, which waits).
    _checkpoint: Arc<Checkpoint>,
}

impl InFlight {
    /// Dispatches in the command buffer.
    pub fn dispatches(&self) -> usize {
        self.dispatches
    }

    /// Blocks until the GPU has finished the command buffer, without consuming it: for reading
    /// what it writes while the step stays owned by its holder.
    pub fn wait_idle(&self) {
        self.command_buffer.waitUntilCompleted();
    }

    /// Blocks until the GPU has finished the command buffer. `wall` counts from the creation
    /// of its pass.
    pub fn wait(mut self) -> Result<Timing> {
        self.command_buffer.waitUntilCompleted();
        self.waited = true;
        let wall = self.started.elapsed();
        if self.command_buffer.status() != MTLCommandBufferStatus::Completed {
            let cause = self.command_buffer.error().map_or_else(
                || "no error object".into(),
                |e| e.localizedDescription().to_string(),
            );
            return Err(anyhow!("command buffer failed: {cause}"));
        }
        let gpu = self.command_buffer.GPUEndTime() - self.command_buffer.GPUStartTime();
        Ok(Timing {
            gpu: Duration::from_secs_f64(gpu.max(0.0)),
            wall,
        })
    }
}

impl Drop for InFlight {
    /// An in-flight step that is dropped is still waited for, so that nothing it touches is
    /// reused while the GPU runs it.
    fn drop(&mut self) {
        if !self.waited {
            self.command_buffer.waitUntilCompleted();
        }
    }
}

impl Drop for Pass<'_> {
    /// A pass dropped without `finish` is abandoned uncommitted; Metal requires its encoder
    /// to be ended first.
    fn drop(&mut self) {
        if !self.ended {
            self.encoder.endEncoding();
        }
    }
}

fn size([width, height, depth]: [usize; 3]) -> MTLSize {
    MTLSize {
        width,
        height,
        depth,
    }
}
