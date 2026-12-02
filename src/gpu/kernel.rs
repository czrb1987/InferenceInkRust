use anyhow::{anyhow, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode,
};

use super::COMMON_SHADER;

/// A compiled shader library: [`COMMON_SHADER`] followed by one shader file.
pub struct Library {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

/// A compute pipeline state (built once) and the number of buffers its entry point takes.
pub struct Kernel {
    pub(crate) pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(crate) buffer_count: usize,
    pub(crate) max_threads: usize,
    name: String,
}

impl Library {
    pub(crate) fn compile(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        source: &str,
    ) -> Result<Self> {
        let options = MTLCompileOptions::new();
        // The reference kernels are built in "safe" math mode: rounding points matter for
        // parity, so no reassociation, no NaN/inf assumptions, precise transcendental
        // functions. `setMathMode` supersedes the deprecated `setFastMathEnabled`.
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        options.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let full = format!("{COMMON_SHADER}\n{source}");
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(&full), Some(&options))
            .map_err(|e| anyhow!("compiling shaders: {}", e.localizedDescription()))?;
        Ok(Self {
            device: device.clone(),
            library,
        })
    }

    /// Builds the pipeline state of entry point `name`, which takes `buffer_count` buffers
    /// (the bytes argument, if any, comes after them).
    pub fn kernel(&self, name: &str, buffer_count: usize) -> Result<Kernel> {
        let function = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| anyhow!("no kernel named {name} in the library"))?;
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| anyhow!("pipeline for {name}: {}", e.localizedDescription()))?;
        let max_threads = pipeline.maxTotalThreadsPerThreadgroup();
        Ok(Kernel {
            pipeline,
            buffer_count,
            max_threads,
            name: name.to_owned(),
        })
    }
}

impl Kernel {
    /// Entry-point name, for error messages.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Largest thread count per threadgroup this pipeline supports.
    pub fn max_threads_per_threadgroup(&self) -> usize {
        self.max_threads
    }
}
