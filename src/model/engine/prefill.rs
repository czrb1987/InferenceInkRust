//! Batched prefill: a chunk of prompt tokens goes through the 48 visits together.
//!
//! Everything that is per token in [`Engine::step`] becomes per token of the chunk (the token
//! grid of the mix, norm, controller, router kernels; the GEMMs for projections and experts);
//! only the convolutions and the attention look across tokens, and they do so causally with
//! the state and caches from before the chunk.
//!
//! The rounding points are those of the single-token path (BF16 where the reference rounds), but
//! the numbers are not bit-identical to the same tokens fed one by one (SPEC section 4). The
//! batched path differs in three ways: the sums of the GEMMs and of the attention run on 8x8x8
//! matrix units in another order; the dequantised weights of the affine matrices
//! (`scale * code + bias`) are rounded to half (the expert weights are exact in half); and in the
//! tiled attention the softmax probabilities are rounded to half before they meet V (the decode
//! kernel keeps them in FP32). Queries, keys and values are BF16 values, exact in half. After a
//! chunk the caches, convolution states and position are those of the same tokens fed one by one
//! up to these differences, so decoding continues with the single-token kernels.
//!
//! Buffers of the chunk keep one row (or group of rows) per token, so a token's `stream`
//! holds `visits + 1` rows like the single-token engine's, its saved blocks and message bank
//! their own `MAX_STATES` rows. The scratch of the visit in progress is shared by all visits.
//! Every visit is a command buffer of its own: a chunk takes a second or more of GPU time.

use super::*;
use crate::model::attention::{PrefillAttention, PrefillInputs, PrefillOutputs, TILED_TOKENS};
use crate::model::blocks::{ControllerStrides, MixStrides};
use crate::model::experts::PrefillMoe;
use crate::model::state::ChunkSlots;

/// Columns of the relative-position mask per (token, head) row: `rel_extent` of the model.
const REL_EXTENT_MAX: usize = 1024;

/// Floats of one token's message readouts: every core layer's four rows.
fn message_stride(core_layers: usize) -> usize {
    core_layers * MESSAGE_QUERIES * HIDDEN
}

/// Scratch of the batched prefill, `chunk` tokens at most.
pub(super) struct PrefillBuffers {
    chunk: usize,
    tokens: Buffer,
    /// `[chunk, visits + 1, hidden]`.
    stream: Buffer,
    /// `[chunk, MAX_STATES, hidden]`.
    blocks: Buffer,
    bank: Buffer,
    /// `[chunk, core layers * 4, hidden]`: the readouts of the current pass.
    messages: Buffer,
    mixed: Buffer,
    blended: Buffer,
    attention_in: Buffer,
    /// Normalised (x, message) pairs of the controllers, half bits `[chunk, 3, 2 * hidden]`.
    controller_pair: Buffer,
    controller_hidden: Buffer,
    proj: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    /// Half bits, `[chunk + 16, 3072]`.
    heads_q: Buffer,
    heads_r: Buffer,
    /// BF16 bits of the relative mask, `[chunk, 24, 1024]`.
    rel_mask: Buffer,
    attended: Buffer,
    gated: Buffer,
    attn_out: Buffer,
    residual: Buffer,
    mlp_mixed: Buffer,
    mlp_blended: Buffer,
    mlp_in: Buffer,
    moe_out: Buffer,
    moe: PrefillMoe,
    compaction: Buffer,
}

impl PrefillBuffers {
    fn new(engine: &Engine, chunk: usize) -> Result<Self> {
        let gpu = &engine.model.gpu;
        let core = &engine.model.config.text.loop_config;
        let core_layers = core.core_end - core.core_start;
        ensure!(
            engine.model.config.text.rel_extent <= REL_EXTENT_MAX
                && engine.model.config.text.sliding_window_size <= REL_EXTENT_MAX,
            "the relative mask scratch is sized for a relative extent of {REL_EXTENT_MAX}"
        );
        let rows = |per_token: usize| gpu.alloc::<f32>(chunk * per_token);
        Ok(Self {
            chunk,
            tokens: gpu.alloc::<i32>(chunk)?,
            stream: rows((engine.visits.len() + 1) * HIDDEN)?,
            blocks: rows(MAX_STATES * HIDDEN)?,
            bank: rows(MAX_STATES * HIDDEN)?,
            messages: rows(message_stride(core_layers))?,
            mixed: rows(ATTENTION_INPUTS * HIDDEN)?,
            blended: rows(ATTENTION_INPUTS * HIDDEN)?,
            attention_in: rows(ATTENTION_INPUTS * HIDDEN)?,
            controller_pair: gpu.alloc::<u16>(chunk * ATTENTION_INPUTS * 2 * HIDDEN)?,
            controller_hidden: rows(ATTENTION_INPUTS * 64)?,
            proj: rows(PROJ_LEN)?,
            k_conv: rows(KV_ROW)?,
            v_conv: rows(KV_ROW)?,
            // The tiled attention loads the q rows of whole blocks of `TILED_TOKENS` tokens before
            // it tests which of them exist: the last threadgroup reads up to row
            // `tokens.next_multiple_of(TILED_TOKENS) - 1`, which for a chunk with
            // tokens % 24 in 1 ..= 7 is past `chunk + 16`.
            heads_q: gpu
                .alloc::<u16>((chunk + 16).max(chunk.next_multiple_of(TILED_TOKENS)) * Q_WIDTH)?,
            heads_r: rows(R_WIDTH)?,
            rel_mask: gpu.alloc::<u16>(chunk * HEADS * REL_EXTENT_MAX)?,
            // The tiled kernel does not use `attended` (it writes `gated`); a few floats fill the slot.
            attended: gpu.alloc::<f32>(4)?,
            gated: rows(Q_WIDTH)?,
            attn_out: rows(HIDDEN)?,
            residual: rows(HIDDEN)?,
            mlp_mixed: rows(HIDDEN)?,
            mlp_blended: rows(HIDDEN)?,
            mlp_in: rows(HIDDEN)?,
            moe_out: rows(HIDDEN)?,
            moe: PrefillMoe::new(gpu, &engine.model.expert_kernels, chunk)?,
            compaction: gpu.alloc::<u8>(engine.state.compaction_scratch_bytes())?,
        })
    }

    /// Bytes of scratch memory.
    fn bytes(&self) -> usize {
        [
            &self.tokens,
            &self.stream,
            &self.blocks,
            &self.bank,
            &self.messages,
            &self.mixed,
            &self.blended,
            &self.attention_in,
            &self.controller_pair,
            &self.controller_hidden,
            &self.proj,
            &self.k_conv,
            &self.v_conv,
            &self.heads_q,
            &self.heads_r,
            &self.rel_mask,
            &self.attended,
            &self.gated,
            &self.attn_out,
            &self.residual,
            &self.mlp_mixed,
            &self.mlp_blended,
            &self.mlp_in,
            &self.moe_out,
            &self.compaction,
        ]
        .iter()
        .map(|b| b.len())
        .sum::<usize>()
            + self.moe.bytes()
    }
}

impl<'m> Engine<'m> {
    /// Feeds `tokens` (at least one) through the model as chunks of up to
    /// [`EngineOptions::prefill_chunk`] tokens at once and returns what `want` asks for of the
    /// LAST token. The state afterwards equals that of [`Engine::step`] on each token in turn
    /// (up to the summation order of the GEMMs).
    pub fn prefill(&mut self, tokens: &[i32], want: Want) -> Result<StepOutput> {
        ensure!(!tokens.is_empty(), "prefill needs at least one token");
        self.ensure_settled()?;
        self.state.ensure_clean()?;
        for &token in tokens {
            self.check_token(token)?;
        }
        // All or nothing: a prompt that does not fit is refused before any chunk has run, not
        // after the chunks that do fit have changed the state.
        ensure!(
            self.state.position() + tokens.len() <= self.state.context(),
            "{} tokens after {} fed exceed the context of {} tokens; raise the context limit",
            tokens.len(),
            self.state.position(),
            self.state.context()
        );
        let chunk = self
            .options
            .prefill_chunk
            .clamp(1, self.state.max_chunk().min(tokens.len().max(1)));
        if self.prefill.as_ref().is_none_or(|p| p.chunk < chunk) {
            self.prefill = None;
            self.prefill = Some(PrefillBuffers::new(self, chunk)?);
        }
        let (mut gpu, mut wall, mut dispatches) = (Duration::ZERO, Duration::ZERO, 0usize);
        let mut start = 0;
        while start < tokens.len() {
            let end = (start + chunk).min(tokens.len());
            let last = end == tokens.len();
            let timing = self.prefill_chunk(&tokens[start..end], last, want)?;
            gpu += timing.gpu;
            wall += timing.wall;
            dispatches += timing.dispatches;
            start = end;
        }
        Ok(StepOutput {
            token: (want != Want::Nothing).then(|| self.next_token.read::<i32>()[0]),
            logits: (want == Want::Logits).then(|| self.logits.read::<f32>()),
            timing: StepTiming {
                gpu,
                wall,
                dispatches,
            },
        })
    }

    /// Bytes of scratch memory the batched prefill holds (zero before its first use).
    pub fn prefill_scratch_bytes(&self) -> usize {
        self.prefill.as_ref().map_or(0, PrefillBuffers::bytes)
    }

    /// The newest `rows` K and V cache rows of `visit` (BF16 bits, `[rows, 8, 128]`, oldest
    /// first); for inspection.
    pub fn cache_tail(&self, visit: usize, rows: usize) -> (Vec<u16>, Vec<u16>) {
        self.settle();
        self.state.tail(visit, rows)
    }

    fn prefill_chunk(&mut self, tokens: &[i32], last: bool, want: Want) -> Result<StepTiming> {
        let n = tokens.len();
        let slots = self.state.next_chunk(n)?;
        let pf = self.prefill.as_ref().context("prefill scratch")?;
        pf.tokens.write(tokens)?;
        // From here the GPU state changes pass by pass; it is the host's again once
        // `advance_chunk` ran.
        self.state.poison();
        let mut schedule = Schedule {
            x: 0,
            blocks: 0,
            prelude: None,
            bank: None,
        };
        let core = &self.model.config.text.loop_config;
        let (mut gpu, mut wall, mut dispatches) = (Duration::ZERO, Duration::ZERO, 0usize);
        let mut finish = |pass: Pass| -> Result<()> {
            dispatches += pass.dispatches();
            let timing = pass.finish()?;
            gpu += timing.gpu;
            wall += timing.wall;
            Ok(())
        };
        {
            let mut pass = self.model.gpu.pass()?;
            self.prefill_embed(&mut pass, pf, &slots)?;
            finish(pass)?;
        }
        if slots.compact {
            // The pass that moved the sliding rows has completed, and with it the save of the
            // rows a mark needs.
            self.state.note_compaction();
        }
        self.injected_failure()?;
        for (visit, &layer) in self.visits.iter().enumerate() {
            let mut pass = self.model.gpu.pass()?;
            if layer == core.core_start {
                self.prefill_enter_core(&mut pass, pf, &mut schedule, n, visit)?;
            }
            let messages = schedule
                .bank
                .filter(|_| layer < core.core_end)
                .map(|_| (layer - core.core_start) * MESSAGE_QUERIES);
            schedule.x = self
                .prefill_visit(&mut pass, pf, visit, layer, &mut schedule, messages, &slots)
                .with_context(|| format!("prefill visit {visit} (layer {layer})"))?;
            if last && visit + 1 == self.visits.len() {
                self.prefill_finish(&mut pass, pf, &schedule, n, want)?;
            }
            finish(pass)?;
        }
        self.state.advance_chunk(&slots);
        Ok(StepTiming {
            gpu,
            wall,
            dispatches,
        })
    }

    fn prefill_embed<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        pf: &'b PrefillBuffers,
        slots: &ChunkSlots,
    ) -> Result<()> {
        if slots.compact {
            self.state
                .encode_chunk_compaction(pass, &self.model.copier, &pf.compaction, slots)
                .context("compacting the sliding caches")?;
        }
        self.embedding.encode_tokens(
            pass,
            pf.tokens.at(0),
            pf.stream.at(0),
            slots.tokens,
            (self.visits.len() + 1) * HIDDEN,
        )
    }

    /// The start of every core pass, see [`Engine::enter_core`], for all tokens of the chunk.
    fn prefill_enter_core<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        pf: &'b PrefillBuffers,
        s: &mut Schedule,
        n: usize,
        visit: usize,
    ) -> Result<()> {
        let core = &self.model.config.text.loop_config;
        let stream_stride = (self.visits.len() + 1) * HIDDEN;
        let Some((prelude_x, prelude_blocks)) = s.prelude else {
            s.prelude = Some((s.x, s.blocks));
            return Ok(());
        };
        let first = prelude_blocks + 1;
        let count = s.blocks.saturating_sub(first);
        if count > 0 {
            self.model.copier.encode_rows(
                pass,
                pf.blocks.at(first * HIDDEN * F32),
                pf.bank.at(0),
                count * HIDDEN,
                n,
                (MAX_STATES * HIDDEN, MAX_STATES * HIDDEN),
            )?;
        }
        s.bank = Some((count, s.x));
        // Every core layer of this pass reads the same bank and partial with its own queries.
        let layer = self.visits[visit];
        let messaging = self.layers[layer]
            .messaging
            .as_ref()
            .with_context(|| format!("layer {layer} has a message bank but no queries"))?;
        let core_layers = core.core_end - core.core_start;
        messaging.readout.encode_tokens(
            pass,
            pf.bank.at(0),
            count,
            pf.stream.at(s.x * HIDDEN * F32),
            pf.messages.at(0),
            core_layers,
            n,
            MixStrides {
                blocks: MAX_STATES * HIDDEN,
                partial: stream_stride,
                out: message_stride(core_layers),
            },
        )?;
        s.x = prelude_x;
        s.blocks = prelude_blocks;
        Ok(())
    }

    /// One `DecoderLayer.__call__` for every token of the chunk, see [`Engine::encode_visit`].
    #[allow(clippy::too_many_arguments)]
    fn prefill_visit<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        pf: &'b PrefillBuffers,
        visit: usize,
        layer: usize,
        s: &mut Schedule,
        messages: Option<usize>,
        slots: &ChunkSlots,
    ) -> Result<usize> {
        let l = &self.layers[layer];
        let n = slots.tokens;
        let stream_stride = (self.visits.len() + 1) * HIDDEN;
        let core_layers = {
            let core = &self.model.config.text.loop_config;
            core.core_end - core.core_start
        };
        let messages_stride = message_stride(core_layers);
        let x = pf.stream.at(s.x * HIDDEN * F32);
        let state = self.state.visit(visit);
        let a = &l.attention;

        // Attention inputs: the mix, blended with the messages, normalised.
        let (mixed, mixed_stride) = match &l.attention_mix {
            Some(mix) => {
                mix.encode_tokens(
                    pass,
                    pf.blocks.at(0),
                    s.blocks,
                    x,
                    pf.mixed.at(0),
                    1,
                    n,
                    MixStrides {
                        blocks: MAX_STATES * HIDDEN,
                        partial: stream_stride,
                        out: ATTENTION_INPUTS * HIDDEN,
                    },
                )?;
                (pf.mixed.at(0), ATTENTION_INPUTS * HIDDEN)
            }
            None => (x, stream_stride),
        };
        match (&l.messaging, &l.attention_norm_messages, messages) {
            (Some(messaging), Some(norm), Some(first_row)) => {
                messaging.attention_controllers.encode_tokens(
                    pass,
                    mixed,
                    pf.messages.at(first_row * HIDDEN * F32),
                    pf.controller_pair.at(0),
                    pf.controller_hidden.at(0),
                    pf.blended.at(0),
                    n,
                    ControllerStrides {
                        x: mixed_stride,
                        message: messages_stride,
                        out: ATTENTION_INPUTS * HIDDEN,
                    },
                )?;
                norm.encode_tokens(
                    pass,
                    pf.blended.at(0),
                    pf.attention_in.at(0),
                    n,
                    ATTENTION_INPUTS * HIDDEN,
                    ATTENTION_INPUTS * HIDDEN,
                )?;
            }
            _ => l.attention_norm.encode_tokens(
                pass,
                mixed,
                pf.attention_in.at(0),
                n,
                mixed_stride,
                ATTENTION_INPUTS * HIDDEN,
            )?,
        }

        // Projections, k/v convolutions.
        let projections = match (&a.message_projections, messages.is_some()) {
            (Some(with_messages), true) => with_messages,
            _ => &a.projections,
        };
        projections.encode_gemm(
            pass,
            pf.attention_in.at(0),
            ATTENTION_INPUTS * HIDDEN,
            pf.proj.at(0),
            PROJ_LEN,
            n,
        )?;
        let proj_at = |offset: usize| pf.proj.at(offset * F32);
        match &a.convolutions {
            KvConvolutions::Static {
                k: conv_k,
                v: conv_v,
            } => {
                conv_k.encode_tokens(
                    pass,
                    proj_at(PROJ_K),
                    PROJ_LEN,
                    state.k_conv.at(0),
                    None,
                    Precision::Bf16,
                    pf.k_conv.at(0),
                    KV_ROW,
                    n,
                )?;
                conv_v.encode_tokens(
                    pass,
                    proj_at(PROJ_V),
                    PROJ_LEN,
                    state.v_conv.at(0),
                    None,
                    Precision::Bf16,
                    pf.v_conv.at(0),
                    KV_ROW,
                    n,
                )?;
            }
            KvConvolutions::Dynamic {
                k: conv_k,
                v: conv_v,
            } => {
                for (conv, taps, input, state_rows, out) in [
                    (conv_k, PROJ_TAPS_K, PROJ_K, &state.k_conv, &pf.k_conv),
                    (conv_v, PROJ_TAPS_V, PROJ_V, &state.v_conv, &pf.v_conv),
                ] {
                    conv.encode_tokens(
                        pass,
                        (proj_at(taps), PROJ_LEN),
                        (proj_at(input), PROJ_LEN),
                        state_rows.at(0),
                        (out.at(0), KV_ROW),
                        n,
                    )?;
                    self.model.block_kernels.encode_conv_state_update(
                        pass,
                        proj_at(input),
                        PROJ_LEN,
                        state_rows.at(0),
                        KV_ROW,
                        n,
                    )?;
                }
            }
        }

        // Attention.
        let append_row = if l.sliding {
            slots.sliding_row
        } else {
            slots.position
        };
        self.attention_core.encode_tokens(
            pass,
            PrefillAttention::Tiled,
            layer,
            slots.position,
            append_row,
            n,
            PrefillInputs {
                q: proj_at(PROJ_Q),
                r: proj_at(PROJ_R),
                sinks: proj_at(PROJ_SINK),
                gate: proj_at(PROJ_GATE),
                proj_stride: PROJ_LEN,
                k: pf.k_conv.at(0),
                v: pf.v_conv.at(0),
                kv_stride: KV_ROW,
            },
            state.keys.at(0),
            state.values.at(0),
            PrefillOutputs {
                heads_q: pf.heads_q.at(0),
                heads_r: pf.heads_r.at(0),
                rel_mask: pf.rel_mask.at(0),
                attended: pf.attended.at(0),
                gated: pf.gated.at(0),
            },
        )?;
        a.o_gemm
            .encode_gemm(pass, pf.gated.at(0), Q_WIDTH, pf.attn_out.at(0), HIDDEN, n)?;
        // The attention convolution takes the layer input as its residual, except at block
        // boundaries.
        l.attention_conv.encode_tokens(
            pass,
            pf.attn_out.at(0),
            HIDDEN,
            state.attn_conv.at(0),
            (!l.boundary).then_some((x, stream_stride)),
            Precision::Fp32,
            pf.residual.at(0),
            HIDDEN,
            n,
        )?;
        if l.boundary {
            ensure!(
                s.blocks + 1 < MAX_STATES,
                "more saved blocks than one mix reads"
            );
            self.model.copier.encode_rows(
                pass,
                x,
                pf.blocks.at(s.blocks * HIDDEN * F32),
                HIDDEN,
                n,
                (stream_stride, MAX_STATES * HIDDEN),
            )?;
            s.blocks += 1;
        }

        // The MLP half.
        l.mlp_mix.encode_tokens(
            pass,
            pf.blocks.at(0),
            s.blocks,
            pf.residual.at(0),
            pf.mlp_mixed.at(0),
            1,
            n,
            MixStrides {
                blocks: MAX_STATES * HIDDEN,
                partial: HIDDEN,
                out: HIDDEN,
            },
        )?;
        let hidden = match (&l.messaging, messages) {
            (Some(messaging), Some(first_row)) => {
                messaging.mlp_controller.encode_tokens(
                    pass,
                    pf.mlp_mixed.at(0),
                    pf.messages.at((first_row + 3) * HIDDEN * F32),
                    pf.controller_pair.at(0),
                    pf.controller_hidden.at(0),
                    pf.mlp_blended.at(0),
                    n,
                    ControllerStrides {
                        x: HIDDEN,
                        message: messages_stride,
                        out: HIDDEN,
                    },
                )?;
                pf.mlp_blended.at(0)
            }
            _ => pf.mlp_mixed.at(0),
        };
        l.post_attention_norm
            .encode_tokens(pass, hidden, pf.mlp_in.at(0), n, HIDDEN, HIDDEN)?;
        l.router.encode_tokens(pass, pf.mlp_in.at(0), n, &pf.moe)?;
        l.experts
            .encode_tokens(pass, n, &pf.moe, pf.moe_out.at(0))?;
        l.mlp_conv.encode_tokens(
            pass,
            pf.moe_out.at(0),
            HIDDEN,
            state.mlp_conv.at(0),
            Some((pf.residual.at(0), HIDDEN)),
            Precision::Bf16,
            pf.stream.at((visit + 1) * HIDDEN * F32),
            stream_stride,
            n,
        )?;
        Ok(visit + 1)
    }

    /// After the last visit of the last chunk: the final mix, norm and (when asked for) the
    /// unembedding of the last token, with the single-token kernels; its stream rows are
    /// copied to the engine's own `stream` so that [`Engine::stream`] reports it.
    fn prefill_finish<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        pf: &'b PrefillBuffers,
        s: &Schedule,
        n: usize,
        want: Want,
    ) -> Result<()> {
        let stream_stride = (self.visits.len() + 1) * HIDDEN;
        let last = n - 1;
        self.model.copier.encode(
            pass,
            pf.stream.at(last * stream_stride * F32),
            self.stream.at(0),
            stream_stride,
        )?;
        self.final_mix.encode(
            pass,
            pf.blocks.at(last * MAX_STATES * HIDDEN * F32),
            s.blocks,
            pf.stream.at((last * stream_stride + s.x * HIDDEN) * F32),
            self.final_mixed.at(0),
        )?;
        self.final_norm
            .encode(pass, self.final_mixed.at(0), self.hidden.at(0))?;
        if want != Want::Nothing {
            self.unembedding
                .encode(pass, self.hidden.at(0), self.logits.at(0))?;
            self.unembedding
                .encode_argmax(pass, self.logits.at(0), self.next_token.at(0))?;
        }
        Ok(())
    }
}
