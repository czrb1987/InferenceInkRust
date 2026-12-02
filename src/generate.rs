//! Text generation on top of a token engine: sampling, reasoning/content channels, stop
//! strings, EOS and incremental UTF-8 decoding. The engine is a trait so that everything here
//! is testable with a scripted fake and no GPU.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

use crate::model::engine::{Engine, Want};
use crate::sample::{Sampler, SamplerOptions};
use crate::tokenizer::Tokenizer;

/// What the generation loop needs from an inference engine.
pub trait TokenEngine {
    /// Starts a new sequence.
    fn reset(&mut self) -> Result<()>;
    /// Extends the state with `token` (prefill); nothing is read back.
    fn feed(&mut self, token: u32) -> Result<()>;
    /// Extends the state with `tokens` in order, like repeated [`TokenEngine::feed`]; engines
    /// with a batched prefill override it.
    fn feed_many(&mut self, tokens: &[u32]) -> Result<()> {
        for &token in tokens {
            self.feed(token)?;
        }
        Ok(())
    }
    /// [`TokenEngine::feed_many`] through the batched prefill however few tokens there are. An
    /// engine whose few-token feeds take another numeric path (the native one steps below
    /// [`BATCHED_PREFILL_MIN`]) overrides it: a prompt fed in pieces (a restore point in the
    /// middle of a chunk) gives the logits of the unbroken chunk only through the batched path.
    fn feed_batched(&mut self, tokens: &[u32]) -> Result<()> {
        self.feed_many(tokens)
    }
    /// Feeds `token` and returns the arg-max next token (and the logits when asked for).
    fn step(&mut self, token: u32, logits: bool) -> Result<Step>;
    /// [`TokenEngine::step`] without logits, for greedy decoding, where the caller feeds back
    /// exactly the token it got (the first call of a sequence may feed any token). An engine may
    /// run ahead on that promise; it does not have to be possible to continue the sequence in
    /// any other way afterwards without a `reset`.
    fn step_greedy(&mut self, token: u32) -> Result<Step> {
        self.step(token, false)
    }
    /// Largest sequence (prompt plus generated tokens) the engine can hold.
    fn context(&self) -> usize;
    /// Tokens the engine's sequence holds now (fed and not rewound), when it can say. A caller
    /// that continues a sequence ([`Generation::resume`]) checks its claim against it.
    fn position(&self) -> Option<usize> {
        None
    }
    /// Tokens the live restore point holds, when there is one and the engine can say.
    fn marked_position(&self) -> Option<usize> {
        None
    }
    /// Records a restore point at the current position (one at a time); see
    /// `Engine::mark`. Engines without the feature refuse.
    fn mark(&mut self) -> Result<()> {
        bail!("this engine cannot mark a restore point")
    }
    /// Returns to the last [`TokenEngine::mark`] exactly (`Engine::rewind_to_mark`).
    fn rewind_to_mark(&mut self) -> Result<()> {
        bail!("this engine cannot rewind to a restore point")
    }
    /// Whether a sequence decoded with [`TokenEngine::step_greedy`] can be continued (fed more
    /// tokens) instead of needing a `reset`. The native engine's chained steps cannot: one
    /// speculative step is left in flight (only `reset` or `rewind_to_mark` discards it).
    fn continues_after_greedy(&self) -> bool {
        true
    }

    // The hooks below belong to the state archive (`crate::archiving`); an engine without one
    // answers with these defaults and nothing changes.

    /// Tokens of the longest archived state that is a prefix of `prompt` (0: none); with `whole`
    /// the prompt itself may be that prefix, else it must be a proper one (a request still has
    /// its last token to feed).
    fn archived_prefix(&self, _prompt: &[u32], _whole: bool) -> usize {
        0
    }
    /// Replaces the engine's sequence by the longest archived prefix of `prompt` and sets a
    /// restore point there; returns the tokens restored (0: nothing was done). An error leaves
    /// the engine in an undefined state: `reset` it.
    fn restore_archived(&mut self, _prompt: &[u32], _whole: bool) -> Result<usize> {
        Ok(0)
    }
    /// Asks the archive to keep a snapshot where the sequence reaches position `at` (a multiple of
    /// 8), for the request about to run: the end of the part of the prompt later conversations
    /// share. `None` for a request that continues a sequence already archived.
    fn archive_anchor(&mut self, _at: Option<usize>) {}
    /// The sequence is at rest (a generation ended): everything fed so far is queued for the
    /// archive, with a snapshot of the state when the engine can take one.
    fn archive_sync(&mut self) {}
}

pub struct Step {
    pub token: u32,
    pub logits: Option<Vec<f32>>,
}

/// Shorter prompt heads are fed token by token. Measured (`inkling bench --prompt-tokens N`):
/// a batched chunk costs about 120 ms however short it is (every expert's weights are read), a
/// single-token step 16 ms; 4 tokens 131 ms against 64, 8 tokens 150 against 128, 16 tokens
/// 174 against 256.
pub const BATCHED_PREFILL_MIN: usize = 10;

/// The real engine together with its context limit (the engine does not expose it).
pub struct NativeEngine<'e, 'm> {
    engine: &'e mut Engine<'m>,
    context: usize,
}

impl<'e, 'm> NativeEngine<'e, 'm> {
    pub fn new(engine: &'e mut Engine<'m>, context: usize) -> Self {
        Self { engine, context }
    }

    pub(crate) fn engine(&self) -> &Engine<'m> {
        self.engine
    }

    pub(crate) fn engine_mut(&mut self) -> &mut Engine<'m> {
        self.engine
    }
}

impl TokenEngine for NativeEngine<'_, '_> {
    fn reset(&mut self) -> Result<()> {
        self.engine.reset()
    }

    fn feed(&mut self, token: u32) -> Result<()> {
        self.engine.step(i32::try_from(token)?, Want::Nothing)?;
        Ok(())
    }

    fn feed_many(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.len() < BATCHED_PREFILL_MIN {
            for &token in tokens {
                self.feed(token)?;
            }
            return Ok(());
        }
        self.feed_batched(tokens)
    }

    fn feed_batched(&mut self, tokens: &[u32]) -> Result<()> {
        let ids = tokens
            .iter()
            .map(|&t| i32::try_from(t).map_err(anyhow::Error::from))
            .collect::<Result<Vec<_>>>()?;
        self.engine.prefill(&ids, Want::Nothing)?;
        Ok(())
    }

    fn step(&mut self, token: u32, logits: bool) -> Result<Step> {
        let want = if logits { Want::Logits } else { Want::Token };
        let out = self.engine.step(i32::try_from(token)?, want)?;
        Ok(Step {
            token: u32::try_from(out.token.context("engine returned no token")?)?,
            logits: out.logits,
        })
    }

    fn step_greedy(&mut self, token: u32) -> Result<Step> {
        let out = self.engine.step_chained(i32::try_from(token)?)?;
        Ok(Step {
            token: u32::try_from(out.token.context("engine returned no token")?)?,
            logits: None,
        })
    }

    fn context(&self) -> usize {
        self.context
    }

    fn position(&self) -> Option<usize> {
        Some(self.engine.position())
    }

    fn marked_position(&self) -> Option<usize> {
        self.engine.marked_position()
    }

    fn mark(&mut self) -> Result<()> {
        self.engine.mark()
    }

    fn rewind_to_mark(&mut self) -> Result<()> {
        self.engine.rewind_to_mark()
    }

    fn continues_after_greedy(&self) -> bool {
        false
    }
}

/// The text side of a tokenizer.
pub trait Vocab {
    fn decode(&self, ids: &[u32]) -> Result<String>;
    /// Special tokens never appear in the output text.
    fn is_special(&self, id: u32) -> bool;
}

impl Vocab for Tokenizer {
    fn decode(&self, ids: &[u32]) -> Result<String> {
        Tokenizer::decode(self, ids)
    }

    fn is_special(&self, id: u32) -> bool {
        Tokenizer::is_special(self, id)
    }
}

/// Token ids that frame the model's messages (see `chat_template.jinja`).
#[derive(Debug, Clone, Copy)]
pub struct Markers {
    pub message_model: u32,
    pub content_thinking: u32,
    pub content_text: u32,
    /// `<|content_invoke_tool_json|>`: ends the header (the tool's name) of a tool call message.
    pub content_invoke: u32,
    pub end_message: u32,
}

impl Markers {
    /// Looks the ids up in the tokenizer by their token text.
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Self> {
        let id = |name: &str| {
            tokenizer
                .token_id(name)
                .with_context(|| format!("the tokenizer has no token {name}"))
        };
        Ok(Self {
            message_model: id("<|message_model|>")?,
            content_thinking: id("<|content_thinking|>")?,
            content_text: id("<|content_text|>")?,
            content_invoke: id("<|content_invoke_tool_json|>")?,
            end_message: id("<|end_message|>")?,
        })
    }
}

/// `eos_token_id` of config.json: one id or a list.
pub fn eos_token_ids(dir: &Path) -> Result<Vec<u32>> {
    let path = dir.join("config.json");
    let root: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    let Some(value) = root
        .get("eos_token_id")
        .or_else(|| root.pointer("/text_config/eos_token_id"))
    else {
        bail!(
            "{} has no eos_token_id: the generation could not tell when the model is done",
            path.display()
        );
    };
    let listed = match value {
        serde_json::Value::Array(list) => list.iter().collect(),
        single => vec![single],
    };
    let ids = listed
        .into_iter()
        .map(|v| {
            v.as_i64()
                .and_then(|id| u32::try_from(id).ok())
                .with_context(|| format!("eos_token_id entry {v} is not a token id"))
        })
        .collect::<Result<Vec<u32>>>()?;
    ensure!(
        !ids.is_empty(),
        "{} has an empty eos_token_id",
        path.display()
    );
    Ok(ids)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    Reasoning,
    Content,
    /// A complete tool call: the text is `{"name":NAME,"arguments":{...}}`.
    ToolCall,
    /// Only with [`Generation::stream_tool_args`]: a tool call has begun; the text is its name.
    /// The `args` value of the model's own JSON follows as `ToolArgs` pieces (D-023, amended).
    ToolStart,
    /// A piece of the model's JSON text of the `args` value, cut at character boundaries.
    ToolArgs,
    /// The streamed call is over: the text is `ok` (well-formed), `malformed` (the model ended it,
    /// but it is not a valid call) or `cut` (the generation ended inside it). Nothing is repaired.
    ToolEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    /// The model fell into a loop: the same short run of tokens over and over (see
    /// [`LoopGuard`]). Greedy decoding cannot leave such a loop by itself.
    Repetition,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            // The OpenAI vocabulary has no word for it; the answer was cut short all the same.
            Self::Repetition => "length",
        }
    }
}

/// Longest period (in tokens) of a loop the guard recognises.
pub const LOOP_MAX_PERIOD: usize = 64;
/// How many tokens in a row must repeat what came one period earlier before the generation
/// is ended. Long enough for real text that repeats (a row of zeros in a table of numbers, a
/// ruler of dashes), short enough to cost a few seconds instead of the whole context.
pub const LOOP_RUN: usize = 512;

/// Notices a generation that only repeats itself: for every period up to
/// [`LOOP_MAX_PERIOD`] it counts how many tokens in a row equal the token one period back.
#[derive(Debug, Clone)]
pub struct LoopGuard {
    recent: [u32; LOOP_MAX_PERIOD],
    seen: usize,
    runs: [u32; LOOP_MAX_PERIOD],
}

impl Default for LoopGuard {
    fn default() -> Self {
        Self {
            recent: [0; LOOP_MAX_PERIOD],
            seen: 0,
            runs: [0; LOOP_MAX_PERIOD],
        }
    }
}

impl LoopGuard {
    /// Takes the next token; true once the last [`LOOP_RUN`] tokens are one short run repeated.
    pub fn push(&mut self, token: u32) -> bool {
        let mut looping = false;
        for period in 1..=LOOP_MAX_PERIOD.min(self.seen) {
            let back = self.recent[(self.seen - period) % LOOP_MAX_PERIOD];
            let run = &mut self.runs[period - 1];
            *run = if back == token { *run + 1 } else { 0 };
            looping |= *run as usize >= LOOP_RUN;
        }
        self.recent[self.seen % LOOP_MAX_PERIOD] = token;
        self.seen += 1;
        looping
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Delta {
    pub channel: Channel,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct GenOptions {
    /// Tokens to generate at most (the engine's context may allow fewer).
    pub max_tokens: usize,
    pub sampler: SamplerOptions,
    /// Content text ends before the first occurrence of any of these.
    pub stop: Vec<String>,
    /// Token ids that end the generation (not counted, never shown).
    pub eos: Vec<u32>,
    /// End the generation when a text message ends, without waiting for an end token. Turn
    /// this off when the model may follow its text with a tool call message.
    pub stop_after_text: bool,
}

/// Builds text from token ids without ever emitting half a code point.
#[derive(Default)]
struct Utf8Stream {
    pending: Vec<u32>,
}

/// More pending tokens than any code point needs: the bytes are invalid, give up waiting.
const MAX_PENDING_TOKENS: usize = 8;

impl Utf8Stream {
    fn push(&mut self, vocab: &impl Vocab, id: u32) -> Result<String> {
        self.pending.push(id);
        let text = vocab.decode(&self.pending)?;
        if text.ends_with('\u{FFFD}') && self.pending.len() < MAX_PENDING_TOKENS {
            return Ok(String::new());
        }
        self.pending.clear();
        Ok(text)
    }

    /// Whatever is left at the end of a message (lossy if it was cut mid-character).
    fn flush(&mut self, vocab: &impl Vocab) -> Result<String> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        let text = vocab.decode(&self.pending)?;
        self.pending.clear();
        Ok(text)
    }
}

/// Holds back text that could still turn into a stop string.
struct StopFilter {
    /// The non-empty stop strings with their positions in the caller's list.
    stops: Vec<(usize, String)>,
    held: String,
    /// The caller's index of the stop string that was reached.
    hit: Option<usize>,
}

impl StopFilter {
    fn new(stops: &[String]) -> Self {
        Self {
            stops: stops
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.is_empty())
                .map(|(i, s)| (i, s.clone()))
                .collect(),
            held: String::new(),
            hit: None,
        }
    }

    /// Text that is now safe to show, and whether a stop string was reached (the text before
    /// it is returned, the stop string itself is dropped).
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_owned(), false);
        }
        self.held.push_str(text);
        let hit = self
            .stops
            .iter()
            .filter_map(|(i, s)| self.held.find(s.as_str()).map(|at| (at, *i)))
            .min();
        if let Some((at, index)) = hit {
            self.hit = Some(index);
            let out = self.held[..at].to_owned();
            self.held.clear();
            return (out, true);
        }
        // Longest suffix of the held text that is a proper prefix of some stop string.
        let keep = (1..=self.held.len())
            .rev()
            .filter(|&n| self.held.is_char_boundary(self.held.len() - n))
            .find(|&n| {
                let tail = &self.held[self.held.len() - n..];
                self.stops
                    .iter()
                    .any(|(_, s)| s.len() > n && s.starts_with(tail))
            })
            .unwrap_or(0);
        let cut = self.held.len() - keep;
        let out = self.held[..cut].to_owned();
        self.held.drain(..cut);
        (out, false)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// Prompt tokens fed per call while the prompt is processed, which is also how often the
/// progress callback of [`Generation::resume`] hears of it (the engine's own best chunk).
pub const PREFILL_CHUNK: usize = crate::model::engine::DEFAULT_PREFILL_CHUNK;
/// Restore points are taken at multiples of this many tokens (see `Generation::resume_marking`).
pub const MARK_ALIGN: usize = 8;
/// No restore point for a shorter prompt head: not worth the bookkeeping.
const MARK_MIN: usize = 16;

/// What the model is in the middle of writing.
enum Mode {
    Reasoning,
    Content,
    /// After `<|message_model|>`: the text up to the content marker is the message's header (a
    /// tool call's name).
    Header,
    /// A tool call message: the text up to `<|end_message|>` is its JSON; the header named it.
    Invoke(String),
}

/// A running generation: an iterator over text deltas. Errors from the engine end it.
pub struct Generation<'a, E: TokenEngine, V: Vocab> {
    engine: &'a mut E,
    vocab: &'a V,
    markers: Markers,
    options: GenOptions,
    sampler: Sampler,
    next: Option<Step>,
    mode: Mode,
    reasoning_text: Utf8Stream,
    content_text: Utf8Stream,
    /// Header and tool call text, which are collected whole.
    aux_text: Utf8Stream,
    aux: String,
    stop: StopFilter,
    queue: VecDeque<Delta>,
    generated: usize,
    budget: usize,
    finish: Option<FinishReason>,
    /// An engine or decoding error ended the generation (it has no finish reason).
    failed: bool,
    /// Every token taken from the engine except the end token, and how many of them were fed
    /// back (the last one of a finished generation is not).
    sampled: Vec<u32>,
    fed: usize,
    marked: Option<usize>,
    loop_guard: LoopGuard,
    /// Stream the arguments of tool calls as they are generated (see [`Channel::ToolStart`]).
    stream_tools: bool,
    scan: Option<ToolScan>,
    /// The model itself ended the message in progress (its `<|end_message|>` came).
    message_ended: bool,
}

impl<'a, E: TokenEngine, V: Vocab> Generation<'a, E, V> {
    /// Resets the engine, runs the prompt through it and gets ready to produce text.
    pub fn new(
        engine: &'a mut E,
        vocab: &'a V,
        markers: Markers,
        prompt: &[u32],
        options: GenOptions,
    ) -> Result<Self> {
        Self::resume(engine, vocab, markers, prompt, 0, options, &mut |_, _| {
            Ok(())
        })
    }

    /// Like [`Generation::new`] for an engine that already holds the first `reused` tokens of
    /// `prompt` (the caller guarantees it): the engine is not reset and only the rest is fed.
    /// `progress(done, total)` is called before the first chunk, after every chunk of
    /// [`PREFILL_CHUNK`] tokens and once more, with `done == total`, when the last token has been
    /// fed; `total` is the number of tokens that are fed. An error aborts.
    pub fn resume(
        engine: &'a mut E,
        vocab: &'a V,
        markers: Markers,
        prompt: &[u32],
        reused: usize,
        options: GenOptions,
        progress: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Self> {
        Self::resume_marking(
            engine, vocab, markers, prompt, reused, options, false, progress,
        )
    }

    /// [`Generation::resume`]; with `mark` the engine records a restore point near the end of
    /// the prompt's head (all but the last token, whose step may leave a chained step in flight,
    /// which a mark cannot be taken over; cut down to a multiple of [`MARK_ALIGN`] and left
    /// out for a head under `MARK_MIN` tokens). [`Generation::marked`] says where it is, so
    /// that `rewind_to_mark` returns there. An engine that refuses the mark is not an error:
    /// the generation just is not rewindable.
    #[allow(clippy::too_many_arguments)]
    pub fn resume_marking(
        engine: &'a mut E,
        vocab: &'a V,
        markers: Markers,
        prompt: &[u32],
        reused: usize,
        options: GenOptions,
        mark: bool,
        progress: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Self> {
        ensure!(!prompt.is_empty(), "the prompt has no tokens");
        ensure!(
            prompt.len() < engine.context(),
            "the prompt ({} tokens) does not fit the context of {} tokens",
            prompt.len(),
            engine.context()
        );
        ensure!(
            reused < prompt.len(),
            "{reused} reused tokens of a prompt of {}",
            prompt.len()
        );
        if reused > 0 {
            // The caller's claim, checked: feeding the tail of the prompt onto some other
            // sequence would give the wrong text without any error.
            if let Some(held) = engine.position() {
                ensure!(
                    held == reused,
                    "the engine holds {held} tokens, not the {reused} the prompt is said to share with it"
                );
            }
        }
        let budget = options.max_tokens.min(engine.context() - prompt.len());
        let sampler = Sampler::new(options.sampler);
        if reused == 0 {
            engine.reset()?;
        }
        let (last, head) = prompt.split_last().expect("checked non-empty");
        let total = prompt.len() - reused;
        // A restore point goes where the rest of the head is cut at a multiple of `MARK_ALIGN`:
        // measured, the batched prefill gives bit-identical logits to an unbroken chunk when its
        // pieces start at multiples of 8 tokens, and different ones (an equally valid prompt
        // processing, but another answer) when they do not.
        let mark_at = (mark && head.len() >= MARK_MIN)
            .then(|| head.len() / MARK_ALIGN * MARK_ALIGN)
            .filter(|&at| at >= reused);
        let mut marked = false;
        let mut pos = reused;
        progress(0, total)?;
        loop {
            if mark_at == Some(pos) && !marked {
                marked = engine.mark().is_ok();
            }
            if pos >= head.len() {
                break;
            }
            // The chunks of an unbroken prefill: a piece never crosses one of them (nor the
            // restore point), and is batched whenever its chunk is (as `feed_many` decides).
            let chunk_start = pos / PREFILL_CHUNK * PREFILL_CHUNK;
            let chunk_end = (chunk_start + PREFILL_CHUNK).min(head.len());
            let mut end = chunk_end;
            if let Some(at) = mark_at.filter(|&at| !marked && at > pos && at < end) {
                end = at;
            }
            if chunk_end - chunk_start >= BATCHED_PREFILL_MIN {
                engine.feed_batched(&head[pos..end])?;
            } else {
                engine.feed_many(&head[pos..end])?;
            }
            pos = end;
            progress(pos - reused, total)?;
        }
        let marked = if marked { mark_at } else { None };
        let next = if budget == 0 {
            None
        } else {
            let first = Self::step(engine, &sampler, *last)?;
            // The last token is fed too: the prompt is processed completely.
            progress(total, total)?;
            Some(first)
        };
        Ok(Self {
            stop: StopFilter::new(&options.stop),
            engine,
            vocab,
            markers,
            options,
            sampler,
            next,
            // Text with no message framing at all (raw prompts) counts as content.
            mode: Mode::Content,
            reasoning_text: Utf8Stream::default(),
            content_text: Utf8Stream::default(),
            aux_text: Utf8Stream::default(),
            aux: String::new(),
            queue: VecDeque::new(),
            generated: 0,
            budget,
            finish: (budget == 0).then_some(FinishReason::Length),
            failed: false,
            sampled: Vec::new(),
            fed: 0,
            marked,
            loop_guard: LoopGuard::default(),
            stream_tools: false,
            scan: None,
            message_ended: false,
        })
    }

    /// Streams a tool call's arguments as the model writes them instead of as one complete
    /// [`Channel::ToolCall`] (D-023, amended): `ToolStart` once the name is known and the `args`
    /// object has begun, `ToolArgs` pieces of the model's own JSON text, `ToolEnd` at the end. A call
    /// whose shape cannot be streamed (no name before `args`, `args` not an object) stays whole.
    pub fn stream_tool_args(&mut self, on: bool) {
        self.stream_tools = on;
    }

    /// Where the engine holds a restore point: after the first so many tokens of the prompt
    /// (see [`Generation::resume_marking`]).
    pub fn marked(&self) -> Option<usize> {
        self.marked
    }

    /// The index (in [`GenOptions::stop`]) of the stop string that ended the generation, if one did.
    pub fn stop_index(&self) -> Option<usize> {
        self.stop.hit
    }

    /// Why the generation ended; `None` while it is running, and after an error.
    pub fn finish_reason(&self) -> Option<FinishReason> {
        self.finish
    }

    /// Tokens generated so far, framing tokens included, the end token not.
    pub fn completion_tokens(&self) -> usize {
        self.generated
    }

    /// The generated tokens the engine has been fed, in order: after the prompt they are what
    /// the engine holds (if it [`TokenEngine::continues_after_greedy`] where it matters).
    pub fn fed_generated(&self) -> &[u32] {
        &self.sampled[..self.fed]
    }

    fn emit(&mut self, channel: Channel, text: String) {
        if text.is_empty() {
            return;
        }
        match self.queue.back_mut() {
            // Tool calls stay separate: each one is a unit.
            Some(last) if last.channel == channel && channel != Channel::ToolCall => {
                last.text.push_str(&text)
            }
            _ => self.queue.push_back(Delta { channel, text }),
        }
    }

    /// Passes text of a tool call to the streaming scan and queues what it can release.
    fn feed_scan(&mut self, text: &str) {
        let Some(scan) = self.scan.as_mut() else {
            return;
        };
        let (start, piece) = scan.feed(text);
        if let Some(name) = start {
            self.emit(Channel::ToolStart, name);
        }
        self.emit(Channel::ToolArgs, piece);
    }

    /// The header or tool call text collected so far.
    fn take_aux(&mut self) -> Result<String> {
        let rest = self.aux_text.flush(self.vocab)?;
        self.aux.push_str(&rest);
        Ok(std::mem::take(&mut self.aux))
    }

    /// Ends the message in progress: its decoder's text is sent out. A header that no content
    /// marker followed counts as plain content; a tool call is completed (or reported broken).
    fn close_message(&mut self) -> Result<()> {
        match std::mem::replace(&mut self.mode, Mode::Content) {
            Mode::Reasoning => {
                let text = self.reasoning_text.flush(self.vocab)?;
                self.emit(Channel::Reasoning, text);
                self.mode = Mode::Reasoning;
            }
            Mode::Content => {
                let text = self.content_text.flush(self.vocab)?;
                let (mut out, hit) = self.stop.push(&text);
                out.push_str(&self.stop.flush());
                self.emit(Channel::Content, out);
                if hit {
                    self.finish = Some(FinishReason::Stop);
                }
            }
            Mode::Header => {
                // Plain content after all: the stop strings apply to it like to any content,
                // and a hit ends the generation like one in streamed content.
                let text = self.take_aux()?;
                let (mut out, hit) = self.stop.push(&text);
                out.push_str(&self.stop.flush());
                self.emit(Channel::Content, out);
                if hit {
                    self.finish = Some(FinishReason::Stop);
                }
            }
            Mode::Invoke(name) => {
                let rest = self.aux_text.flush(self.vocab)?;
                self.aux.push_str(&rest);
                self.feed_scan(&rest);
                let raw = std::mem::take(&mut self.aux);
                if let Some(scan) = self.scan.take().filter(|s| s.started) {
                    // Streamed: the block is closed as it stands, never repaired or replaced.
                    let tail = scan.finish_pieces();
                    self.emit(Channel::ToolArgs, tail);
                    // A call that is complete and valid counts as one even when the generation
                    // ended right before its `<|end_message|>` (as on the whole-call path).
                    let status =
                        if scan.done && !scan.duplicate && tool_call_text(&name, &raw).is_some() {
                            "ok"
                        } else if !self.message_ended {
                            "cut"
                        } else {
                            "malformed"
                        };
                    self.emit(Channel::ToolEnd, status.to_owned());
                    return Ok(());
                }
                match tool_call_text(&name, &raw) {
                    Some(call) => self.emit(Channel::ToolCall, call),
                    None => self.emit(Channel::Content, format!("[invalid tool call: {name}]")),
                }
            }
        }
        Ok(())
    }

    fn finish_with(&mut self, reason: FinishReason) -> Result<()> {
        self.close_message()?;
        // A stop string found in the text the close flushed is the truer reason.
        if self.finish != Some(FinishReason::Stop) {
            self.finish = Some(reason);
        }
        Ok(())
    }

    /// Consumes one sampled token.
    fn accept(&mut self, token: u32) -> Result<()> {
        let m = self.markers;
        if token == m.message_model {
            // A new message starts; its header and kind follow.
            self.close_message()?;
            self.mode = Mode::Header;
        } else if token == m.content_thinking || token == m.content_text {
            // The header (an author's name) of a prose message is of no use.
            if matches!(self.mode, Mode::Header) {
                self.take_aux()?;
            } else {
                self.close_message()?;
            }
            self.mode = if token == m.content_text {
                Mode::Content
            } else {
                Mode::Reasoning
            };
        } else if token == m.content_invoke {
            let name = if matches!(self.mode, Mode::Header) {
                self.take_aux()?.trim().to_owned()
            } else {
                self.close_message()?;
                String::new()
            };
            self.scan = self.stream_tools.then(|| ToolScan::new(&name));
            self.mode = Mode::Invoke(name);
        } else if token == m.end_message {
            let was_content = matches!(self.mode, Mode::Content);
            self.message_ended = matches!(self.mode, Mode::Invoke(_));
            self.close_message()?;
            self.message_ended = false;
            if was_content && self.options.stop_after_text {
                // The answer is complete.
                self.finish = Some(FinishReason::Stop);
            }
        } else if self.vocab.is_special(token) {
            // Other framing tokens carry no text.
        } else {
            match self.mode {
                Mode::Reasoning => {
                    let text = self.reasoning_text.push(self.vocab, token)?;
                    self.emit(Channel::Reasoning, text);
                }
                Mode::Content => {
                    let text = self.content_text.push(self.vocab, token)?;
                    let (out, hit) = self.stop.push(&text);
                    self.emit(Channel::Content, out);
                    if hit {
                        self.finish = Some(FinishReason::Stop);
                    }
                }
                Mode::Header | Mode::Invoke(_) => {
                    let text = self.aux_text.push(self.vocab, token)?;
                    self.aux.push_str(&text);
                    self.feed_scan(&text);
                }
            }
        }
        Ok(())
    }

    /// Advances by one token; text (if any) lands in the queue.
    fn advance(&mut self) -> Result<()> {
        let step = self
            .next
            .take()
            .expect("a running generation has a next token");
        let token = match &step.logits {
            Some(logits) => u32::try_from(self.sampler.sample(logits))?,
            None => step.token,
        };
        if self.options.eos.contains(&token) {
            return self.finish_with(FinishReason::Stop);
        }
        self.generated += 1;
        self.sampled.push(token);
        self.accept(token)?;
        if self.finish.is_some() {
            return Ok(());
        }
        if self.generated >= self.budget {
            return self.finish_with(FinishReason::Length);
        }
        if self.loop_guard.push(token) {
            return self.finish_with(FinishReason::Repetition);
        }
        self.next = Some(Self::step(self.engine, &self.sampler, token)?);
        self.fed = self.sampled.len();
        Ok(())
    }

    /// One engine step; greedy decoding lets the engine run ahead (it feeds back what it returns).
    fn step(engine: &mut E, sampler: &Sampler, token: u32) -> Result<Step> {
        if sampler.is_greedy() {
            engine.step_greedy(token)
        } else {
            engine.step(token, true)
        }
    }
}

/// `{"name":NAME,"arguments":{...}}` for the JSON of a tool call message (`{"name":..,"args":{..}}`)
/// whose header said `header_name`; `None` when it is not a call with an object for arguments.
fn tool_call_text(header_name: &str, raw: &str) -> Option<String> {
    let call: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let call = call.as_object()?;
    let name = match header_name {
        "" => call.get("name")?.as_str()?,
        header => header,
    };
    if name.is_empty() {
        return None;
    }
    let empty = serde_json::Map::new();
    let args = match call.get("args").or_else(|| call.get("arguments")) {
        None => &empty,
        Some(value) => value.as_object()?,
    };
    Some(format!(
        "{{\"name\":{},\"arguments\":{}}}",
        serde_json::to_string(name).ok()?,
        serde_json::to_string(args).ok()?
    ))
}

/// Follows the JSON text of a tool call (`{"name":NAME,"args":{...}}`) as it is generated and
/// releases the text of the `args` object piece by piece (D-023, amended). It does not validate:
/// well-formedness is judged once, at the end of the call. Pieces end at character boundaries and
/// never inside a `\uXXXX` escape (such a tail is held back until the escape is complete).
struct ToolScan {
    header: String,
    depth: usize,
    in_str: bool,
    esc: bool,
    escaped: bool,
    buf: String,
    pending_key: Option<String>,
    cur_key: Option<String>,
    value_pending: bool,
    name: Option<String>,
    /// Waiting for the `{` that opens the `args` value.
    awaiting: bool,
    /// Inside the `args` value.
    inside: bool,
    /// The `args` value has closed.
    done: bool,
    /// A second `args` key: the whole-call path would take the last, so this call is not streamed.
    duplicate: bool,
    /// The shape cannot be streamed (the name unknown at `args`, or `args` not an object).
    unstreamable: bool,
    started: bool,
    a_depth: usize,
    a_str: bool,
    a_esc: ArgEscape,
    pending: String,
    hold: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgEscape {
    No,
    Backslash,
    Unicode(u8),
}

impl ToolScan {
    fn new(header: &str) -> Self {
        Self {
            header: header.to_owned(),
            depth: 0,
            in_str: false,
            esc: false,
            escaped: false,
            buf: String::new(),
            pending_key: None,
            cur_key: None,
            value_pending: false,
            name: None,
            awaiting: false,
            inside: false,
            done: false,
            duplicate: false,
            unstreamable: false,
            started: false,
            a_depth: 0,
            a_str: false,
            a_esc: ArgEscape::No,
            pending: String::new(),
            hold: None,
        }
    }

    /// Consumes `text`; returns the tool name when the call starts now and the text of the `args`
    /// value that can go out (possibly empty).
    fn feed(&mut self, text: &str) -> (Option<String>, String) {
        let mut start = None;
        for c in text.chars() {
            if self.inside {
                self.arg_char(c);
            } else if self.awaiting {
                if c.is_whitespace() {
                    continue;
                }
                self.awaiting = false;
                let name = if self.header.is_empty() {
                    self.name.clone().unwrap_or_default()
                } else {
                    self.header.clone()
                };
                if c == '{' && !name.is_empty() && !self.unstreamable {
                    self.inside = true;
                    self.started = true;
                    self.a_depth = 1;
                    self.pending.push('{');
                    start = Some(name);
                } else {
                    self.unstreamable = true;
                }
            } else if !self.unstreamable {
                self.top_char(c);
            }
        }
        (start, self.release())
    }

    fn top_char(&mut self, c: char) {
        if self.in_str {
            if self.esc {
                self.esc = false;
                self.buf.push(c);
            } else if c == '\\' {
                self.esc = true;
                self.escaped = true;
                self.buf.push(c);
            } else if c == '"' {
                self.in_str = false;
                if self.depth == 1 {
                    let text = std::mem::take(&mut self.buf);
                    if !self.value_pending {
                        self.pending_key = Some(text);
                    } else if self.cur_key.as_deref() == Some("name") && !self.escaped {
                        self.name = Some(text);
                    }
                }
            } else {
                self.buf.push(c);
            }
            return;
        }
        match c {
            '"' => {
                self.in_str = true;
                self.escaped = false;
                self.buf.clear();
            }
            '{' | '[' => self.depth += 1,
            '}' | ']' => self.depth = self.depth.saturating_sub(1),
            ':' if self.depth == 1 => {
                self.cur_key = self.pending_key.take();
                self.value_pending = true;
                if self.cur_key.as_deref() == Some("args") {
                    if self.done || self.started {
                        self.duplicate = true;
                    } else {
                        self.awaiting = true;
                    }
                }
            }
            ',' if self.depth == 1 => {
                self.value_pending = false;
                self.cur_key = None;
            }
            _ => {}
        }
    }

    fn arg_char(&mut self, c: char) {
        if self.a_str {
            match self.a_esc {
                ArgEscape::Backslash => {
                    self.a_esc = if c == 'u' {
                        ArgEscape::Unicode(4)
                    } else {
                        self.hold = None;
                        ArgEscape::No
                    };
                }
                ArgEscape::Unicode(n) => {
                    if n <= 1 {
                        self.a_esc = ArgEscape::No;
                        self.hold = None;
                    } else {
                        self.a_esc = ArgEscape::Unicode(n - 1);
                    }
                }
                ArgEscape::No => {
                    if c == '\\' {
                        self.a_esc = ArgEscape::Backslash;
                        self.hold = Some(self.pending.len());
                    } else if c == '"' {
                        self.a_str = false;
                    }
                }
            }
        } else {
            match c {
                '"' => self.a_str = true,
                '{' | '[' => self.a_depth += 1,
                '}' | ']' => {
                    self.a_depth -= 1;
                    if self.a_depth == 0 {
                        self.inside = false;
                        self.done = true;
                    }
                }
                _ => {}
            }
        }
        self.pending.push(c);
    }

    /// The part of the pending text that ends at a safe boundary.
    fn release(&mut self) -> String {
        let cut = self.hold.unwrap_or(self.pending.len());
        let out: String = self.pending.drain(..cut).collect();
        if self.hold.is_some() {
            self.hold = Some(0);
        }
        out
    }

    /// What is left at the end of the call: all of it, but for an escape that never completed.
    fn finish_pieces(&self) -> String {
        let cut = self.hold.unwrap_or(self.pending.len());
        self.pending[..cut].to_owned()
    }
}

impl<E: TokenEngine, V: Vocab> Generation<'_, E, V> {
    /// At most one decode step: a delta when one is ready, `Ok(None)` when the step produced
    /// nothing to show yet (a tool call or a held-back piece is still being generated), `None`
    /// at the end. Lets a caller keep a connection alive while the model writes a long tool call.
    pub fn poll(&mut self) -> Option<Result<Option<Delta>>> {
        if let Some(delta) = self.queue.pop_front() {
            return Some(Ok(Some(delta)));
        }
        if self.finish.is_some() || self.failed {
            return None;
        }
        if let Err(e) = self.advance() {
            // Not a finish reason: an error is not a stop.
            self.failed = true;
            self.queue.clear();
            return Some(Err(e));
        }
        match self.queue.pop_front() {
            Some(delta) => Some(Ok(Some(delta))),
            None if self.finish.is_some() => None,
            None => Some(Ok(None)),
        }
    }
}

impl<E: TokenEngine, V: Vocab> Iterator for Generation<'_, E, V> {
    type Item = Result<Delta>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            match self.poll()? {
                Ok(Some(delta)) => return Some(Ok(delta)),
                Ok(None) => {}
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

/// Everything a finished generation produced.
#[derive(Debug, Default, Clone)]
pub struct Completion {
    pub reasoning: String,
    pub content: String,
    pub completion_tokens: usize,
    pub finish: Option<FinishReason>,
}

/// Runs a generation to the end, collecting the two channels.
pub fn collect<E: TokenEngine, V: Vocab>(
    mut generation: Generation<'_, E, V>,
) -> Result<Completion> {
    let mut done = Completion::default();
    for delta in generation.by_ref() {
        let delta = delta?;
        match delta.channel {
            Channel::Reasoning => done.reasoning.push_str(&delta.text),
            Channel::Content | Channel::ToolCall => done.content.push_str(&delta.text),
            Channel::ToolStart | Channel::ToolArgs | Channel::ToolEnd => {}
        }
    }
    done.completion_tokens = generation.completion_tokens();
    done.finish = generation.finish_reason();
    if done.finish.is_none() {
        bail!("generation ended without a reason");
    }
    Ok(done)
}
