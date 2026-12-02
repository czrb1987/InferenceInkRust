//! A small protocol for native chat front ends, served next to the OpenAI and Anthropic routes.
//!
//! Routes: `GET /health`, `GET /api/info`, `GET /api/progress`, `POST /api/chat` (server-sent
//! events), `POST /api/stop`, `POST /api/typing` (prefills the part of the conversation that can
//! no longer change while the user is still typing). Requests carry OpenAI-style messages and a
//! `thinking` switch; replies are plain text with the reasoning and tool calls written inline, so a
//! client needs no knowledge of Inkling's framing tokens. This module maps it onto Inkling:
//!
//! * the prompt is Inkling's own chat template with `tools` and the `reasoning_effort` that the
//!   request's `thinking` switch selects (0.9, or "none"), a tool message carrying the name of
//!   the call it answers;
//! * the model's thinking message becomes `<think>\n...\n</think>\n\n` text (dropped when
//!   thinking is off), its text messages stay text, each tool call message becomes
//!   `<tool_call>\n{"name":NAME,"arguments":{...}}\n</tool_call>`, the common JSON tool-call form
//!   that many local chat clients parse. No framing token (`<|...|>`) reaches the client.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::Result;
use serde_json::{json, Map, Value};
use tiny_http::Request;

use crate::chat::{Message, ToolCall, ToolFunction};
use crate::generate::{Channel, Delta, FinishReason, PREFILL_CHUNK};
use crate::server::{
    bad, fresh_seed, message_text, number, open_sse, respond_json, Backend, BadRequest,
    ChatRequest, Outcome, PrefillProgress, Prefilled, Sink, Sse, Stopped,
};

pub const MODEL_KEY: &str = "inkling2mini";
pub const MODEL_LABEL: &str = "Inkling 2 Mini";
/// What `/api/chat` generates when the request does not say.
pub const DEFAULT_MAX_TOKENS: usize = 512;
/// Stats events are sent at most this often.
const STATS_EVERY: Duration = Duration::from_millis(250);

// ---- state shared with the status routes ----

/// What the engine thread publishes for the status threads: whether it is busy, the prefill in
/// progress, the stop request. Everything here is cheap to read at any time.
pub struct AppState {
    /// Generation jobs queued or running.
    active: AtomicUsize,
    stop: AtomicBool,
    generations: AtomicU64,
    session_tokens: AtomicUsize,
    load_s: AtomicU64,
    context: AtomicUsize,
    progress: Mutex<Option<Prefilling>>,
    /// The model is still loading: `/health` answers 503.
    loading: AtomicBool,
    /// Moves on whenever something that outranks a typing prefill arrives (a generation, a
    /// newer typing request); a typing prefill checks it between chunks and gives way.
    epoch: AtomicU64,
}

struct Prefilling {
    started: Instant,
    first: bool,
    typing: bool,
    progress: PrefillProgress,
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

impl AppState {
    pub fn new() -> Self {
        Self {
            active: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            generations: AtomicU64::new(0),
            session_tokens: AtomicUsize::new(0),
            load_s: AtomicU64::new(0f64.to_bits()),
            context: AtomicUsize::new(0),
            progress: Mutex::new(None),
            loading: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
        }
    }

    /// The model is loading: `/health` answers 503 `{"status":"loading"}` until
    /// [`AppState::set_model`] says it is there.
    pub fn begin_loading(&self) {
        self.loading.store(true, Ordering::SeqCst);
    }

    pub fn loading(&self) -> bool {
        self.loading.load(Ordering::SeqCst)
    }

    /// A typing request is queued: it supersedes the typing prefill that may be running.
    pub(crate) fn begin_typing(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Whether something newer than the typing request of `epoch` has arrived.
    pub(crate) fn typing_superseded(&self, epoch: u64) -> bool {
        self.epoch.load(Ordering::SeqCst) != epoch
    }

    /// Seconds the model took to load and the context in tokens, for `/api/info`.
    pub fn set_model(&self, load_s: f64, context: usize) {
        self.load_s.store(load_s.to_bits(), Ordering::Relaxed);
        self.context.store(context, Ordering::Relaxed);
        self.loading.store(false, Ordering::SeqCst);
    }

    pub fn busy(&self) -> bool {
        self.active.load(Ordering::SeqCst) > 0
    }

    /// Takes the one generation slot of the app's protocol; `false` when one is queued or running.
    pub(crate) fn claim(&self) -> bool {
        let taken = self
            .active
            .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok();
        if taken {
            self.epoch.fetch_add(1, Ordering::SeqCst);
            // A stop request from before does not concern this generation.
            self.stop.store(false, Ordering::SeqCst);
        }
        taken
    }

    /// Counts a queued job that is not the app's (OpenAI requests queue up).
    pub(crate) fn enqueue(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        self.active.fetch_add(1, Ordering::SeqCst);
    }

    /// A job ended (or was dropped); `session_tokens` is what the engine holds afterwards.
    pub(crate) fn job_done(&self, session_tokens: usize) {
        self.session_tokens.store(session_tokens, Ordering::Relaxed);
        *self.lock_progress() = None;
        self.active.fetch_sub(1, Ordering::SeqCst);
    }

    /// Asks the running generation to end; without one, nothing happens.
    pub(crate) fn request_stop(&self) {
        if self.busy() {
            self.stop.store(true, Ordering::SeqCst);
        }
    }

    pub(crate) fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    pub(crate) fn set_session_tokens(&self, tokens: usize) {
        self.session_tokens.store(tokens, Ordering::Relaxed);
    }

    pub(crate) fn session_tokens(&self) -> usize {
        self.session_tokens.load(Ordering::Relaxed)
    }

    fn lock_progress(&self) -> MutexGuard<'_, Option<Prefilling>> {
        // A panic elsewhere must not take the status routes down with it.
        self.progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn set_progress(&self, first: bool, typing: bool, started: Instant, progress: PrefillProgress) {
        *self.lock_progress() = Some(Prefilling {
            started,
            first,
            typing,
            progress,
        });
    }

    fn clear_progress(&self) {
        *self.lock_progress() = None;
    }

    /// `GET /health`.
    pub fn health(&self) -> Value {
        if self.loading() {
            return json!({"status": "loading"});
        }
        json!({"status": "ok", "busy": self.busy()})
    }

    /// `GET /api/info`: every field the app needs to become ready is always present.
    pub fn info(&self) -> Value {
        json!({
            "model": MODEL_LABEL,
            "model_key": MODEL_KEY,
            "model_label": MODEL_LABEL,
            "has_mtp": false,
            "models": {MODEL_KEY: MODEL_LABEL},
            "resident": 0.0,
            "wired_gib": process_gib(),
            "mode_name": "greedy",
            "engine_kind": "mlx",
            "can_switch": false,
            "patch_ok": false,
            "busy": self.busy(),
            "vision": false,
            "load_s": f64::from_bits(self.load_s.load(Ordering::Relaxed)),
            "context": self.context.load(Ordering::Relaxed),
            "preloaded_tokens": self.session_tokens(),
        })
    }

    /// `GET /api/progress`: where the prefill of the running request is; `{"active": false}`
    /// when none is.
    pub fn progress(&self) -> Value {
        let guard = self.lock_progress();
        let Some(p) = guard.as_ref().filter(|p| p.typing || self.busy()) else {
            return json!({"active": false});
        };
        let new = p.progress.new_tokens.max(1);
        let chunks = new.saturating_sub(1).div_ceil(PREFILL_CHUNK).max(1);
        let done = p.progress.done_tokens;
        let fraction = (done as f64 / new as f64).min(0.999);
        let elapsed = p.started.elapsed().as_secs_f64();
        let eta = (fraction > 0.04).then(|| round(elapsed * (1.0 - fraction) / fraction, 1));
        json!({
            "active": true,
            "first": p.first,
            "typing": p.typing,
            "prompt_tokens": p.progress.prompt_tokens,
            "reused_tokens": p.progress.reused_tokens,
            "new_tokens": p.progress.new_tokens,
            "chunk": (done / PREFILL_CHUNK).min(chunks - 1),
            "chunks": chunks,
            "fraction": round(fraction, 4),
            "elapsed_s": round(elapsed, 2),
            "eta_s": eta,
        })
    }
}

fn round(x: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (x * scale).round() / scale
}

/// Resident memory of this process in GiB, best effort (0 when `ps` cannot say).
fn process_gib() -> f64 {
    let kib = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse::<f64>().ok());
    kib.map_or(0.0, |kib| round(kib / (1024.0 * 1024.0), 2))
}

// ---- the request ----

/// Marks text that must not become framing: the tokenizer reads `<|name|>` in a string as the
/// special token of that name, so a web page or a tool result containing `<|end_message|>` could
/// close its message and open another one with any role. A word joiner (invisible) between `<`
/// and `|` keeps such text plain.
pub fn defang(text: &str) -> Cow<'_, str> {
    if text.contains("<|") {
        Cow::Owned(text.replace("<|", "<\u{2060}|"))
    } else {
        Cow::Borrowed(text)
    }
}

pub(crate) fn defang_value(value: &mut Value) {
    match value {
        Value::String(s) => {
            if let Cow::Owned(clean) = defang(s) {
                *s = clean;
            }
        }
        Value::Array(items) => items.iter_mut().for_each(defang_value),
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (key, mut item) in old {
                defang_value(&mut item);
                map.insert(defang(&key).into_owned(), item);
            }
        }
        _ => {}
    }
}

/// An assistant tool call as the app (or OpenAI) sends it: `arguments` is an object, or a string
/// holding one.
fn parse_tool_call(call: &Value) -> std::result::Result<ToolCall, BadRequest> {
    let function = call.get("function").unwrap_or(call);
    let Some(name) = function.get("name").and_then(Value::as_str) else {
        return bad("a tool call needs a string `function.name`");
    };
    let mut arguments = match function.get("arguments") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(text)) if text.trim().is_empty() => Map::new(),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(map)) => map,
            _ => return bad(format!("the arguments of `{name}` are not a JSON object")),
        },
        Some(_) => return bad(format!("the arguments of `{name}` must be an object")),
    };
    let mut arguments_value = Value::Object(std::mem::take(&mut arguments));
    defang_value(&mut arguments_value);
    let Value::Object(arguments) = arguments_value else {
        unreachable!("an object stays an object")
    };
    Ok(ToolCall {
        kind: "function".into(),
        function: ToolFunction {
            name: defang(name).into_owned(),
            arguments,
        },
    })
}

/// The messages of a request: roles and text, assistant tool calls, and for each tool result the
/// name of the call it answers. The app sends results without name or id, so they are matched to
/// the calls of the preceding assistant message in order.
pub fn parse_messages(raw: &[Value]) -> std::result::Result<Vec<Message>, BadRequest> {
    let mut messages = Vec::with_capacity(raw.len());
    let mut unanswered: VecDeque<String> = VecDeque::new();
    for (i, m) in raw.iter().enumerate() {
        let at = |e: BadRequest| BadRequest(format!("messages[{i}]: {}", e.0));
        let Some(role) = m.get("role").and_then(Value::as_str) else {
            return bad(format!("messages[{i}] has no `role`"));
        };
        let role = match role {
            "system" | "developer" => "system",
            "user" => "user",
            "assistant" => "assistant",
            "tool" => "tool",
            other => return bad(format!("messages[{i}]: unsupported role `{other}`")),
        };
        if m.get("images")
            .and_then(Value::as_array)
            .is_some_and(|images| !images.is_empty())
        {
            return bad("no_vision: the loaded model cannot read images");
        }
        let content = match m.get("content") {
            Some(c) => message_text(c).map_err(at)?,
            None => String::new(),
        };
        let mut message = Message::new(role, &defang(&content));
        match role {
            "assistant" => {
                unanswered.clear();
                if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        let call = parse_tool_call(call).map_err(at)?;
                        unanswered.push_back(call.function.name.clone());
                        message.tool_calls.push(call);
                    }
                }
            }
            "tool" => {
                message.name = match m.get("name").and_then(Value::as_str) {
                    Some(name) if !name.is_empty() => {
                        unanswered.retain(|n| n != name);
                        Some(defang(name).into_owned())
                    }
                    _ => unanswered.pop_front(),
                };
            }
            _ => {}
        }
        messages.push(message);
    }
    Ok(messages)
}

/// Validates the `tools` of a request: function declarations, each with a name.
fn parse_tools(tools: Option<&Value>) -> std::result::Result<Option<Value>, BadRequest> {
    let Some(tools) = tools.filter(|t| !t.is_null()) else {
        return Ok(None);
    };
    let Some(list) = tools.as_array() else {
        return bad("`tools` must be an array");
    };
    if list.is_empty() {
        return Ok(None);
    }
    for (i, tool) in list.iter().enumerate() {
        let function = tool.get("function").unwrap_or(tool);
        if function.get("name").and_then(Value::as_str).is_none() {
            return bad(format!("tools[{i}] has no string `function.name`"));
        }
    }
    let mut tools = tools.clone();
    defang_value(&mut tools);
    Ok(Some(tools))
}

/// Validates a `POST /api/chat` body: `messages`, `max_tokens`, `thinking`, `tools`, and the
/// optional `temperature` / `top_p` (greedy by default). The Python engine's other knobs (`mode`,
/// `k`, `fast`, `topk`, `min_experts`, `api`, `renew`, ...) are accepted and ignored.
pub fn parse_chat_request(body: &[u8]) -> std::result::Result<ChatRequest, BadRequest> {
    let Ok(root) = serde_json::from_slice::<Value>(body) else {
        return bad("the request body is not valid JSON");
    };
    if !root.is_object() {
        return bad("the request body must be a JSON object");
    }
    let Some(raw) = root.get("messages").and_then(Value::as_array) else {
        return bad("`messages` is required and must be an array");
    };
    if raw.is_empty() {
        return bad("`messages` must not be empty");
    }
    let messages = parse_messages(raw)?;
    let max_tokens = match root.get("max_tokens").filter(|v| !v.is_null()) {
        None => DEFAULT_MAX_TOKENS,
        Some(v) => match v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)) {
            Some(n) if n >= 1 => usize::try_from(n).unwrap_or(usize::MAX),
            _ => return bad("`max_tokens` must be a positive integer"),
        },
    };
    let thinking = match root.get("thinking") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return bad("`thinking` must be a boolean"),
    };
    let temperature = number(&root, "temperature", (0.0, 2.0))?.unwrap_or(0.0) as f32;
    let top_p = number(&root, "top_p", (0.0, 1.0))?.unwrap_or(1.0) as f32;
    let seed = root
        .get("seed")
        .and_then(Value::as_u64)
        .unwrap_or_else(fresh_seed);
    Ok(ChatRequest {
        messages,
        max_tokens,
        temperature,
        top_p,
        seed,
        stop: Vec::new(),
        stream: true,
        include_usage: false,
        model: None,
        tools: parse_tools(root.get("tools"))?,
        thinking: Some(thinking),
        effort: None,
        // The text of an answer may be followed by a tool call message.
        stop_after_text: false,
        any_lane: false,
        stream_tool_args: false,
    })
}

// ---- the model's messages as the app's text ----

/// Turns the model's deltas into the text the app parses: reasoning as a `<think>` block, tool
/// calls as `<tool_call>` blocks.
pub struct Translator {
    thinking: bool,
    think: Think,
    /// The last character sent (after which a tool call needs a line break, or not).
    last: Option<char>,
}

#[derive(PartialEq, Eq)]
enum Think {
    Unopened,
    Open,
    Closed,
}

impl Translator {
    /// `thinking`: whether the request asked for reasoning to be shown.
    pub fn new(thinking: bool) -> Self {
        Self {
            thinking,
            think: Think::Unopened,
            last: None,
        }
    }

    /// The text for `delta`, `None` when there is nothing to send (dropped reasoning).
    pub fn push(&mut self, delta: &Delta) -> Option<String> {
        let mut out = String::new();
        match delta.channel {
            Channel::Reasoning => {
                // Reasoning after the block was closed has no place in the text.
                if !self.thinking || self.think == Think::Closed {
                    return None;
                }
                if self.think == Think::Unopened {
                    out.push_str("<think>\n");
                    self.think = Think::Open;
                }
                out.push_str(&delta.text);
            }
            Channel::Content => {
                out.push_str(self.close_think());
                out.push_str(&delta.text);
            }
            Channel::ToolCall => {
                let closing = self.close_think();
                out.push_str(closing);
                // The call starts a line of its own.
                let before = if closing.is_empty() {
                    self.last
                } else {
                    Some('\n')
                };
                if before.is_some_and(|c| c != '\n') {
                    out.push('\n');
                }
                out.push_str("<tool_call>\n");
                out.push_str(&delta.text);
                out.push_str("\n</tool_call>");
            }
            // Only requested by the Anthropic route.
            Channel::ToolStart | Channel::ToolArgs | Channel::ToolEnd => return None,
        }
        self.last = out.chars().last().or(self.last);
        (!out.is_empty()).then_some(out)
    }

    /// The end of the reasoning, once the answer (or a tool call) starts. With thinking on and
    /// no reasoning at all, an empty block: the app takes everything before `</think>` for
    /// reasoning, so a reply without the tag would show up as thought.
    fn close_think(&mut self) -> &'static str {
        let close = match (self.thinking, &self.think) {
            (false, _) | (_, Think::Closed) => "",
            (true, Think::Open) => "\n</think>\n\n",
            (true, Think::Unopened) => "<think>\n\n</think>\n\n",
        };
        self.think = Think::Closed;
        close
    }
}

// ---- POST /api/chat ----

struct ChatSink<'a> {
    sse: Sse,
    state: &'a AppState,
    translator: Translator,
    started: Instant,
    first: bool,
    prefilled: Option<Prefilled>,
    /// When the first token arrived, and the time of the last stats event.
    first_token: Option<Instant>,
    last_stats: Instant,
    prefill_sent: bool,
}

impl ChatSink<'_> {
    fn event(&mut self, event: &Value) -> Result<()> {
        self.sse.event(&event.to_string())?;
        Ok(())
    }

    fn prefill_event(&mut self) -> Result<()> {
        let Some(p) = self.prefilled else {
            return Ok(());
        };
        if std::mem::replace(&mut self.prefill_sent, true) {
            return Ok(());
        }
        let secs = p.elapsed.as_secs_f64();
        let new = p.prompt_tokens - p.reused_tokens;
        self.event(&json!({
            "type": "prefill",
            "ttft_s": round(secs, 3),
            "prompt_tokens": p.prompt_tokens,
            "reused_tokens": p.reused_tokens,
            "prefill_s": round(secs, 3),
            "prefill_tok_s": round(new as f64 / secs.max(1e-9), 1),
        }))
    }
}

impl Sink for ChatSink<'_> {
    fn progress(&mut self, progress: &PrefillProgress) -> Result<()> {
        if self.state.stop_requested() {
            return Err(Stopped.into());
        }
        self.state
            .set_progress(self.first, false, self.started, *progress);
        Ok(())
    }

    fn prefilled(&mut self, prefilled: &Prefilled) {
        self.state.clear_progress();
        self.prefilled = Some(*prefilled);
    }

    fn delta(&mut self, delta: &Delta, tokens: usize) -> Result<()> {
        if self.state.stop_requested() {
            return Err(Stopped.into());
        }
        let now = Instant::now();
        if self.first_token.is_none() {
            self.first_token = Some(now);
            self.last_stats = now;
            self.prefill_event()?;
        }
        if let Some(text) = self.translator.push(delta) {
            self.event(&json!({"type": "token", "text": text}))?;
        }
        let decoded = tokens.saturating_sub(1);
        if decoded > 0 && now.duration_since(self.last_stats) >= STATS_EVERY {
            let since_first = now.duration_since(self.first_token.unwrap_or(now));
            self.last_stats = now;
            self.event(&json!({
                "type": "stats",
                "decode_tok_s": round(decoded as f64 / since_first.as_secs_f64().max(1e-9), 2),
                "tokens": decoded,
            }))?;
        }
        Ok(())
    }
}

/// Answers `POST /api/chat` on the engine thread: the event stream opens at once and ends with
/// `done` (also when stopped) or `error`.
pub fn chat(request: Request, chat: &ChatRequest, backend: &mut impl Backend, state: &AppState) {
    let Ok(sse) = open_sse(request) else { return };
    let started = Instant::now();
    let first = state.generations.fetch_add(1, Ordering::SeqCst) == 0;
    let mut sink = ChatSink {
        sse,
        state,
        translator: Translator::new(chat.thinking.unwrap_or(false)),
        started,
        first,
        prefilled: None,
        first_token: None,
        last_stats: started,
        prefill_sent: false,
    };
    let result = backend.run(chat, &mut sink);
    // A client that went away mid-stream is not worth reporting: the writes just fail.
    let _ = finish(&mut sink, result, started);
}

fn finish(sink: &mut ChatSink<'_>, result: Result<Outcome>, started: Instant) -> Result<()> {
    let end = Instant::now();
    match result {
        Ok(outcome) => {
            sink.prefill_event()?;
            let first_token = sink.first_token.unwrap_or(end);
            let decoded = outcome.completion_tokens.saturating_sub(1);
            let decode_s = end.duration_since(first_token).as_secs_f64();
            let prefill_s = sink
                .prefilled
                .map_or_else(|| end.duration_since(started), |p| p.elapsed)
                .as_secs_f64();
            let new = outcome.prompt_tokens - outcome.reused_tokens;
            let finish = match outcome.finish {
                FinishReason::Stop => "stop",
                FinishReason::Length => "length",
                FinishReason::Repetition => "repetition",
            };
            sink.event(&json!({
                "type": "done",
                "output_tokens": outcome.completion_tokens,
                "decode_tok_s": if decode_s > 0.0 { round(decoded as f64 / decode_s, 2) } else { 0.0 },
                "prompt_tokens": outcome.prompt_tokens,
                "reused_tokens": outcome.reused_tokens,
                "prefill_s": round(prefill_s, 3),
                "prefill_tok_s": round(new as f64 / prefill_s.max(1e-9), 1),
                "decode_s": round(decode_s, 3),
                "total_s": round(end.duration_since(started).as_secs_f64(), 3),
                "stopped": outcome.stopped,
                "finish_reason": finish,
                "mode_name": "greedy",
            }))?;
        }
        Err(e) => sink.event(&json!({"type": "error", "error": format!("{e:#}")}))?,
    }
    sink.sse.finish()?;
    Ok(())
}

// ---- POST /api/typing ----

/// Answers `POST /api/typing` on the engine thread: prefills what cannot change while the last
/// message is typed (the backend decides how much) and answers with the tokens held. A request
/// of a newer epoch (a generation, a later typing) ends it at the next chunk boundary; what was
/// fed stays. Anything that is no usable conversation, or that has been superseded before it
/// starts, answers with what is held already.
pub fn typing(
    request: Request,
    chat: Option<&ChatRequest>,
    epoch: u64,
    backend: &mut impl Backend,
    state: &AppState,
) {
    let result = match chat {
        Some(chat) if !state.typing_superseded(epoch) => {
            let started = Instant::now();
            let first = state.generations.load(Ordering::SeqCst) == 0;
            let result = backend.preload(chat, &mut |progress| {
                if state.typing_superseded(epoch) {
                    return Ok(false);
                }
                state.set_progress(first, true, started, *progress);
                Ok(true)
            });
            state.clear_progress();
            result
        }
        _ => Ok(backend.session_tokens()),
    };
    state.set_session_tokens(backend.session_tokens());
    let body = match result {
        Ok(held) => json!({"ok": true, "preloaded_tokens": held}),
        Err(e) => json!({"ok": false, "preloaded_tokens": 0, "error": format!("{e:#}")}),
    };
    respond_json(request, 200, &body);
}
