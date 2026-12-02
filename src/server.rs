//! HTTP server: the OpenAI-compatible `GET /v1/models` and `POST /v1/chat/completions` (plain
//! JSON or `stream: true` as server-sent events), the Anthropic Messages API (see
//! [`crate::anthropic`]) and the app protocol for native front ends (see [`crate::app_api`]).
//!
//! The engine holds one sequence at a time and is not `Send` (Metal objects), so it lives on
//! the thread that calls [`HttpServer::serve`], which runs the generation jobs strictly one
//! after another. A few acceptor threads take the requests: the cheap status routes are
//! answered right there, so they respond while a generation runs, and the jobs are handed to
//! the engine thread through a queue.

use std::fmt;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::anthropic::{self, MessagesRequest};
use crate::app_api::{self, defang, AppState};
use crate::chat::Message;
use crate::generate::{
    Channel, Delta, FinishReason, GenOptions, Generation, Markers, TokenEngine, Vocab, MARK_ALIGN,
    PREFILL_CHUNK,
};
use crate::sample::SamplerOptions;

/// Largest request body accepted.
const MAX_BODY: usize = 8 << 20;
pub(crate) const MAX_STOP_STRINGS: usize = 16;
const DEFAULT_MAX_TOKENS: usize = 1024;
/// Threads that take requests. A request with a body is read on a thread of its own, so a
/// stalled client (a body that never arrives) holds that thread, not an acceptor.
const ACCEPTORS: usize = 4;
/// Bodies read at the same time; past this a `POST` is refused with 503 (`GET` routes keep
/// answering). tiny_http has no read timeout, so a client that stalls holds its slot.
const MAX_BODY_READERS: usize = 32;
/// Generation jobs that may wait for the engine; past this a request is refused with 429 (529
/// on the Anthropic route, its "overloaded"), instead of piling up work nobody may still want.
const MAX_QUEUED_JOBS: usize = 16;
/// How often the waiting threads look at the stop flag.
const TICK: Duration = Duration::from_millis(100);

/// A parsed `POST /v1/chat/completions` body.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    /// Seeds the sampler. Like OpenAI's `seed`, a best effort: the same request gives the same
    /// answer from the same engine state, but a prompt whose beginning is reused from an earlier
    /// request (held in memory or restored from the archive) is processed by another numeric
    /// path than a prompt fed whole (tokens the model generated were decoded one by one, the
    /// prompt is prefilled in batches), and its logits, hence its draws, can differ.
    pub seed: u64,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub model: Option<String>,
    /// Tools offered to the model, in OpenAI function format (the app's protocol).
    pub tools: Option<Value>,
    /// The thinking switch (reasoning effort 0.9 or "none"); `None` leaves the template's default.
    pub thinking: Option<bool>,
    /// A reasoning effort in [0, 0.99] that overrides what `thinking` selects.
    pub effort: Option<f64>,
    /// End at the end of a text message ([`GenOptions::stop_after_text`]).
    pub stop_after_text: bool,
    /// May be served by any of the backend's engine lanes (the one holding the conversation, or
    /// else the one to start a new conversation in); `false`: always the main lane, which the
    /// app's typing preload also uses.
    pub any_lane: bool,
    /// Stream a tool call's arguments as they are generated ([`Generation::stream_tool_args`]);
    /// only the Anthropic route with `stream: true` asks for it.
    pub stream_tool_args: bool,
}

/// An error that is the client's fault (HTTP 400).
#[derive(Debug)]
pub struct BadRequest(pub String);

impl fmt::Display for BadRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BadRequest {}

pub(crate) fn bad<T>(message: impl Into<String>) -> std::result::Result<T, BadRequest> {
    Err(BadRequest(message.into()))
}

pub(crate) fn fresh_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    nanos
        ^ COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9)
}

/// Text of a message `content`: a string, or an array of text parts.
pub(crate) fn message_text(content: &Value) -> std::result::Result<String, BadRequest> {
    match content {
        Value::String(s) => Ok(s.clone()),
        Value::Null => Ok(String::new()),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                match part {
                    Value::String(s) => text.push_str(s),
                    Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => {
                        match o.get("text").and_then(Value::as_str) {
                            Some(t) => text.push_str(t),
                            None => return bad("a text content part needs a string `text`"),
                        }
                    }
                    _ => return bad("only text content parts are supported"),
                }
            }
            Ok(text)
        }
        _ => bad("`content` must be a string or an array of text parts"),
    }
}

pub(crate) fn number(
    body: &Value,
    key: &str,
    range: (f64, f64),
) -> std::result::Result<Option<f64>, BadRequest> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if x >= range.0 && x <= range.1 => Ok(Some(x)),
            Some(_) => bad(format!(
                "`{key}` must be between {} and {}",
                range.0, range.1
            )),
            None => bad(format!("`{key}` must be a number")),
        },
    }
}

/// Validates a chat-completion body. Unknown fields are ignored, as OpenAI clients send many.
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
    let mut messages = Vec::with_capacity(raw.len());
    // The tool name of every call id an assistant message declared, for the `tool` messages.
    let mut call_names = std::collections::HashMap::new();
    for (i, m) in raw.iter().enumerate() {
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
        let calls = match role {
            "assistant" => tool_calls_of(m, i, &mut call_names)?,
            _ => Vec::new(),
        };
        let content = match m.get("content") {
            // An assistant message that only calls tools has no text.
            None | Some(Value::Null) if !calls.is_empty() => String::new(),
            Some(c) => {
                message_text(c).map_err(|e| BadRequest(format!("messages[{i}]: {}", e.0)))?
            }
            None => return bad(format!("messages[{i}] has no `content`")),
        };
        // The tokenizer reads `<|name|>` in a string as the special token of that name: text a
        // client sends must never become framing (see `app_api::defang`).
        let mut message = Message::new(role, &defang(&content));
        match role {
            "assistant" => {
                message.reasoning_content = m
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|s| defang(s).into_owned());
                message.tool_calls = calls;
            }
            "tool" => {
                message.name = m
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .and_then(|id| call_names.get(id).cloned())
                    .or_else(|| m.get("name").and_then(Value::as_str).map(str::to_owned))
                    .map(|n| defang(&n).into_owned());
            }
            _ => {}
        }
        messages.push(message);
    }
    if messages.last().map(|m| m.role.as_str()) == Some("assistant") {
        return bad("the last message must come from the user or the system");
    }

    let max_tokens = match (root.get("max_tokens"), root.get("max_completion_tokens")) {
        (Some(v), _) | (None, Some(v)) if !v.is_null() => match v.as_u64() {
            Some(n) if n >= 1 => usize::try_from(n).unwrap_or(usize::MAX),
            _ => return bad("`max_tokens` must be a positive integer"),
        },
        _ => DEFAULT_MAX_TOKENS,
    };
    let temperature = number(&root, "temperature", (0.0, 2.0))?.unwrap_or(1.0) as f32;
    let top_p = number(&root, "top_p", (0.0, 1.0))?.unwrap_or(1.0) as f32;
    let seed = match root.get("seed") {
        None | Some(Value::Null) => fresh_seed(),
        Some(v) => match v.as_u64().or_else(|| v.as_i64().map(|s| s as u64)) {
            Some(s) => s,
            None => return bad("`seed` must be an integer"),
        },
    };
    let stop = match root.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(list)) => {
            if list.len() > MAX_STOP_STRINGS {
                return bad(format!("`stop` takes at most {MAX_STOP_STRINGS} strings"));
            }
            let mut out = Vec::new();
            for v in list {
                match v.as_str() {
                    Some(s) => out.push(s.to_owned()),
                    None => return bad("`stop` must be a string or an array of strings"),
                }
            }
            out
        }
        Some(_) => return bad("`stop` must be a string or an array of strings"),
    };
    let stream = match root.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return bad("`stream` must be a boolean"),
    };
    if let Some(n) = root.get("n").filter(|n| !n.is_null()) {
        if n.as_u64() != Some(1) {
            return bad("only `n` = 1 is supported");
        }
    }
    let tools = parse_openai_tools(&root)?;
    let include_usage = root
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(ChatRequest {
        messages,
        max_tokens,
        temperature,
        top_p,
        seed,
        stop,
        stream,
        include_usage,
        model: root.get("model").and_then(Value::as_str).map(str::to_owned),
        stream_tool_args: stream && tools.is_some(),
        tools,
        thinking: None,
        effort: None,
        stop_after_text: true,
        any_lane: false,
    })
}

/// The `tool_calls` of an assistant message, in the template's shape (arguments as an object;
/// OpenAI sends them as a JSON string). Their ids are recorded with their names.
fn tool_calls_of(
    m: &Value,
    i: usize,
    names: &mut std::collections::HashMap<String, String>,
) -> std::result::Result<Vec<crate::chat::ToolCall>, BadRequest> {
    let Some(list) = m.get("tool_calls").filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let Some(list) = list.as_array() else {
        return bad(format!("messages[{i}]: `tool_calls` must be an array"));
    };
    let mut calls = Vec::with_capacity(list.len());
    for (j, call) in list.iter().enumerate() {
        let at = |what: &str| BadRequest(format!("messages[{i}].tool_calls[{j}]: {what}"));
        let Some(name) = call.pointer("/function/name").and_then(Value::as_str) else {
            return Err(at("needs a string `function.name`"));
        };
        let mut arguments = match call.pointer("/function/arguments") {
            None | Some(Value::Null) => json!({}),
            Some(Value::String(text)) if text.trim().is_empty() => json!({}),
            Some(Value::String(text)) => serde_json::from_str(text)
                .map_err(|_| at("`function.arguments` is not valid JSON"))?,
            Some(other) => other.clone(),
        };
        app_api::defang_value(&mut arguments);
        let Value::Object(arguments) = arguments else {
            return Err(at("`function.arguments` must be a JSON object"));
        };
        if let Some(id) = call.get("id").and_then(Value::as_str) {
            names.insert(id.to_owned(), name.to_owned());
        }
        calls.push(crate::chat::ToolCall {
            kind: "function".into(),
            function: crate::chat::ToolFunction {
                name: defang(name).into_owned(),
                arguments,
            },
        });
    }
    Ok(calls)
}

/// `tools` (`{"type": "function", "function": {name, description, parameters}}`, the template's
/// own format), validated and defanged; `tool_choice: "none"` declares none.
fn parse_openai_tools(root: &Value) -> std::result::Result<Option<Value>, BadRequest> {
    let Some(tools) = root.get("tools").filter(|t| !t.is_null()) else {
        return Ok(None);
    };
    if root.get("tool_choice").and_then(Value::as_str) == Some("none") {
        return Ok(None);
    }
    let Some(list) = tools.as_array() else {
        return bad("`tools` must be an array");
    };
    let mut declared = Vec::with_capacity(list.len());
    for (i, tool) in list.iter().enumerate() {
        if tool
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function")
            != "function"
        {
            return bad(format!("tools[{i}]: only `function` tools are supported"));
        }
        let Some(name) = tool.pointer("/function/name").and_then(Value::as_str) else {
            return bad(format!("tools[{i}] has no string `function.name`"));
        };
        let mut function = serde_json::Map::new();
        function.insert("name".into(), json!(name));
        if let Some(d) = tool
            .pointer("/function/description")
            .and_then(Value::as_str)
        {
            function.insert("description".into(), json!(d));
        }
        if let Some(p) = tool
            .pointer("/function/parameters")
            .filter(|p| p.is_object())
        {
            function.insert("parameters".into(), p.clone());
        }
        declared.push(json!({"type": "function", "function": function}));
    }
    if declared.is_empty() {
        return Ok(None);
    }
    let mut declared = Value::Array(declared);
    app_api::defang_value(&mut declared);
    Ok(Some(declared))
}

/// How a generation ended.
#[derive(Debug, Clone, Copy)]
pub struct Outcome {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish: FinishReason,
    /// Prompt tokens that were already in the engine and not fed again.
    pub reused_tokens: usize,
    /// Ended by [`Stopped`] from the sink.
    pub stopped: bool,
    /// The index in `ChatRequest::stop` of the stop string that ended the generation.
    pub stop_index: Option<usize>,
}

/// A prompt that does not fit the engine's context: the client's fault (HTTP 400). Its own type
/// so that a route can word it in its own vocabulary and a client can tell it from other 400s.
#[derive(Debug)]
pub struct PromptTooLong {
    pub prompt_tokens: usize,
    pub context: usize,
}

impl fmt::Display for PromptTooLong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the prompt of {} tokens exceeds the {}-token context",
            self.prompt_tokens, self.context
        )
    }
}

impl std::error::Error for PromptTooLong {}

/// Returned by a [`Sink`] to end the generation early and cleanly (the app's stop button): the
/// backend reports it as an [`Outcome`] with `stopped` set, not as an error.
#[derive(Debug)]
pub struct Stopped;

impl fmt::Display for Stopped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("stopped")
    }
}

impl std::error::Error for Stopped {}

/// How far the prompt has been processed.
#[derive(Debug, Clone, Copy)]
pub struct PrefillProgress {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    /// Tokens that are fed in this request (the prompt minus the reused ones) and how many of
    /// them are done.
    pub new_tokens: usize,
    pub done_tokens: usize,
}

/// The prompt is in: the first token is known.
#[derive(Debug, Clone, Copy)]
pub struct Prefilled {
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    /// From the start of the request to the first token.
    pub elapsed: Duration,
}

/// Where a generation reports to. An `Err` from any method aborts it (the client went away);
/// [`Stopped`] ends it cleanly.
pub trait Sink {
    /// The prompt has been processed up to `progress.done_tokens`; called before every chunk.
    fn progress(&mut self, _progress: &PrefillProgress) -> Result<()> {
        Ok(())
    }

    /// The prompt is processed and the first token sampled; the first `delta` may follow.
    fn prefilled(&mut self, _prefilled: &Prefilled) {}

    /// A piece of text; `tokens` is the number of tokens generated so far.
    fn delta(&mut self, delta: &Delta, tokens: usize) -> Result<()>;

    /// A decode step that produced nothing to send (the model is inside a tool call, which goes
    /// out whole). An error ends the generation, like one from `delta`.
    fn idle(&mut self, _tokens: usize) -> Result<()> {
        Ok(())
    }
}

/// Counts the tokens of a request's prompt without touching the engine (so it can answer while
/// a generation runs, from any thread).
pub type Counter = Arc<dyn Fn(&ChatRequest) -> Result<usize> + Send + Sync>;

/// Something that answers chat requests, one at a time.
pub trait Backend {
    /// A prompt token counter that does not need the engine, when the backend has one.
    fn counter(&self) -> Option<Counter> {
        None
    }

    /// Runs the request, reporting to `sink`.
    fn run(&mut self, request: &ChatRequest, sink: &mut dyn Sink) -> Result<Outcome>;

    /// Runs the request, calling `on_delta` for every piece of text as it is produced. An
    /// `Err` from the callback (the client went away) aborts the generation.
    fn complete(
        &mut self,
        request: &ChatRequest,
        on_delta: &mut dyn FnMut(&Delta) -> Result<()>,
    ) -> Result<Outcome> {
        struct Plain<'a>(&'a mut dyn FnMut(&Delta) -> Result<()>);
        impl Sink for Plain<'_> {
            fn delta(&mut self, delta: &Delta, _tokens: usize) -> Result<()> {
                (self.0)(delta)
            }
        }
        self.run(request, &mut Plain(on_delta))
    }

    /// Tokens the engine holds that the next prompt may continue from.
    fn session_tokens(&self) -> usize {
        0
    }

    /// Feeds the part of the request's prompt that cannot change while the user is still typing
    /// the last message, so that the request that follows only has its tail left to do.
    /// `progress` is called before every chunk (an `Err` aborts); returning `false` ends the
    /// preload at that chunk boundary, keeping what was fed. Returns the tokens held afterwards.
    /// A backend that cannot do it holds what it held.
    fn preload(
        &mut self,
        _request: &ChatRequest,
        _progress: &mut dyn FnMut(&PrefillProgress) -> Result<bool>,
    ) -> Result<usize> {
        Ok(self.session_tokens())
    }
}

/// Turns a conversation into prompt tokens and token ids back into text.
pub trait TextCodec: Vocab {
    fn prompt(&self, messages: &[Message]) -> Result<Vec<u32>>;

    /// The prompt of a request, with its tools and thinking switch; a codec without a template
    /// for them ignores both.
    fn prompt_for(&self, request: &ChatRequest) -> Result<Vec<u32>> {
        self.prompt(&request.messages)
    }

    /// How many leading tokens of `prompt` (the rendering of a conversation whose last user
    /// message is still being typed) cannot change when that message grows. A codec that does
    /// not know says 0: nothing is preloaded.
    fn stable_prefix(&self, _prompt: &[u32]) -> usize {
        0
    }
}

/// The real thing: token engines plus the tokenizer, chat template and framing ids.
pub struct LocalBackend<E: TokenEngine, C: TextCodec> {
    /// The first lane is the main one (the app's protocol and the OpenAI route use only it).
    lanes: Vec<Lane<E>>,
    codec: Arc<C>,
    markers: Markers,
    eos: Vec<u32>,
    /// Requests served so far (the lanes' clock).
    clock: u64,
}

/// A preload feeds this many tokens between two looks at whether it is still wanted.
const PRELOAD_CHUNK: usize = PREFILL_CHUNK / 2;
/// A stable prefix shorter than this is not worth a batched step (about 120 ms however short).
const PRELOAD_MIN: usize = 16;

/// One engine with the bookkeeping of what it holds. `LocalBackend` has one lane, or several
/// (see [`LocalBackend::with_lane`]): conversations that do not share a prefix then keep their
/// own engine instead of resetting each other's.
struct Lane<E: TokenEngine> {
    engine: E,
    /// What the engine's sequence holds (prompt and generated tokens) when it can be continued;
    /// a prompt that starts with all of it is fed only the rest.
    session: Vec<u32>,
    /// The tokens the engine's restore point (`mark`) is at, empty when there is none. A prompt
    /// that starts with all of them is served by `rewind_to_mark` and feeding the rest.
    marked: Vec<u32>,
    /// When the lane was last used (a counter of requests; 0: never).
    used: u64,
}

/// Prompt tokens a lane must be able to reuse for a request to count as continuing the
/// conversation the lane holds. A lane's restore point is the end of its last prompt (at least
/// 16 tokens, which is mostly the template's own framing, the same in every request), so a
/// request that shares all of a longer one really continues it.
const AFFINITY_MIN: usize = 64;

impl<E: TokenEngine> Lane<E> {
    fn new(engine: E) -> Self {
        Self {
            engine,
            session: Vec::new(),
            marked: Vec::new(),
            used: 0,
        }
    }

    /// How many tokens of `prompt` this lane can serve from what it holds: the whole held
    /// sequence when the prompt continues it, else the restore point when the prompt starts
    /// with that, else nothing.
    fn reusable(&self, prompt: &[u32]) -> usize {
        if !self.session.is_empty()
            && self.session.len() < prompt.len()
            && prompt.starts_with(&self.session)
        {
            self.session.len()
        } else if !self.marked.is_empty()
            && self.marked.len() < prompt.len()
            && prompt.starts_with(&self.marked)
        {
            self.marked.len()
        } else {
            0
        }
    }

    fn holds_something(&self) -> bool {
        !self.session.is_empty() || !self.marked.is_empty()
    }

    /// Brings the engine to `target` (a stable prompt prefix) and marks it there: from the
    /// restore point when `target` extends the tokens it is at, from nothing otherwise.
    fn preload_tokens(
        &mut self,
        target: &[u32],
        progress: &mut dyn FnMut(&PrefillProgress) -> Result<bool>,
    ) -> Result<usize> {
        if self.marked == target {
            return Ok(target.len());
        }
        let mut at = 0;
        if !self.marked.is_empty() && target.starts_with(&self.marked) {
            match self.engine.rewind_to_mark() {
                Ok(()) => at = self.marked.len(),
                Err(_) => self.marked.clear(),
            }
        }
        if at == 0 {
            self.engine.reset()?;
            self.marked.clear();
        }
        // The archive may hold a longer prefix than the restore point does.
        let mut restored = false;
        if self.engine.archived_prefix(target, true) > at {
            self.marked.clear();
            at = match self.engine.restore_archived(target, true) {
                Ok(n) if n > 0 => {
                    self.marked = target[..n].to_vec();
                    restored = true;
                    n
                }
                _ => 0,
            };
            if at == 0 {
                self.engine.reset()?;
            }
        }
        let reused = at;
        let new_tokens = target.len() - reused;
        // The end of the part of the prompt that later conversations share: the archive keeps a
        // snapshot there when this sequence starts from nothing.
        self.engine
            .archive_anchor((reused == 0 || restored).then_some(target.len()));
        for chunk in target[reused..].chunks(PRELOAD_CHUNK) {
            let report = PrefillProgress {
                prompt_tokens: target.len(),
                reused_tokens: reused,
                new_tokens,
                done_tokens: at - reused,
            };
            if !progress(&report)? {
                break;
            }
            self.engine.feed_batched(chunk)?;
            at += chunk.len();
        }
        // What was fed is a prefix of `target` in any case; keeping it is what lets the request
        // that cancelled this preload start from there.
        self.engine.archive_anchor(None);
        if at == reused {
            return Ok(self.marked.len());
        }
        self.engine.mark()?;
        self.marked = target[..at].to_vec();
        Ok(at)
    }
}

impl<E: TokenEngine, C: TextCodec> LocalBackend<E, C> {
    pub fn new(engine: E, codec: C, markers: Markers, eos: Vec<u32>) -> Self {
        Self {
            lanes: vec![Lane::new(engine)],
            codec: Arc::new(codec),
            markers,
            eos,
            clock: 0,
        }
    }

    /// Adds a lane: another engine, normally with a smaller context, for the requests that
    /// [`ChatRequest::any_lane`] lets it serve. Which lane serves a request is decided by what
    /// the lanes hold (see [`LocalBackend::pick_lane`]), so that a title request, a subagent
    /// and the main conversation of a client do not reset one another.
    #[must_use]
    pub fn with_lane(mut self, engine: E) -> Self {
        self.lanes.push(Lane::new(engine));
        self
    }

    /// The main engine, for inspection.
    pub fn engine(&self) -> &E {
        &self.lanes[0].engine
    }

    /// The engine of lane `index`, for inspection.
    pub fn lane_engine(&self, index: usize) -> Option<&E> {
        self.lanes.get(index).map(|l| &l.engine)
    }

    /// The lane for a request with this prompt. A request that may use any lane goes to the
    /// one that can reuse the most of its prompt (at least [`AFFINITY_MIN`] tokens: it continues
    /// that conversation). Otherwise it starts a new conversation, in a lane the prompt fits:
    /// an empty one if there is one, preferring (smallest first) those where the prompt can
    /// still grow fourfold, then twofold, so that the big lane stays free for a conversation
    /// that needs it; when every lane holds something, the least recently used.
    fn pick_lane(&self, prompt: &[u32], any_lane: bool) -> usize {
        if !any_lane || self.lanes.len() == 1 {
            return 0;
        }
        let n = prompt.len();
        let fits = |l: &Lane<E>| n < l.engine.context();
        let best = self
            .lanes
            .iter()
            .enumerate()
            .filter(|(_, l)| fits(l))
            .map(|(i, l)| (l.reusable(prompt), std::cmp::Reverse(i)))
            .max();
        if let Some((reusable, std::cmp::Reverse(i))) = best {
            if reusable >= AFFINITY_MIN {
                return i;
            }
        }
        self.lanes
            .iter()
            .enumerate()
            .filter(|(_, l)| fits(l))
            .min_by_key(|(i, l)| {
                let context = l.engine.context();
                let held = l.holds_something();
                let (room, size) = if held {
                    (0, 0)
                } else {
                    (
                        usize::from(context / n < 4) + usize::from(context / n < 2),
                        context,
                    )
                };
                (held, room, size, l.used, *i)
            })
            // None fits: lane 0 says so (the run refuses the prompt).
            .map_or(0, |(i, _)| i)
    }
}

impl<E: TokenEngine, C: TextCodec + Send + Sync + 'static> Backend for LocalBackend<E, C> {
    fn counter(&self) -> Option<Counter> {
        let codec = Arc::clone(&self.codec);
        Some(Arc::new(move |request| {
            Ok(codec.prompt_for(request)?.len())
        }))
    }

    fn session_tokens(&self) -> usize {
        self.lanes[0].session.len().max(self.lanes[0].marked.len())
    }

    fn preload(
        &mut self,
        request: &ChatRequest,
        progress: &mut dyn FnMut(&PrefillProgress) -> Result<bool>,
    ) -> Result<usize> {
        let prompt = self.codec.prompt_for(request)?;
        let stable = self.codec.stable_prefix(&prompt).min(prompt.len());
        // Cut at a multiple of MARK_ALIGN, so that the prompt fed in pieces gives what it gives
        // fed whole (see `Generation::resume_marking`); the rest is for the send.
        let target = &prompt[..stable / MARK_ALIGN * MARK_ALIGN];
        self.clock += 1;
        let lane = &mut self.lanes[0];
        if target.len() < PRELOAD_MIN || target.len() >= lane.engine.context() {
            return Ok(lane.session.len().max(lane.marked.len()));
        }
        lane.used = self.clock;
        // The engine is about to change under whatever generation it last ran.
        lane.session.clear();
        let result = lane.preload_tokens(target, progress);
        if result.is_err() {
            lane.marked.clear();
        }
        result
    }

    fn run(&mut self, request: &ChatRequest, sink: &mut dyn Sink) -> Result<Outcome> {
        let started = Instant::now();
        let prompt = self.codec.prompt_for(request)?;
        let context = self
            .lanes
            .iter()
            .map(|l| l.engine.context())
            .max()
            .unwrap_or(0);
        if prompt.is_empty() || prompt.len() >= context {
            return Err(PromptTooLong {
                prompt_tokens: prompt.len(),
                context,
            }
            .into());
        }
        // Before anything touches the engine: a refused request leaves the session as it was.
        let sampler = SamplerOptions {
            temperature: request.temperature,
            top_p: request.top_p,
            seed: request.seed,
        };
        sampler
            .validate()
            .map_err(|e| BadRequest(format!("{e:#}")))?;
        // A continuable generation that just ended is followed exactly; otherwise the restore
        // point at the previous prompt; otherwise the engine starts over. The session is only
        // restored by a generation that ends well; the restore point survives a stop and is
        // dropped when anything goes wrong (or the engine is reset, which ends it).
        let picked = self.pick_lane(&prompt, request.any_lane);
        self.clock += 1;
        let Self {
            lanes,
            codec,
            markers,
            eos,
            clock,
        } = self;
        let lane = &mut lanes[picked];
        lane.used = *clock;
        // The archive's longest prefix of the prompt against what the lane holds in memory: the
        // longer one is reused.
        let archive_len = lane.engine.archived_prefix(&prompt, false);
        let in_memory = lane.reusable(&prompt);
        if anthropic::logging() {
            let common =
                |held: &[u32]| held.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
            eprintln!(
                "[run] lane={picked} prompt={} held={} common_with_held={} marked={} common_with_mark={} archive={archive_len}",
                prompt.len(),
                lane.session.len(),
                common(&lane.session),
                lane.marked.len(),
                common(&lane.marked)
            );
        }
        let mut session = std::mem::take(&mut lane.session);
        let mut restored = 0;
        if archive_len > in_memory {
            // The lane's sequence is replaced either way: its own state was streamed to the
            // archive as it was produced.
            session.clear();
            lane.marked.clear();
            // A failed restore leaves nothing reused, and the generation then resets the engine
            // itself (`reused == 0`), so the error is only worth reporting.
            restored = lane
                .engine
                .restore_archived(&prompt, false)
                .unwrap_or_else(|e| {
                    eprintln!("[archive] restore failed: {e:#}");
                    0
                });
        }
        // A continuation of the held sequence goes past the engine's restore point without
        // moving it (a new one is only taken in what is fed after `reused`): the old one is
        // still live and still a prefix of the prompt. Dropping it would make the next request
        // that does not continue the sequence exactly (the model's words are re-rendered by
        // the template, rarely to the same tokens) feed the whole prompt again.
        let mut carried = Vec::new();
        let reused = if restored > 0 {
            // The engine holds the archived prefix and a restore point at its end.
            carried = prompt[..restored].to_vec();
            restored
        } else if !session.is_empty()
            && session.len() < prompt.len()
            && prompt.starts_with(&session)
        {
            if lane.engine.marked_position() == Some(lane.marked.len())
                && prompt.starts_with(&lane.marked)
            {
                carried = std::mem::take(&mut lane.marked);
            }
            session.len()
        } else if !lane.marked.is_empty()
            && lane.marked.len() < prompt.len()
            && prompt.starts_with(&lane.marked)
            && lane.engine.rewind_to_mark().is_ok()
        {
            lane.marked.len()
        } else {
            lane.marked.clear();
            0
        };
        let options = GenOptions {
            max_tokens: request.max_tokens,
            sampler,
            stop: request.stop.clone(),
            eos: eos.clone(),
            stop_after_text: request.stop_after_text,
        };
        let mut outcome = Outcome {
            prompt_tokens: prompt.len(),
            completion_tokens: 0,
            finish: FinishReason::Stop,
            reused_tokens: reused,
            stopped: false,
            stop_index: None,
        };
        let new_tokens = prompt.len() - reused;
        // A sequence that starts here (from nothing or from the archive) gets a snapshot at the end
        // of the part of the prompt before the last user message, where the next conversation
        // that starts alike will want to branch.
        let anchor = (reused == 0 || restored > 0)
            .then(|| {
                let stable = codec.stable_prefix(&prompt).min(prompt.len() - 1);
                stable / MARK_ALIGN * MARK_ALIGN
            })
            .filter(|&at| at > reused);
        lane.engine.archive_anchor(anchor);
        // A greedy run may leave the engine unable to go on (see `continues_after_greedy`).
        let continuable = request.temperature > 0.0 || lane.engine.continues_after_greedy();
        let mut generation = match Generation::resume_marking(
            &mut lane.engine,
            &**codec,
            *markers,
            &prompt,
            reused,
            options,
            true,
            &mut |done_tokens, _| {
                sink.progress(&PrefillProgress {
                    prompt_tokens: prompt.len(),
                    reused_tokens: reused,
                    new_tokens,
                    done_tokens,
                })
            },
        ) {
            Ok(generation) => generation,
            Err(e) if e.is::<Stopped>() => {
                outcome.stopped = true;
                // The stop may have come after the engine took its new restore point (the
                // last pieces of the head, the last token): what `marked` says must be what the
                // engine holds, or the next request rewinds to one position and feeds from
                // another.
                if let Some(at) = lane.engine.marked_position() {
                    lane.marked = prompt[..at.min(prompt.len())].to_vec();
                }
                return Ok(outcome);
            }
            Err(e) => {
                lane.marked.clear();
                return Err(e);
            }
        };
        generation.stream_tool_args(request.stream_tool_args);
        // The restore point is near the end of the prompt (see `resume_marking`).
        lane.marked.clear();
        match generation.marked() {
            Some(at) => lane.marked.extend_from_slice(&prompt[..at]),
            None => lane.marked = carried,
        }
        sink.prefilled(&Prefilled {
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            elapsed: started.elapsed(),
        });
        while let Some(step) = generation.poll() {
            let tokens = generation.completion_tokens();
            let sent = match step? {
                Some(delta) => sink.delta(&delta, tokens),
                None => sink.idle(tokens),
            };
            match sent {
                Ok(()) => {}
                Err(e) if e.is::<Stopped>() => {
                    outcome.stopped = true;
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        outcome.completion_tokens = generation.completion_tokens();
        outcome.finish = generation.finish_reason().unwrap_or(FinishReason::Stop);
        outcome.stop_index = generation.stop_index();
        let generated = continuable.then(|| generation.fed_generated().to_vec());
        drop(generation);
        // At rest: the rest of what was generated, and the state at its end, go to the archive.
        lane.engine.archive_sync();
        if let Some(generated) = generated {
            let mut held = prompt;
            held.extend_from_slice(&generated);
            lane.session = held;
        }
        Ok(outcome)
    }
}

/// Reads `reader` until it ends (or fails), then runs `then`, on a background thread. The
/// server uses it to notice that its parent died: the parent holds the write end of the
/// pipe that is our standard input, and the operating system closes it for a dead process.
pub fn on_eof(
    mut reader: impl Read + Send + 'static,
    then: impl FnOnce() + Send + 'static,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut sink = [0u8; 256];
        while matches!(reader.read(&mut sink), Ok(n) if n > 0) {}
        then();
    })
}

/// The listening socket; can be stopped from another thread.
pub struct HttpServer {
    front: Front,
    jobs: Mutex<mpsc::Receiver<Job>>,
    listening: AtomicBool,
}

/// Lets another thread end [`HttpServer::serve`].
#[derive(Clone)]
pub struct StopHandle {
    inner: Arc<Server>,
    stopped: Arc<AtomicBool>,
}

impl StopHandle {
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.inner.unblock();
    }
}

/// Work for the engine thread: a request whose body has been read and checked.
enum Job {
    OpenAi(Request, ChatRequest),
    App(Request, ChatRequest),
    Messages(Request, MessagesRequest),
    /// `POST /api/typing`: the request (`None` when the body had no usable conversation) and the
    /// typing epoch it was queued in (see [`AppState::typing_epoch`]).
    Typing(Request, Option<ChatRequest>, u64),
}

/// What the acceptor threads work with: the socket, the status the routes answer and the queue
/// to the engine thread. Cheap to clone.
#[derive(Clone)]
struct Front {
    inner: Arc<Server>,
    stopped: Arc<AtomicBool>,
    model_name: Arc<str>,
    app: Arc<AppState>,
    queue: mpsc::SyncSender<Job>,
    /// Bodies being read now (see [`MAX_BODY_READERS`]).
    readers: Arc<AtomicUsize>,
    /// Set by `serve` once the backend exists; answers `count_tokens`.
    counter: Arc<OnceLock<Counter>>,
    /// Quiet time after which a streamed answer sends a `ping` (milliseconds).
    ping_ms: Arc<AtomicU64>,
    /// Bound to a loopback address: requests must name a loopback `Host` (DNS rebinding).
    loopback: bool,
}

impl HttpServer {
    /// Binds `addr` (`host:port`); port 0 picks a free one.
    pub fn bind(addr: &str, model_name: &str) -> Result<Self> {
        let inner = Server::http(addr)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .with_context(|| format!("binding {addr}"))?;
        let loopback = inner
            .server_addr()
            .to_ip()
            .is_some_and(|a| a.ip().is_loopback());
        let (queue, jobs) = mpsc::sync_channel::<Job>(MAX_QUEUED_JOBS);
        Ok(Self {
            front: Front {
                inner: Arc::new(inner),
                stopped: Arc::new(AtomicBool::new(false)),
                model_name: model_name.into(),
                app: Arc::new(AppState::new()),
                queue,
                counter: Arc::new(OnceLock::new()),
                ping_ms: Arc::new(AtomicU64::new(
                    anthropic::PING_EVERY.as_millis().try_into().unwrap_or(5000),
                )),
                loopback,
                readers: Arc::new(AtomicUsize::new(0)),
            },
            jobs: Mutex::new(jobs),
            listening: AtomicBool::new(false),
        })
    }

    /// How long a streamed Anthropic answer may stay quiet before a keep-alive `ping` (5 s by
    /// default; a test shortens it).
    pub fn set_ping_interval(&self, every: Duration) {
        let ms = u64::try_from(every.as_millis()).unwrap_or(u64::MAX).max(1);
        self.front.ping_ms.store(ms, Ordering::Relaxed);
    }

    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.front.inner.server_addr().to_ip()
    }

    pub fn stop_handle(&self) -> StopHandle {
        StopHandle {
            inner: Arc::clone(&self.front.inner),
            stopped: Arc::clone(&self.front.stopped),
        }
    }

    /// What the app's status routes report (`GET /api/info`, ...); the caller fills in what only
    /// it knows (how long the model took to load, the context).
    pub fn app_state(&self) -> &AppState {
        &self.front.app
    }

    /// Starts the threads that take requests (once). The status routes answer from then on, so
    /// a server can say it is loading (`AppState::begin_loading`) while its model loads; jobs
    /// wait in the queue until [`HttpServer::serve`] runs them. `serve` calls it itself.
    pub fn listen(&self) {
        if self.listening.swap(true, Ordering::SeqCst) {
            return;
        }
        for _ in 0..ACCEPTORS {
            let front = self.front.clone();
            std::thread::spawn(move || front.accept());
        }
    }

    /// Runs the generation jobs on the calling thread until stopped, one at a time; a few
    /// threads take the requests meanwhile.
    pub fn serve(&self, backend: &mut impl Backend) {
        self.listen();
        if let Some(counter) = backend.counter() {
            let _ = self.front.counter.set(counter);
        }
        let jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let app = &self.front.app;
        while !self.front.stopped.load(Ordering::SeqCst) {
            match jobs.recv_timeout(TICK) {
                Ok(Job::OpenAi(request, chat)) => {
                    self.front.chat(request, &chat, backend);
                    app.job_done(backend.session_tokens());
                }
                Ok(Job::App(request, chat)) => {
                    app_api::chat(request, &chat, backend, app);
                    app.job_done(backend.session_tokens());
                }
                Ok(Job::Messages(request, messages)) => {
                    anthropic::messages(request, &messages, backend);
                    app.job_done(backend.session_tokens());
                }
                Ok(Job::Typing(request, chat, epoch)) => {
                    app_api::typing(request, chat.as_ref(), epoch, backend, app);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        // The acceptor threads hold the socket; let them go.
        self.front.stopped.store(true, Ordering::SeqCst);
    }
}

impl Front {
    fn accept(&self) {
        while !self.stopped.load(Ordering::SeqCst) {
            match self.inner.recv_timeout(TICK) {
                Ok(Some(request)) if *request.method() == Method::Post => {
                    if self.readers.fetch_add(1, Ordering::SeqCst) >= MAX_BODY_READERS {
                        self.readers.fetch_sub(1, Ordering::SeqCst);
                        respond_error(request, 503, "too many requests are being read");
                        continue;
                    }
                    let front = self.clone();
                    std::thread::spawn(move || {
                        // Released even if routing panics.
                        struct Slot(Arc<AtomicUsize>);
                        impl Drop for Slot {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        let _slot = Slot(Arc::clone(&front.readers));
                        front.route(request);
                    });
                }
                Ok(Some(request)) => self.route(request),
                Ok(None) => {}
                Err(_) => break,
            }
        }
    }

    /// Queues `job` for the engine thread; `false` (after answering the request) when the queue
    /// is full or the server is shutting down.
    fn submit(&self, job: Job) -> bool {
        let job = match self.queue.try_send(job) {
            Ok(()) => return true,
            Err(mpsc::TrySendError::Full(job)) => job,
            Err(mpsc::TrySendError::Disconnected(job)) => {
                drop(job); // the server is shutting down
                return false;
            }
        };
        const BUSY: &str = "too many requests are waiting for the model; retry later";
        match job {
            Job::OpenAi(request, _) => respond_error(request, 429, BUSY),
            Job::App(request, _) => respond_app_error(request, 429, BUSY),
            Job::Messages(request, _) => anthropic::respond_error(request, 529, BUSY),
            // A preload hint: nothing is lost by not doing it.
            Job::Typing(request, _, _) => {
                respond_json(request, 200, &json!({"ok": true, "preloaded_tokens": 0}));
            }
        }
        false
    }

    fn route(&self, mut request: Request) {
        let path = request.url().split('?').next().unwrap_or("").to_owned();
        let method = request.method().clone();
        if anthropic::logging() {
            eprintln!("[req] {method} {path}");
        }
        if let Err(why) = check_caller(&request, self.loopback) {
            respond_error(request, 403, why);
            return;
        }
        match (path.as_str(), &method) {
            ("/v1/models", Method::Get) => {
                // Both vocabularies in one: OpenAI's `object`/`owned_by`, Anthropic's `type`/
                // `display_name`/`created_at` and the paging fields.
                let body = json!({"object": "list", "data": [self.model_entry()],
                    "has_more": false, "first_id": &*self.model_name, "last_id": &*self.model_name});
                respond_json(request, 200, &body);
            }
            (p, Method::Get) if p.starts_with("/v1/models/") => {
                if p["/v1/models/".len()..] == *self.model_name {
                    respond_json(request, 200, &self.model_entry());
                } else {
                    anthropic::respond_error(request, 404, "model not found");
                }
            }
            ("/v1/messages", Method::Post) => self.messages(request),
            ("/v1/messages/count_tokens", Method::Post) => self.count_tokens(request),
            ("/v1/messages" | "/v1/messages/count_tokens", _) => {
                anthropic::respond_error(request, 405, "method not allowed")
            }
            ("/", Method::Get) => respond_chat_page(request),
            ("/health", Method::Get) => {
                let status = if self.app.loading() { 503 } else { 200 };
                respond_json(request, status, &self.app.health());
            }
            ("/api/info", Method::Get) => respond_json(request, 200, &self.app.info()),
            ("/api/progress", Method::Get) => respond_json(request, 200, &self.app.progress()),
            ("/api/stop", Method::Post) => {
                let _ = read_body(&mut request);
                self.app.request_stop();
                respond_json(request, 200, &json!({"ok": true}));
            }
            ("/api/typing", Method::Post) => {
                let body = read_body(&mut request).unwrap_or_default();
                // Nothing is prefilled while a generation runs (it owns the engine) or the model
                // loads: the engine is not touched.
                if self.app.busy() || self.app.loading() {
                    return respond_json(request, 200, &json!({"ok": true, "preloaded_tokens": 0}));
                }
                // Anything that is not a usable conversation is a no-op, not an error: the app
                // fires these while the user types.
                let chat = app_api::parse_chat_request(&body).ok();
                let epoch = self.app.begin_typing();
                self.submit(Job::Typing(request, chat, epoch));
            }
            ("/api/chat", Method::Post) => {
                let body = match read_body(&mut request) {
                    Ok(body) => body,
                    Err(BodyError::TooLarge) => {
                        return respond_app_error(request, 413, "the request body is too large")
                    }
                    Err(BodyError::Unreadable) => {
                        return respond_app_error(request, 400, "could not read the request body")
                    }
                };
                let chat = match app_api::parse_chat_request(&body) {
                    Ok(chat) => chat,
                    Err(e) => return respond_app_error(request, 400, &e.0),
                };
                if !self.app.claim() {
                    return respond_app_error(request, 409, "a generation is already running");
                }
                if !self.submit(Job::App(request, chat)) {
                    self.app.job_done(0);
                }
            }
            ("/v1/chat/completions", Method::Post) => {
                let body = match read_body(&mut request) {
                    Ok(body) => body,
                    Err(BodyError::TooLarge) => {
                        return respond_error(request, 413, "the request body is too large")
                    }
                    Err(BodyError::Unreadable) => {
                        return respond_error(request, 400, "could not read the request body")
                    }
                };
                match parse_chat_request(&body) {
                    Ok(chat) => {
                        self.app.enqueue();
                        if !self.submit(Job::OpenAi(request, chat)) {
                            self.app.job_done(0);
                        }
                    }
                    Err(e) => respond_error(request, 400, &e.0),
                }
            }
            ("/" | "/v1/models" | "/health", _) => {
                respond_error(request, 405, "method not allowed")
            }
            ("/v1/chat/completions", _) => respond_error(request, 405, "method not allowed"),
            ("/api/info" | "/api/progress" | "/api/stop" | "/api/typing" | "/api/chat", _) => {
                respond_app_error(request, 405, "method not allowed")
            }
            (p, _) if p.starts_with("/api/") => respond_app_error(request, 404, "not found"),
            _ => respond_error(request, 404, &format!("no route for {path}")),
        }
    }

    fn model_entry(&self) -> Value {
        json!({"id": &*self.model_name, "object": "model", "type": "model", "created": 0,
            "created_at": "1970-01-01T00:00:00Z", "display_name": &*self.model_name,
            "owned_by": "local"})
    }

    /// `POST /v1/messages`: validated here, answered by the engine thread.
    fn messages(&self, mut request: Request) {
        let body = match read_body(&mut request) {
            Ok(body) => body,
            Err(BodyError::TooLarge) => {
                return anthropic::respond_error(request, 413, "the request body is too large")
            }
            Err(BodyError::Unreadable) => {
                return anthropic::respond_error(request, 400, "could not read the request body")
            }
        };
        match anthropic::parse_request(&body, false) {
            Ok((mut messages, shape)) => {
                messages.ping_every = Duration::from_millis(self.ping_ms.load(Ordering::Relaxed));
                if anthropic::logging() {
                    eprintln!(
                        "[req]   model={} bytes={} stream={} max_tokens={} messages={} tools={} system_chars={}",
                        messages.model,
                        body.len(),
                        messages.chat.stream,
                        shape.max_tokens.unwrap_or(0),
                        shape.messages,
                        shape.tools,
                        shape.system_chars
                    );
                }
                self.app.enqueue();
                if !self.submit(Job::Messages(request, messages)) {
                    self.app.job_done(0);
                }
            }
            Err(e) => anthropic::respond_error(request, 400, &e.0),
        }
    }

    /// `POST /v1/messages/count_tokens`: tokenizer and template only, answered at once from the
    /// acceptor thread, never touching the engine (or waiting for a generation).
    fn count_tokens(&self, mut request: Request) {
        let body = match read_body(&mut request) {
            Ok(body) => body,
            Err(BodyError::TooLarge) => {
                return anthropic::respond_error(request, 413, "the request body is too large")
            }
            Err(BodyError::Unreadable) => {
                return anthropic::respond_error(request, 400, "could not read the request body")
            }
        };
        let (messages, _) = match anthropic::parse_request(&body, true) {
            Ok(parsed) => parsed,
            Err(e) => return anthropic::respond_error(request, 400, &e.0),
        };
        let Some(counter) = self.counter.get() else {
            return anthropic::respond_error(request, 503, "the model is still loading");
        };
        match counter(&messages.chat) {
            Ok(n) => respond_json(request, 200, &json!({"input_tokens": n})),
            Err(e) => match e.downcast_ref::<BadRequest>() {
                Some(bad) => anthropic::respond_error(request, 400, &bad.0),
                None => anthropic::respond_error(request, 500, &format!("{e:#}")),
            },
        }
    }

    fn chat(&self, request: Request, chat: &ChatRequest, backend: &mut impl Backend) {
        let id = format!("chatcmpl-{:x}", fresh_seed());
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let model = chat
            .model
            .clone()
            .unwrap_or_else(|| self.model_name.to_string());
        let meta = Meta { id, created, model };
        if chat.stream {
            stream_chat(request, chat, backend, &meta);
        } else {
            plain_chat(request, chat, backend, &meta);
        }
    }
}

enum BodyError {
    TooLarge,
    Unreadable,
}

/// The request body, at most [`MAX_BODY`] bytes.
fn read_body(request: &mut Request) -> std::result::Result<Vec<u8>, BodyError> {
    let mut body = Vec::new();
    request
        .as_reader()
        .take(MAX_BODY as u64 + 1)
        .read_to_end(&mut body)
        .map_err(|_| BodyError::Unreadable)?;
    if body.len() > MAX_BODY {
        return Err(BodyError::TooLarge);
    }
    Ok(body)
}

struct Meta {
    id: String,
    created: u64,
    model: String,
}

impl Meta {
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({
            "id": self.id, "object": "chat.completion.chunk", "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    }
}

fn call_id() -> String {
    format!("call_{:016x}", fresh_seed())
}

/// The finish reason of a chat completion: `tool_calls` when the model called a tool, `length`
/// when a call was cut or malformed (so that no client runs it), else the generation's own.
fn openai_finish(outcome: &Outcome, calls: usize, broken_call: bool) -> &'static str {
    if broken_call {
        "length"
    } else if calls > 0 {
        "tool_calls"
    } else {
        outcome.finish.as_str()
    }
}

fn usage(o: &Outcome) -> Value {
    json!({
        "prompt_tokens": o.prompt_tokens,
        "completion_tokens": o.completion_tokens,
        "total_tokens": o.prompt_tokens + o.completion_tokens,
    })
}

/// How often an answer that is not streamed sends a space to the client while it is generated.
const HEARTBEAT: Duration = Duration::from_secs(1);

/// The answer to a request that did not ask for a stream. Nothing tells the engine that such a
/// client went away unless something is written to it: so once the first token is out, the
/// response opens (200, chunked JSON) and a space goes out at most once per [`HEARTBEAT`]
/// (whitespace before a JSON value is valid JSON). A write that fails stops the generation,
/// as it does for a stream. An error before the first token keeps its own HTTP status; one
/// after it is reported in the body, under the status already sent.
pub(crate) struct HeldAnswer {
    pending: Option<Request>,
    open: Option<Sse>,
    last: Instant,
}

impl HeldAnswer {
    pub(crate) fn new(request: Request) -> Self {
        HeldAnswer {
            pending: Some(request),
            open: None,
            last: Instant::now(),
        }
    }

    /// Called for each delta; an error means the client has gone.
    pub(crate) fn heartbeat(&mut self) -> std::io::Result<()> {
        if let Some(request) = self.pending.take() {
            let mut out = request.into_writer();
            out.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                  Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )?;
            out.flush()?;
            self.open = Some(Sse { out });
            self.last = Instant::now();
        } else if self.last.elapsed() >= HEARTBEAT {
            if let Some(open) = self.open.as_mut() {
                open.chunk(b" ")?;
            }
            self.last = Instant::now();
        }
        Ok(())
    }

    /// Sends the body: as a whole response if nothing was sent yet, else as the last chunk.
    pub(crate) fn answer(mut self, status: u16, body: &Value) {
        match (self.pending.take(), self.open.as_mut()) {
            (Some(request), _) => respond_json(request, status, body),
            (None, Some(open)) => {
                // A client that left is not an error worth reporting.
                let _ = open
                    .chunk(body.to_string().as_bytes())
                    .and_then(|()| open.finish());
            }
            (None, None) => {}
        }
    }
}

fn plain_chat(request: Request, chat: &ChatRequest, backend: &mut impl Backend, meta: &Meta) {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls = Vec::new();
    let mut answer = HeldAnswer::new(request);
    let result = backend.complete(chat, &mut |d| {
        answer.heartbeat()?;
        match d.channel {
            Channel::Reasoning => reasoning.push_str(&d.text),
            Channel::Content => content.push_str(&d.text),
            Channel::ToolCall => {
                let (name, arguments) = anthropic::split_call(&d.text);
                calls.push(json!({"id": call_id(), "type": "function",
                                  "function": {"name": name, "arguments": arguments.to_string()}}));
            }
            // Only for a streamed request.
            Channel::ToolStart | Channel::ToolArgs | Channel::ToolEnd => {}
        }
        Ok(())
    });
    match result {
        Ok(outcome) => {
            let text = if content.is_empty() && !calls.is_empty() {
                Value::Null
            } else {
                Value::String(content)
            };
            let mut message = json!({"role": "assistant", "content": text});
            if !reasoning.is_empty() {
                message["reasoning_content"] = Value::String(reasoning);
            }
            let finish = openai_finish(&outcome, calls.len(), false);
            if !calls.is_empty() {
                message["tool_calls"] = Value::Array(calls);
            }
            let body = json!({
                "id": meta.id, "object": "chat.completion", "created": meta.created,
                "model": meta.model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage(&outcome),
            });
            answer.answer(200, &body);
        }
        Err(e) => {
            let (status, body) = failure_body(&e);
            answer.answer(status, &body);
        }
    }
}

/// Chunked-transfer writer for the event stream.
pub(crate) struct Sse {
    out: Box<dyn Write + Send>,
}

impl Sse {
    fn chunk(&mut self, data: &[u8]) -> std::io::Result<()> {
        write!(self.out, "{:x}\r\n", data.len())?;
        self.out.write_all(data)?;
        self.out.write_all(b"\r\n")?;
        self.out.flush()
    }

    pub(crate) fn event(&mut self, payload: &str) -> std::io::Result<()> {
        self.chunk(format!("data: {payload}\n\n").as_bytes())
    }

    /// An event with a name (`event: NAME`), as the Anthropic stream has them.
    pub(crate) fn named_event(&mut self, name: &str, payload: &str) -> std::io::Result<()> {
        self.chunk(format!("event: {name}\ndata: {payload}\n\n").as_bytes())
    }

    pub(crate) fn finish(&mut self) -> std::io::Result<()> {
        self.out.write_all(b"0\r\n\r\n")?;
        self.out.flush()
    }
}

pub(crate) fn open_sse(request: Request) -> std::io::Result<Sse> {
    let mut out = request.into_writer();
    out.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
          Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    )?;
    out.flush()?;
    Ok(Sse { out })
}

fn stream_chat(request: Request, chat: &ChatRequest, backend: &mut impl Backend, meta: &Meta) {
    // The stream opens with the first delta, so that a failure before any output (a prompt
    // that does not fit) can still be answered with a proper HTTP error.
    let mut pending = Some(request);
    let mut sse: Option<Sse> = None;
    // Tool calls so far, and whether one was cut or malformed.
    let (mut calls, mut broken_call) = (0usize, false);
    let result = backend.complete(chat, &mut |d| {
        if sse.is_none() {
            let request = pending.take().expect("the request is still unanswered");
            let mut opened = open_sse(request)?;
            opened.event(&meta.chunk(json!({"role": "assistant"}), None).to_string())?;
            sse = Some(opened);
        }
        let delta = match d.channel {
            Channel::Reasoning => json!({ "reasoning_content": d.text }),
            Channel::Content => json!({ "content": d.text }),
            // A call opens with its id and name; its arguments follow as pieces of JSON text.
            Channel::ToolStart => {
                calls += 1;
                json!({"tool_calls": [{"index": calls - 1, "id": call_id(), "type": "function",
                                       "function": {"name": d.text, "arguments": ""}}]})
            }
            Channel::ToolArgs if d.text.is_empty() || calls == 0 => return Ok(()),
            Channel::ToolArgs => {
                json!({"tool_calls": [{"index": calls - 1, "function": {"arguments": d.text}}]})
            }
            Channel::ToolEnd => {
                broken_call |= d.text != "ok";
                return Ok(());
            }
            // A whole call (not expected when the arguments are streamed): in one delta.
            Channel::ToolCall => {
                let (name, arguments) = anthropic::split_call(&d.text);
                calls += 1;
                json!({"tool_calls": [{"index": calls - 1, "id": call_id(), "type": "function",
                                       "function": {"name": name, "arguments": arguments.to_string()}}]})
            }
        };
        let payload = meta.chunk(delta, None).to_string();
        sse.as_mut().expect("opened above").event(&payload)?;
        Ok(())
    });
    let mut sse = match (sse, pending) {
        (Some(sse), _) => sse,
        (None, Some(request)) => match &result {
            Ok(_) => match open_sse(request).and_then(|mut s| {
                s.event(&meta.chunk(json!({"role": "assistant"}), None).to_string())?;
                Ok(s)
            }) {
                Ok(s) => s,
                Err(_) => return,
            },
            Err(e) => return respond_failure(request, e),
        },
        (None, None) => return,
    };
    let finish = |sse: &mut Sse| -> std::io::Result<()> {
        match &result {
            Ok(outcome) => {
                let finish = openai_finish(outcome, calls, broken_call);
                sse.event(&meta.chunk(json!({}), Some(finish)).to_string())?;
                if chat.include_usage {
                    let tail = json!({
                        "id": meta.id, "object": "chat.completion.chunk",
                        "created": meta.created, "model": meta.model,
                        "choices": [], "usage": usage(outcome),
                    });
                    sse.event(&tail.to_string())?;
                }
            }
            Err(e) => sse.event(&error_body(&format!("{e:#}"), "server_error").to_string())?,
        }
        sse.event("[DONE]")?;
        sse.finish()
    };
    // A client that left mid-stream is not an error worth reporting.
    let _ = finish(&mut sse);
}

fn error_body(message: &str, kind: &str) -> Value {
    json!({"error": {"message": message, "type": kind, "param": null, "code": null}})
}

fn json_header() -> Header {
    Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).expect("static header")
}

/// Whether `host` (a `Host` header value or the authority of an `Origin`) names this machine:
/// `localhost`, `127.0.0.1` or `[::1]`, with or without a port.
fn is_loopback_authority(host: &str) -> bool {
    let name = if let Some(rest) = host.strip_prefix('[') {
        // `[::1]` or `[::1]:8080`
        rest.split(']').next().unwrap_or("")
    } else {
        host.rsplit_once(':').map_or(host, |(name, port)| {
            if port.bytes().all(|b| b.is_ascii_digit()) {
                name
            } else {
                host
            }
        })
    };
    let name = name.to_ascii_lowercase();
    name == "localhost"
        || name == "::1"
        || name
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Refuses what a web page could send on the user's behalf. A browser adds `Origin` to every
/// cross-origin `POST` (forms and `fetch` alike, even without a preflight): a page from anywhere
/// but this machine is refused, which stops it from cancelling, queueing or probing
/// conversations. On a loopback socket the `Host` must also be a loopback name, so that a
/// rebound DNS name (`evil.example` resolving to 127.0.0.1) cannot read the answers. Native
/// clients (curl, SDKs, Claude Code) send no `Origin` and a loopback `Host`.
fn check_caller(request: &Request, loopback: bool) -> std::result::Result<(), &'static str> {
    let header = |name: &'static str| {
        request
            .headers()
            .iter()
            .find(|h| h.field.equiv(name))
            .map(|h| h.value.as_str().trim())
    };
    if let Some(origin) = header("Origin") {
        let authority = origin
            .strip_prefix("http://")
            .or_else(|| origin.strip_prefix("https://"))
            .unwrap_or("");
        if !is_loopback_authority(authority) {
            return Err("cross-origin requests are not accepted");
        }
    }
    if loopback && !header("Host").is_some_and(is_loopback_authority) {
        return Err("the Host header must name this machine (localhost, 127.0.0.1 or [::1])");
    }
    Ok(())
}

/// The chat page served at `/` (`web/chat.html`, compiled in): it calls `/v1/chat/completions`
/// from this same origin, so it passes [`check_caller`] without any CORS header.
const CHAT_PAGE: &str = include_str!("../web/chat.html");

/// `GET /`: the chat page, with a policy that lets it load nothing from elsewhere, talk only to
/// this server, and never be framed by another page.
fn respond_chat_page(request: Request) {
    let headers = [
        ("Content-Type", "text/html; charset=utf-8"),
        (
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; \
             connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        ),
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "no-referrer"),
        ("Cache-Control", "no-store"),
    ];
    let mut response = Response::from_string(CHAT_PAGE);
    for (name, value) in headers {
        response = response.with_header(
            Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("static header"),
        );
    }
    let _ = request.respond(response);
}

pub(crate) fn respond_json(request: Request, status: u16, body: &Value) {
    let response = Response::from_string(body.to_string())
        .with_status_code(status)
        .with_header(json_header());
    let _ = request.respond(response);
}

/// An error of the app's protocol: `{"error": "..."}`, the shape its client reads.
fn respond_app_error(request: Request, status: u16, message: &str) {
    respond_json(request, status, &json!({ "error": message }));
}

fn respond_error(request: Request, status: u16, message: &str) {
    let kind = if status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    respond_json(request, status, &error_body(message, kind));
}

fn respond_failure(request: Request, error: &anyhow::Error) {
    let (status, body) = failure_body(error);
    respond_json(request, status, &body);
}

/// The status and body that report a failed generation.
fn failure_body(error: &anyhow::Error) -> (u16, Value) {
    if let Some(bad) = error.downcast_ref::<BadRequest>() {
        (400, error_body(&bad.0, "invalid_request_error"))
    } else if error.is::<PromptTooLong>() {
        (400, error_body(&error.to_string(), "invalid_request_error"))
    } else {
        (500, error_body(&format!("{error:#}"), "server_error"))
    }
}

/// The checkpoint's tokenizer and chat template.
pub struct ChatCodec {
    pub tokenizer: crate::tokenizer::Tokenizer,
    pub template: crate::chat::ChatTemplate,
}

impl Vocab for ChatCodec {
    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids)
    }

    fn is_special(&self, id: u32) -> bool {
        self.tokenizer.is_special(id)
    }
}

impl TextCodec for ChatCodec {
    fn prompt(&self, messages: &[Message]) -> Result<Vec<u32>> {
        let text = self
            .template
            .render_messages(messages)
            .map_err(|e| BadRequest(format!("{e:#}")))?;
        self.tokenizer.encode(&text)
    }

    fn prompt_for(&self, request: &ChatRequest) -> Result<Vec<u32>> {
        if request.tools.is_none() && request.thinking.is_none() && request.effort.is_none() {
            return self.prompt(&request.messages);
        }
        let effort = request
            .effort
            .map(|e| json!(e))
            .or_else(|| request.thinking.map(crate::chat::reasoning_effort));
        let text = self
            .template
            .render(&request.messages, request.tools.as_ref(), effort.as_ref())
            .map_err(|e| BadRequest(format!("{e:#}")))?;
        self.tokenizer.encode(&text)
    }

    /// Everything before the last user message: the messages and the header before it are
    /// framed by special tokens, so they tokenize the same whatever the user types after.
    fn stable_prefix(&self, prompt: &[u32]) -> usize {
        let Some(user) = self.tokenizer.token_id("<|message_user|>") else {
            return 0;
        };
        prompt.iter().rposition(|&t| t == user).unwrap_or(0)
    }
}
