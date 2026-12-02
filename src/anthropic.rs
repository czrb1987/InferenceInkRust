//! The Anthropic Messages API, served next to the OpenAI routes so that Claude Code can run on
//! the engine (`ANTHROPIC_BASE_URL`).
//!
//! Routes: `POST /v1/messages` (plain JSON, or `stream: true` as the Anthropic event stream),
//! `POST /v1/messages/count_tokens`, `GET /v1/models[/id]` (see `server.rs`). Mapping onto
//! Inkling's chat template:
//!
//! * `system` (a string or text blocks) becomes one system message;
//! * a user message becomes user messages (runs of text blocks) and tool messages (`tool_result`
//!   blocks, in order, each named after the `tool_use` it answers by id); an assistant message
//!   becomes one assistant message with its text and its `tool_use` blocks as tool calls;
//!   `thinking` / `redacted_thinking` blocks of the history are dropped (the model's reasoning
//!   of an earlier turn is not part of its next prompt, which also keeps the prompt a
//!   continuation of the one before);
//! * `tools` (`name`, `description`, `input_schema`) become function declarations;
//! * thinking: absent or `disabled` is reasoning effort "none" and no thinking blocks in the
//!   answer; `enabled` / `adaptive` shows them, at the effort of `output_config.effort`
//!   (`low` 0.2, `medium` 0.7, `high` 0.9, `xhigh` / `max` 0.99), else of `budget_tokens`
//!   (below 4000: 0.2, below 16000: 0.7, else 0.9), else 0.9 (`enabled`) / 0.7 (`adaptive`);
//! * `tool_choice`: `auto` and `none` are honoured (`none` offers no tools); `any` and `tool`
//!   are accepted and NOT enforced (the model may still answer in text); the template has no
//!   way to force a call;
//! * images and documents are a 400 (this build has no vision);
//! * the model's tool call messages become `tool_use` blocks (several per turn are fine) with
//!   ids `toolu_...`; `stop_reason` is `tool_use` when there was one, `stop_sequence` for a stop
//!   string, `max_tokens` for the budget and for a loop (`FinishReason::Repetition`), else
//!   `end_turn`;
//! * `usage.input_tokens` is what was fed for this request, `cache_read_input_tokens` what the
//!   engine already held (the way Anthropic counts: their sum is the prompt).
//!
//! Unknown request fields and all `anthropic-*` / `x-api-key` headers are ignored. Client text
//! is defanged like on the other routes.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::Result;
use serde_json::{json, Map, Value};
use tiny_http::Request;

use crate::app_api::{defang, defang_value};
use crate::chat::{Message, ToolCall, ToolFunction};
use crate::generate::{Channel, Delta, FinishReason};
use crate::server::{
    bad, fresh_seed, number, open_sse, respond_json, Backend, BadRequest, ChatRequest, HeldAnswer,
    Outcome, PrefillProgress, Prefilled, PromptTooLong, Sink, Sse, MAX_STOP_STRINGS,
};

/// The signature every thinking block carries (Claude Code sends it back, nobody checks it).
pub const SIGNATURE: &str = "inkling-local";
/// A comment line that Claude Code puts first in the system prompt: a billing header whose hash
/// changes with the request. It is no instruction and would break the prompt prefix.
const BILLING_HEADER: &str = "x-anthropic-billing-header";
/// Keep-alive `ping` events during a long prefill at most this often.
pub const PING_EVERY: Duration = Duration::from_secs(5);

/// A parsed Messages request.
#[derive(Debug, Clone)]
pub struct MessagesRequest {
    pub chat: ChatRequest,
    /// The model name the client asked for, echoed back.
    pub model: String,
    /// Whether the answer carries thinking blocks.
    pub show_thinking: bool,
    /// How long a stream may stay quiet before a `ping` goes out ([`PING_EVERY`]; a test sets less).
    pub ping_every: Duration,
}

/// What the request log needs (never any text).
#[derive(Debug, Default)]
pub struct Shape {
    pub messages: usize,
    pub tools: usize,
    pub system_chars: usize,
    pub max_tokens: Option<u64>,
}

/// `INKLING_LOG_REQUESTS` set (to anything but empty or 0): one line per request on stderr with
/// method, path, model, sizes, and per answer what the engine did. Never bodies.
pub fn logging() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("INKLING_LOG_REQUESTS").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

// ---- the request ----

fn text_of(blocks: &[Value], what: &str) -> std::result::Result<String, BadRequest> {
    let mut parts = Vec::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let Some(text) = block.get("text").and_then(Value::as_str) else {
                    return bad(format!("{what}: a text block needs a string `text`"));
                };
                parts.push(text.to_owned());
            }
            Some("image") => return no_vision(),
            Some(other) => return bad(format!("{what}: unsupported content block `{other}`")),
            None => return bad(format!("{what}: a content block needs a `type`")),
        }
    }
    Ok(parts.join("\n\n"))
}

fn no_vision<T>() -> std::result::Result<T, BadRequest> {
    bad("no_vision: the loaded model cannot read images")
}

/// The system prompt: a string or text blocks; the billing header line is dropped.
fn parse_system(system: Option<&Value>) -> std::result::Result<Option<Message>, BadRequest> {
    let text = match system {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => text_of(blocks, "system")?,
        Some(_) => return bad("`system` must be a string or an array of text blocks"),
    };
    let kept: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim_start().starts_with(BILLING_HEADER))
        .collect();
    let text = kept.join("\n");
    let text = text.trim();
    Ok((!text.is_empty()).then(|| Message::new("system", &defang(text))))
}

/// The conversation: see the module comment.
pub fn parse_messages(raw: &[Value]) -> std::result::Result<Vec<Message>, BadRequest> {
    // The name of the tool each `tool_use` id belongs to, for naming the results.
    let mut names: HashMap<String, String> = HashMap::new();
    let mut out = Vec::with_capacity(raw.len());
    for (i, m) in raw.iter().enumerate() {
        let at = |what: &str| format!("messages[{i}]: {what}");
        let role = m.get("role").and_then(Value::as_str);
        let blocks: Vec<Value> = match m.get("content") {
            Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
            Some(Value::Array(blocks)) => blocks.clone(),
            _ => return bad(at("`content` must be a string or an array of blocks")),
        };
        match role {
            Some("user") => {
                let mut text: Vec<String> = Vec::new();
                let flush = |text: &mut Vec<String>, out: &mut Vec<Message>| {
                    if !text.is_empty() {
                        out.push(Message::new("user", &defang(&text.join("\n\n"))));
                        text.clear();
                    }
                };
                for block in &blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => match block.get("text").and_then(Value::as_str) {
                            Some(t) => text.push(t.to_owned()),
                            None => return bad(at("a text block needs a string `text`")),
                        },
                        Some("tool_result") => {
                            flush(&mut text, &mut out);
                            let mut content = match block.get("content") {
                                None | Some(Value::Null) => String::new(),
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Array(parts)) => text_of(parts, &at("tool_result"))?,
                                Some(_) => {
                                    return bad(at("a tool_result `content` must be text"));
                                }
                            };
                            if block.get("is_error").and_then(Value::as_bool) == Some(true)
                                && !content.starts_with("Error")
                            {
                                content.insert_str(0, "Error: ");
                            }
                            let mut message = Message::new("tool", &defang(&content));
                            message.name = block
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .and_then(|id| names.get(id))
                                .map(|n| defang(n).into_owned());
                            out.push(message);
                        }
                        Some("image") => return no_vision(),
                        Some(other) => {
                            return bad(at(&format!("unsupported content block `{other}`")))
                        }
                        None => return bad(at("a content block needs a `type`")),
                    }
                }
                flush(&mut text, &mut out);
            }
            Some("assistant") => {
                let mut text = String::new();
                let mut calls = Vec::new();
                for block in &blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => match block.get("text").and_then(Value::as_str) {
                            Some(t) => text.push_str(t),
                            None => return bad(at("a text block needs a string `text`")),
                        },
                        Some("thinking" | "redacted_thinking") => {}
                        Some("tool_use") => {
                            let Some(name) = block.get("name").and_then(Value::as_str) else {
                                return bad(at("a tool_use block needs a string `name`"));
                            };
                            let mut input = block.get("input").cloned().unwrap_or(json!({}));
                            if input.is_null() {
                                input = json!({});
                            }
                            defang_value(&mut input);
                            let Value::Object(arguments) = input else {
                                return bad(at(&format!(
                                    "the input of `{name}` must be an object"
                                )));
                            };
                            if let Some(id) = block.get("id").and_then(Value::as_str) {
                                names.insert(id.to_owned(), name.to_owned());
                            }
                            calls.push(ToolCall {
                                kind: "function".into(),
                                function: ToolFunction {
                                    name: defang(name).into_owned(),
                                    arguments,
                                },
                            });
                        }
                        Some(other) => {
                            return bad(at(&format!("unsupported assistant block `{other}`")))
                        }
                        None => return bad(at("a content block needs a `type`")),
                    }
                }
                // An assistant turn that was only thinking has nothing left to say.
                if text.is_empty() && calls.is_empty() {
                    continue;
                }
                let mut message = Message::new("assistant", &defang(&text));
                message.tool_calls = calls;
                out.push(message);
            }
            // Claude Code puts a system message into the conversation (the environment, after
            // the first user turn): it stays where it is.
            Some("system" | "developer") => {
                let text = text_of(&blocks, &at("system"))?;
                if !text.is_empty() {
                    out.push(Message::new("system", &defang(&text)));
                }
            }
            Some(other) => return bad(at(&format!("unsupported role `{other}`"))),
            None => return bad(at("no `role`")),
        }
    }
    Ok(out)
}

/// `tools` in the template's function format.
fn parse_tools(tools: Option<&Value>) -> std::result::Result<Option<Value>, BadRequest> {
    let Some(tools) = tools.filter(|t| !t.is_null()) else {
        return Ok(None);
    };
    let Some(list) = tools.as_array() else {
        return bad("`tools` must be an array");
    };
    let mut declared = Vec::with_capacity(list.len());
    for (i, tool) in list.iter().enumerate() {
        let Some(name) = tool.get("name").and_then(Value::as_str) else {
            return bad(format!("tools[{i}] has no string `name`"));
        };
        let mut function = Map::new();
        function.insert("name".into(), json!(name));
        if let Some(description) = tool.get("description").and_then(Value::as_str) {
            function.insert("description".into(), json!(description));
        }
        if let Some(schema) = tool.get("input_schema").filter(|s| s.is_object()) {
            function.insert("parameters".into(), schema.clone());
        }
        declared.push(json!({"type": "function", "function": function}));
    }
    if declared.is_empty() {
        return Ok(None);
    }
    let mut declared = Value::Array(declared);
    defang_value(&mut declared);
    Ok(Some(declared))
}

/// The reasoning effort a `thinking` / `output_config` pair asks for; `None` when thinking is off.
fn thinking_effort(root: &Value) -> std::result::Result<Option<f64>, BadRequest> {
    let adaptive;
    let budget = match root.get("thinking") {
        None | Some(Value::Null) => return Ok(None),
        Some(t) => match t.get("type").and_then(Value::as_str) {
            Some("disabled") => return Ok(None),
            Some("enabled") => {
                adaptive = false;
                t.get("budget_tokens").and_then(Value::as_u64)
            }
            Some("adaptive") => {
                adaptive = true;
                None
            }
            _ => return bad("`thinking.type` must be `enabled`, `disabled` or `adaptive`"),
        },
    };
    let effort = match root
        .pointer("/output_config/effort")
        .and_then(Value::as_str)
    {
        Some("low") => 0.2,
        Some("medium") => 0.7,
        Some("high") => 0.9,
        Some("xhigh" | "max") => 0.99,
        Some(other) => return bad(format!("unknown `output_config.effort` `{other}`")),
        None => match budget {
            Some(b) if b < 4000 => 0.2,
            Some(b) if b < 16000 => 0.7,
            Some(_) => 0.9,
            None if adaptive => 0.7,
            None => 0.9,
        },
    };
    Ok(Some(effort))
}

/// Validates a Messages body (`count`: for `count_tokens`, where `max_tokens` is not needed and
/// the last message may be anyone's).
pub fn parse_request(
    body: &[u8],
    count: bool,
) -> std::result::Result<(MessagesRequest, Shape), BadRequest> {
    let Ok(root) = serde_json::from_slice::<Value>(body) else {
        return bad("the request body is not valid JSON");
    };
    if !root.is_object() {
        return bad("the request body must be a JSON object");
    }
    let Some(raw) = root.get("messages").and_then(Value::as_array) else {
        return bad("messages: Field required");
    };
    if raw.is_empty() {
        return bad("messages: at least one message is required");
    }
    let mut shape = Shape {
        messages: raw.len(),
        ..Shape::default()
    };
    let mut messages = parse_messages(raw)?;
    if let Some(system) = parse_system(root.get("system"))? {
        shape.system_chars = system.content.len();
        messages.insert(0, system);
    }
    if !count && messages.last().is_none_or(|m| m.role == "assistant") {
        return bad(
            "the last message must come from the user (assistant prefill is not supported)",
        );
    }
    let max_tokens = match root.get("max_tokens") {
        None | Some(Value::Null) if count => 1,
        None | Some(Value::Null) => return bad("max_tokens: Field required"),
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 => n,
            _ => return bad("max_tokens: must be a positive integer"),
        },
    };
    shape.max_tokens = Some(max_tokens);
    let stop = match root.get("stop_sequences") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(list)) => {
            if list.len() > MAX_STOP_STRINGS {
                return bad(format!(
                    "stop_sequences: at most {MAX_STOP_STRINGS} are supported"
                ));
            }
            let mut out = Vec::new();
            for v in list {
                match v.as_str() {
                    Some(s) => out.push(s.to_owned()),
                    None => return bad("stop_sequences: must be an array of strings"),
                }
            }
            out
        }
        Some(_) => return bad("stop_sequences: must be an array of strings"),
    };
    let stream = match root.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return bad("stream: must be a boolean"),
    };
    let mut tools = parse_tools(root.get("tools"))?;
    match root.pointer("/tool_choice/type").and_then(Value::as_str) {
        None | Some("auto" | "any" | "tool") => {}
        Some("none") => tools = None,
        Some(other) => return bad(format!("tool_choice: unknown type `{other}`")),
    }
    shape.tools = tools.as_ref().and_then(Value::as_array).map_or(0, Vec::len);
    let effort = thinking_effort(&root)?;
    let temperature = number(&root, "temperature", (0.0, 2.0))?.unwrap_or(1.0) as f32;
    let top_p = number(&root, "top_p", (0.0, 1.0))?.unwrap_or(1.0) as f32;
    let model = root
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("inkling")
        .to_owned();
    let chat = ChatRequest {
        messages,
        max_tokens: usize::try_from(max_tokens).unwrap_or(usize::MAX),
        temperature,
        top_p,
        seed: fresh_seed(),
        stop,
        stream,
        include_usage: false,
        model: Some(model.clone()),
        tools,
        thinking: Some(effort.is_some()),
        effort,
        // A text message may be followed by a tool call message.
        stop_after_text: false,
        any_lane: true,
        stream_tool_args: stream,
    };
    Ok((
        MessagesRequest {
            chat,
            model,
            show_thinking: effort.is_some(),
            ping_every: PING_EVERY,
        },
        shape,
    ))
}

// ---- answers ----

fn message_id() -> String {
    format!("msg_{:016x}{:08x}", fresh_seed(), next_counter())
}

fn tool_id() -> String {
    format!("toolu_{:016x}{:08x}", fresh_seed(), next_counter())
}

fn next_counter() -> u32 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    COUNTER.fetch_add(1, Ordering::Relaxed) as u32
}

/// `{"name":NAME,"arguments":{...}}` (the text of a [`Channel::ToolCall`] delta) as a name and
/// an arguments object.
pub(crate) fn split_call(text: &str) -> (String, Value) {
    let call: Value = serde_json::from_str(text).unwrap_or(Value::Null);
    let name = call
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let arguments = call
        .get("arguments")
        .cloned()
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    (name, arguments)
}

fn stop_reason(outcome: &Outcome, request: &ChatRequest, tool_used: bool) -> (&'static str, Value) {
    if tool_used {
        return ("tool_use", Value::Null);
    }
    if let Some(stop) = outcome.stop_index.and_then(|i| request.stop.get(i)) {
        return ("stop_sequence", json!(stop));
    }
    match outcome.finish {
        FinishReason::Length | FinishReason::Repetition => ("max_tokens", Value::Null),
        FinishReason::Stop => ("end_turn", Value::Null),
    }
}

fn usage(prompt_tokens: usize, reused: usize, output: usize) -> Value {
    json!({
        "input_tokens": prompt_tokens - reused,
        "output_tokens": output,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": reused,
    })
}

fn error_json(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// An error in Anthropic's shape with `status`.
pub fn respond_error(request: Request, status: u16, message: &str) {
    respond_json(request, status, &error_json(error_kind(status), message));
}

fn error_kind(status: u16) -> &'static str {
    match status {
        404 => "not_found_error",
        413 => "request_too_large",
        s if s >= 500 => "api_error",
        _ => "invalid_request_error",
    }
}

/// What a failed generation is to the client. A prompt that does not fit is worded the way
/// Claude Code recognizes (and reacts to by compacting).
fn failure(error: &anyhow::Error) -> (u16, String) {
    if let Some(long) = error.downcast_ref::<PromptTooLong>() {
        (
            400,
            format!(
                "prompt is too long: {} tokens > {} maximum",
                long.prompt_tokens, long.context
            ),
        )
    } else if let Some(bad) = error.downcast_ref::<BadRequest>() {
        (400, bad.0.clone())
    } else {
        (500, format!("{error:#}"))
    }
}

/// Timings of one answer, for the request log: `prefill` until the prompt was processed and the
/// first token known, `first` until the first piece of the answer was written.
#[derive(Default, Clone, Copy)]
struct Timings {
    prefill: Option<Duration>,
    first: Option<Duration>,
    total: Duration,
}

fn log_done(id: &str, outcome: &Outcome, timings: Timings, reason: &str) {
    if logging() {
        let ms = |t: Option<Duration>| t.map_or(-1, |t| t.as_millis() as i64);
        eprintln!(
            "[done] {id} prompt={} reused={} out={} stop_reason={reason} prefill_ms={} first_ms={} total_ms={}",
            outcome.prompt_tokens,
            outcome.reused_tokens,
            outcome.completion_tokens,
            ms(timings.prefill),
            ms(timings.first),
            timings.total.as_millis()
        );
    }
}

/// Answers a Messages request on the engine thread.
pub fn messages(request: Request, req: &MessagesRequest, backend: &mut impl Backend) {
    if req.chat.stream {
        stream(request, req, backend);
    } else {
        plain(request, req, backend);
    }
}

fn plain(request: Request, req: &MessagesRequest, backend: &mut impl Backend) {
    let started = Instant::now();
    let id = message_id();
    let mut blocks: Vec<Value> = Vec::new();
    let mut tool_used = false;
    let mut first = None;
    let mut answer = HeldAnswer::new(request);
    let result = backend.complete(&req.chat, &mut |d: &Delta| {
        answer.heartbeat()?;
        first.get_or_insert_with(|| started.elapsed());
        match d.channel {
            Channel::Reasoning if req.show_thinking => {
                if let Some(last) = blocks
                    .last_mut()
                    .filter(|b| b["type"] == "thinking")
                    .and_then(|b| b.get_mut("thinking"))
                {
                    let mut text = last.as_str().unwrap_or_default().to_owned();
                    text.push_str(&d.text);
                    *last = Value::String(text);
                } else {
                    blocks.push(
                        json!({"type": "thinking", "thinking": d.text, "signature": SIGNATURE}),
                    );
                }
            }
            Channel::Reasoning => {}
            Channel::Content => {
                if let Some(last) = blocks
                    .last_mut()
                    .filter(|b| b["type"] == "text")
                    .and_then(|b| b.get_mut("text"))
                {
                    let mut text = last.as_str().unwrap_or_default().to_owned();
                    text.push_str(&d.text);
                    *last = Value::String(text);
                } else {
                    blocks.push(json!({"type": "text", "text": d.text}));
                }
            }
            Channel::ToolCall => {
                let (name, input) = split_call(&d.text);
                tool_used = true;
                blocks.push(
                    json!({"type": "tool_use", "id": tool_id(), "name": name, "input": input}),
                );
            }
            // Only for a streamed request.
            Channel::ToolStart | Channel::ToolArgs | Channel::ToolEnd => {}
        }
        Ok(())
    });
    match result {
        Ok(outcome) => {
            if !blocks.iter().any(|b| b["type"] != "thinking") {
                blocks.push(json!({"type": "text", "text": ""}));
            }
            let (reason, sequence) = stop_reason(&outcome, &req.chat, tool_used);
            let timings = Timings {
                first,
                total: started.elapsed(),
                ..Timings::default()
            };
            log_done(&id, &outcome, timings, reason);
            let body = json!({
                "id": id, "type": "message", "role": "assistant", "model": req.model,
                "content": blocks, "stop_reason": reason, "stop_sequence": sequence,
                "usage": usage(outcome.prompt_tokens, outcome.reused_tokens, outcome.completion_tokens),
            });
            answer.answer(200, &body);
        }
        Err(e) => {
            let (status, message) = failure(&e);
            answer.answer(status, &error_json(error_kind(status), &message));
        }
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Open {
    Nothing,
    Text,
    Thinking,
    Tool,
}

/// Writes the Anthropic event stream. It opens with the first thing the engine reports (the
/// start of the prefill), so that an error before that (a prompt that does not fit) is still an
/// HTTP error; keep-alive `ping`s go out during a long prefill.
struct StreamSink<'a> {
    pending: Option<Request>,
    sse: Option<Sse>,
    request: &'a MessagesRequest,
    id: String,
    started: Instant,
    last_write: Instant,
    first_token: Option<Instant>,
    prefill: Option<Duration>,
    open: Open,
    index: usize,
    any_block: bool,
    tool_used: bool,
    /// A streamed tool call was cut by the end of the generation.
    cut: bool,
}

impl<'a> StreamSink<'a> {
    fn new(request: Request, req: &'a MessagesRequest) -> Self {
        let now = Instant::now();
        Self {
            pending: Some(request),
            sse: None,
            request: req,
            id: message_id(),
            started: now,
            last_write: now,
            first_token: None,
            prefill: None,
            open: Open::Nothing,
            index: 0,
            any_block: false,
            tool_used: false,
            cut: false,
        }
    }

    fn event(&mut self, name: &str, data: &Value) -> Result<()> {
        let sse = self.sse.as_mut().expect("the stream is open");
        sse.named_event(name, &data.to_string())?;
        self.last_write = Instant::now();
        Ok(())
    }

    /// Opens the stream with `message_start` (once).
    fn ensure_open(&mut self, prompt_tokens: usize, reused: usize) -> Result<()> {
        let Some(request) = self.pending.take() else {
            return Ok(());
        };
        self.sse = Some(open_sse(request)?);
        let start = json!({"type": "message_start", "message": {
            "id": self.id, "type": "message", "role": "assistant", "model": self.request.model,
            "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": usage(prompt_tokens, reused, 0),
        }});
        self.event("message_start", &start)
    }

    fn close_block(&mut self) -> Result<()> {
        if self.open == Open::Nothing {
            return Ok(());
        }
        if self.open == Open::Thinking {
            let delta = json!({"type": "content_block_delta", "index": self.index,
                "delta": {"type": "signature_delta", "signature": SIGNATURE}});
            self.event("content_block_delta", &delta)?;
        }
        let stop = json!({"type": "content_block_stop", "index": self.index});
        self.event("content_block_stop", &stop)?;
        self.index += 1;
        self.open = Open::Nothing;
        Ok(())
    }

    fn open_block(&mut self, kind: Open, block: Value) -> Result<()> {
        self.close_block()?;
        let start =
            json!({"type": "content_block_start", "index": self.index, "content_block": block});
        self.event("content_block_start", &start)?;
        self.open = kind;
        self.any_block = true;
        Ok(())
    }

    fn text_delta(&mut self, kind: Open, delta: Value) -> Result<()> {
        let event = json!({"type": "content_block_delta", "index": self.index, "delta": delta});
        debug_assert!(self.open == kind);
        self.event("content_block_delta", &event)
    }

    fn finish(&mut self, outcome: &Outcome) -> Result<()> {
        self.ensure_open(outcome.prompt_tokens, outcome.reused_tokens)?;
        if !self.any_block {
            self.open_block(Open::Text, json!({"type": "text", "text": ""}))?;
        }
        self.close_block()?;
        let (reason, sequence) = if self.cut {
            ("max_tokens", Value::Null)
        } else {
            stop_reason(outcome, &self.request.chat, self.tool_used)
        };
        let timings = Timings {
            prefill: self.prefill,
            first: self.first_token.map(|t| t.duration_since(self.started)),
            total: self.started.elapsed(),
        };
        log_done(&self.id, outcome, timings, reason);
        let delta = json!({"type": "message_delta",
            "delta": {"stop_reason": reason, "stop_sequence": sequence},
            "usage": usage(outcome.prompt_tokens, outcome.reused_tokens, outcome.completion_tokens)});
        self.event("message_delta", &delta)?;
        self.event("message_stop", &json!({"type": "message_stop"}))?;
        self.sse.as_mut().expect("open").finish()?;
        Ok(())
    }
}

impl Sink for StreamSink<'_> {
    fn progress(&mut self, progress: &PrefillProgress) -> Result<()> {
        self.ensure_open(progress.prompt_tokens, progress.reused_tokens)?;
        if self.last_write.elapsed() >= self.request.ping_every {
            self.event("ping", &json!({"type": "ping"}))?;
        }
        Ok(())
    }

    fn prefilled(&mut self, prefilled: &Prefilled) {
        self.prefill = Some(self.started.elapsed());
        // The first delta follows; a failure to open here shows up there.
        let _ = self.ensure_open(prefilled.prompt_tokens, prefilled.reused_tokens);
    }

    /// Claude Code drops a stream that stays silent for minutes, and a file written through a
    /// tool call is thousands of tokens that go out only when the call is complete.
    fn idle(&mut self, _tokens: usize) -> Result<()> {
        if self.sse.is_some() && self.last_write.elapsed() >= self.request.ping_every {
            self.event("ping", &json!({"type": "ping"}))?;
        }
        Ok(())
    }

    fn delta(&mut self, delta: &Delta, _tokens: usize) -> Result<()> {
        self.first_token.get_or_insert_with(Instant::now);
        match delta.channel {
            Channel::Reasoning => {
                if !self.request.show_thinking {
                    return Ok(());
                }
                if self.open != Open::Thinking {
                    self.open_block(
                        Open::Thinking,
                        json!({"type": "thinking", "thinking": "", "signature": ""}),
                    )?;
                }
                self.text_delta(
                    Open::Thinking,
                    json!({"type": "thinking_delta", "thinking": delta.text}),
                )
            }
            Channel::Content => {
                if self.open != Open::Text {
                    self.open_block(Open::Text, json!({"type": "text", "text": ""}))?;
                }
                self.text_delta(
                    Open::Text,
                    json!({"type": "text_delta", "text": delta.text}),
                )
            }
            Channel::ToolCall => {
                let (name, input) = split_call(&delta.text);
                self.tool_used = true;
                self.open_block(
                    Open::Tool,
                    json!({"type": "tool_use", "id": tool_id(), "name": name, "input": {}}),
                )?;
                self.text_delta(
                    Open::Tool,
                    json!({"type": "input_json_delta", "partial_json": input.to_string()}),
                )?;
                self.close_block()
            }
            Channel::ToolStart => {
                self.tool_used = true;
                self.open_block(
                    Open::Tool,
                    json!({"type": "tool_use", "id": tool_id(), "name": delta.text, "input": {}}),
                )
            }
            Channel::ToolArgs => {
                if self.open != Open::Tool {
                    return Ok(());
                }
                self.text_delta(
                    Open::Tool,
                    json!({"type": "input_json_delta", "partial_json": delta.text}),
                )
            }
            Channel::ToolEnd => {
                // Closed as it stands: a cut call is never completed, and the answer says the
                // generation was cut, so that no client runs it. A malformed call (the model
                // ended it, but its arguments are not valid JSON) is treated the same way: with
                // stop reason `tool_use` a client would parse invalid JSON or run the tool
                // with garbage input.
                if delta.text == "cut" || delta.text == "malformed" {
                    self.cut = true;
                }
                self.close_block()
            }
        }
    }
}

fn stream(request: Request, req: &MessagesRequest, backend: &mut impl Backend) {
    let mut sink = StreamSink::new(request, req);
    let result = backend.run(&req.chat, &mut sink);
    match result {
        Ok(outcome) => {
            // A client that went away mid-stream is not worth reporting: the writes just fail.
            let _ = sink.finish(&outcome);
        }
        Err(e) => {
            let (status, message) = failure(&e);
            if let Some(request) = sink.pending.take() {
                respond_error(request, status, &message);
            } else if sink.sse.is_some() {
                let kind = if status >= 500 {
                    "api_error"
                } else {
                    "invalid_request_error"
                };
                let _ = sink.event("error", &error_json(kind, &message));
                let _ = sink.sse.as_mut().map(Sse::finish);
            }
        }
    }
}
