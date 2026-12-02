//! The HTTP server over a scripted engine: real sockets on loopback, no GPU.

mod common;

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;

use common::*;
use inkling::generate::{Step, TokenEngine};
use inkling::server::{on_eof, HttpServer, LocalBackend, StopHandle, TextCodec};
use serde_json::{json, Value};

struct Running {
    addr: SocketAddr,
    stop: StopHandle,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.stop.stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn start_with(script: Vec<u32>, context: usize) -> Running {
    let server = HttpServer::bind("127.0.0.1:0", "fake-model").expect("bind");
    let addr = server.local_addr().expect("address");
    let stop = server.stop_handle();
    let mut engine = ScriptedEngine::new(script);
    engine.context = context;
    let thread = std::thread::spawn(move || {
        let mut backend = LocalBackend::new(engine, ByteCodec, MARKERS, vec![EOS]);
        server.serve(&mut backend);
    });
    Running {
        addr,
        stop,
        thread: Some(thread),
    }
}

fn start() -> Running {
    start_with(reply("thinking...", "The answer is 42."), 4096)
}

struct Reply {
    status: u16,
    headers: String,
    body: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8(self.body.clone()).unwrap()
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).expect("a JSON body")
    }
}

fn dechunk(mut raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let eol = raw
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("chunk size line");
        let size = usize::from_str_radix(std::str::from_utf8(&raw[..eol]).unwrap().trim(), 16)
            .expect("hex chunk size");
        raw = &raw[eol + 2..];
        if size == 0 {
            return out;
        }
        out.extend_from_slice(&raw[..size]);
        assert_eq!(&raw[size..size + 2], b"\r\n", "chunk must end with CRLF");
        raw = &raw[size + 2..];
    }
}

fn request(addr: SocketAddr, method: &str, path: &str, body: &[u8]) -> Reply {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(20)))
        .unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .unwrap();
    s.write_all(body).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("header end")
        + 4;
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let chunked = head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body = if chunked {
        dechunk(&raw[split..])
    } else {
        raw[split..].to_vec()
    };
    Reply {
        status,
        headers: head,
        body,
    }
}

fn chat(addr: SocketAddr, body: Value) -> Reply {
    request(
        addr,
        "POST",
        "/v1/chat/completions",
        body.to_string().as_bytes(),
    )
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn assert_openai_error(r: &Reply, status: u16) {
    assert_eq!(r.status, status, "{}", r.text());
    let body = r.json();
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{body}"
    );
    assert!(body["error"]["type"].as_str().is_some(), "{body}");
}

#[test]
fn lists_the_model() {
    let s = start();
    let r = request(s.addr, "GET", "/v1/models", b"");
    assert_eq!(r.status, 200);
    let body = r.json();
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"][0]["id"], "fake-model");
}

#[test]
fn answers_with_content_reasoning_and_usage() {
    let s = start();
    let r = chat(s.addr, json!({"messages": user("hi"), "temperature": 0}));
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.headers.to_ascii_lowercase().contains("application/json"));
    let body = r.json();
    assert_eq!(body["object"], "chat.completion");
    let choice = &body["choices"][0];
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["message"]["content"], "The answer is 42.");
    assert_eq!(choice["message"]["reasoning_content"], "thinking...");
    assert_eq!(choice["finish_reason"], "stop");
    // "user:hi\n" is the fake codec's prompt.
    assert_eq!(body["usage"]["prompt_tokens"], 8);
    let completion = reply("thinking...", "The answer is 42.").len() - 1;
    assert_eq!(body["usage"]["completion_tokens"], completion);
    assert_eq!(body["usage"]["total_tokens"], 8 + completion);
}

#[test]
fn stop_strings_and_max_tokens_are_honoured() {
    let s = start();
    let r = chat(s.addr, json!({"messages": user("hi"), "stop": ["is "]}));
    let body = r.json();
    assert_eq!(body["choices"][0]["message"]["content"], "The answer ");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");

    let r = chat(s.addr, json!({"messages": user("hi"), "max_tokens": 4}));
    let body = r.json();
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 4);
}

#[test]
fn sampling_parameters_are_accepted() {
    let s = start();
    let r = chat(
        s.addr,
        json!({"messages": user("hi"), "temperature": 0.8, "top_p": 0.9, "seed": 5,
               "stop": "zzz", "model": "whatever", "n": 1, "unknown_field": [1]}),
    );
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["model"], "whatever");
}

#[test]
fn system_and_assistant_turns_and_content_parts_are_accepted() {
    let s = start();
    let r = chat(
        s.addr,
        json!({"messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": "hello", "reasoning_content": "greet"},
            {"role": "user", "content": "again"}]}),
    );
    assert_eq!(r.status, 200, "{}", r.text());
    // system:be brief\n user:hi\n assistant:hello\n user:again\n
    assert_eq!(r.json()["usage"]["prompt_tokens"], 16 + 8 + 16 + 11);
}

#[test]
fn streams_server_sent_events_and_ends_with_done() {
    let s = start();
    let r = chat(
        s.addr,
        json!({"messages": user("hi"), "stream": true, "stream_options": {"include_usage": true}}),
    );
    assert_eq!(r.status, 200);
    let head = r.headers.to_ascii_lowercase();
    assert!(head.contains("content-type: text/event-stream"), "{head}");
    assert!(head.contains("transfer-encoding: chunked"));
    let text = r.text();
    assert!(text.ends_with("data: [DONE]\n\n"), "{text:?}");
    let events: Vec<&str> = text.split("\n\n").filter(|e| !e.is_empty()).collect();
    assert!(events.iter().all(|e| e.starts_with("data: ")), "{text:?}");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(&e["data: ".len()..]).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let (mut content, mut reasoning) = (String::new(), String::new());
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk");
        if let Some(t) = c["choices"][0]["delta"]["content"].as_str() {
            content.push_str(t);
        }
        if let Some(t) = c["choices"][0]["delta"]["reasoning_content"].as_str() {
            reasoning.push_str(t);
        }
    }
    assert_eq!(content, "The answer is 42.");
    assert_eq!(reasoning, "thinking...");
    let finish = chunks
        .iter()
        .find(|c| !c["choices"][0]["finish_reason"].is_null())
        .unwrap();
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["prompt_tokens"], 8);
}

#[test]
fn a_stream_without_usage_option_has_no_usage_chunk() {
    let s = start();
    let r = chat(
        s.addr,
        json!({"messages": user("hi"), "stream": true, "max_tokens": 8}),
    );
    let text = r.text();
    assert!(!text.contains("\"usage\""), "{text}");
    assert!(text.contains("\"finish_reason\":\"length\""), "{text}");
}

#[test]
fn bad_input_gets_an_openai_style_4xx() {
    let s = start();
    let post = |body: &[u8]| request(s.addr, "POST", "/v1/chat/completions", body);
    assert_openai_error(&post(b"{not json"), 400);
    assert_openai_error(&post(b""), 400);
    assert_openai_error(&post(&[0xff, 0xfe, 0x00]), 400);
    assert_openai_error(&post(b"[1,2]"), 400);
    assert_openai_error(&post(b"{}"), 400);
    assert_openai_error(&post(br#"{"messages": []}"#), 400);
    assert_openai_error(
        &post(br#"{"messages": [{"role": "wizard", "content": "x"}]}"#),
        400,
    );
    assert_openai_error(&post(br#"{"messages": [{"role": "user"}]}"#), 400);
    assert_openai_error(
        &post(br#"{"messages": [{"role": "user", "content": 5}]}"#),
        400,
    );
    assert_openai_error(
        &post(br#"{"messages": [{"role": "assistant", "content": "x"}]}"#),
        400,
    );
    for field in [
        r#""max_tokens": 0"#,
        r#""max_tokens": "ten""#,
        r#""temperature": -1"#,
        r#""temperature": 9"#,
        r#""top_p": 2"#,
        r#""stop": 5"#,
        r#""stop": [1]"#,
        r#""stream": "yes""#,
        r#""n": 2"#,
        r#""seed": "a""#,
    ] {
        let body = format!(r#"{{"messages": [{{"role": "user", "content": "x"}}], {field}}}"#);
        assert_openai_error(&post(body.as_bytes()), 400);
    }
    // The server is still alive after all of that.
    assert_eq!(chat(s.addr, json!({"messages": user("hi")})).status, 200);
}

#[test]
fn unknown_routes_and_methods() {
    let s = start();
    assert_openai_error(&request(s.addr, "GET", "/nope", b""), 404);
    assert_openai_error(&request(s.addr, "POST", "/v1/models", b"{}"), 405);
    assert_openai_error(&request(s.addr, "GET", "/v1/chat/completions", b""), 405);
    assert_openai_error(&request(s.addr, "DELETE", "/v1/models", b""), 405);
}

#[test]
fn an_oversized_body_is_refused() {
    let s = start();
    let big = vec![b' '; 9 << 20];
    let r = request(s.addr, "POST", "/v1/chat/completions", &big);
    assert_openai_error(&r, 413);
}

#[test]
fn a_prompt_that_does_not_fit_is_a_400_even_when_streaming() {
    let s = start_with(reply("", "x"), 6);
    let r = chat(s.addr, json!({"messages": user("this is far too long")}));
    assert_openai_error(&r, 400);
    let r = chat(
        s.addr,
        json!({"messages": user("this is far too long"), "stream": true}),
    );
    assert_openai_error(&r, 400);
}

#[test]
fn two_requests_in_a_row_start_from_a_clean_sequence() {
    let s = start();
    let a = chat(s.addr, json!({"messages": user("hi")})).json();
    let b = chat(s.addr, json!({"messages": user("hi")})).json();
    assert_eq!(a["choices"], b["choices"]);
    assert_eq!(a["usage"], b["usage"]);
    assert_ne!(a["id"], b["id"]);
}

#[test]
fn concurrent_requests_queue_and_all_complete() {
    let s = start();
    let addr = s.addr;
    let threads: Vec<_> = (0..4)
        .map(|i| {
            std::thread::spawn(move || {
                let stream = i % 2 == 0;
                (
                    stream,
                    chat(addr, json!({"messages": user("hi"), "stream": stream})),
                )
            })
        })
        .collect();
    for t in threads {
        let (stream, r) = t.join().unwrap();
        assert_eq!(r.status, 200);
        let text = r.text();
        if stream {
            assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
        } else {
            assert!(text.contains("The answer is 42."), "{text}");
        }
    }
}

/// A scripted engine that is slow and counts its decode steps.
struct CountingEngine {
    inner: ScriptedEngine,
    steps: Arc<AtomicUsize>,
}

impl TokenEngine for CountingEngine {
    fn reset(&mut self) -> anyhow::Result<()> {
        self.inner.reset()
    }

    fn feed(&mut self, token: u32) -> anyhow::Result<()> {
        self.inner.feed(token)
    }

    fn step(&mut self, token: u32, logits: bool) -> anyhow::Result<Step> {
        self.steps.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_micros(200));
        self.inner.step(token, logits)
    }

    fn context(&self) -> usize {
        self.inner.context()
    }
}

#[test]
fn closing_the_connection_stops_the_generation() {
    const LENGTH: usize = 20_000;
    let server = HttpServer::bind("127.0.0.1:0", "fake-model").expect("bind");
    let addr = server.local_addr().expect("address");
    let stop = server.stop_handle();
    let steps = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&steps);
    let thread = std::thread::spawn(move || {
        let mut script = vec![MESSAGE_MODEL, TEXT];
        script.extend(std::iter::repeat_n(u32::from(b'x'), LENGTH));
        script.extend([END_MESSAGE, EOS]);
        let mut backend = LocalBackend::new(
            CountingEngine {
                inner: ScriptedEngine::new(script),
                steps: counter,
            },
            ByteCodec,
            MARKERS,
            vec![EOS],
        );
        server.serve(&mut backend);
    });

    let body = json!({"messages": user("hi"), "stream": true, "max_tokens": 100_000});
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(20)))
        .unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.to_string().len()
    )
    .unwrap();
    let mut seen = Vec::new();
    let mut buf = [0u8; 1024];
    while String::from_utf8_lossy(&seen)
        .matches("\"content\":\"x\"")
        .count()
        < 4
    {
        let n = s.read(&mut buf).unwrap();
        assert!(n > 0, "the stream ended early");
        seen.extend_from_slice(&buf[..n]);
    }
    drop(s);

    // The server notices the closed socket on a later write and gives up.
    std::thread::sleep(std::time::Duration::from_millis(500));
    let at_close = steps.load(Ordering::SeqCst);
    std::thread::sleep(std::time::Duration::from_millis(500));
    assert_eq!(steps.load(Ordering::SeqCst), at_close, "still generating");
    assert!(at_close < LENGTH / 2, "ran {at_close} of {LENGTH} steps");
    stop.stop();
    let _ = TcpStream::connect(addr);
    thread.join().unwrap();
}

#[test]
fn on_eof_runs_the_callback_when_the_reader_ends() {
    let (tx, rx) = mpsc::channel();
    let handle = on_eof(std::io::Cursor::new(vec![7u8; 1000]), move || {
        tx.send(()).unwrap();
    });
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .expect("the callback ran");
    handle.join().unwrap();
}

#[test]
fn on_eof_waits_while_the_reader_is_open() {
    let (read, mut write) = std::io::pipe().unwrap();
    let (tx, rx) = mpsc::channel();
    let handle = on_eof(read, move || tx.send(()).unwrap());
    write.write_all(b"data").unwrap();
    assert!(rx
        .recv_timeout(std::time::Duration::from_millis(300))
        .is_err());
    drop(write);
    rx.recv_timeout(std::time::Duration::from_secs(5))
        .expect("the callback ran after the writer closed");
    handle.join().unwrap();
}

// ---- the reuse lifecycle: bookkeeping must match the engine ----

fn plain_request(content: &str) -> inkling::server::ChatRequest {
    let body = json!({"messages": user(content), "max_tokens": 4, "stream": false});
    inkling::server::parse_chat_request(body.to_string().as_bytes()).unwrap()
}

/// Reports every progress call and stops at the first one with `done >= stop_at`.
struct Probe {
    stop_at: usize,
    calls: Vec<(usize, usize)>,
}

impl inkling::server::Sink for Probe {
    fn progress(&mut self, p: &inkling::server::PrefillProgress) -> anyhow::Result<()> {
        self.calls.push((p.done_tokens, p.new_tokens));
        if p.done_tokens >= self.stop_at {
            return Err(inkling::server::Stopped.into());
        }
        Ok(())
    }

    fn delta(&mut self, _: &inkling::generate::Delta, _: usize) -> anyhow::Result<()> {
        Ok(())
    }
}

#[test]
fn progress_reaches_the_total() {
    use inkling::server::Backend;
    let mut backend = LocalBackend::new(
        ScriptedEngine::new(reply("", "ok")),
        ByteCodec,
        MARKERS,
        vec![EOS],
    );
    let mut probe = Probe {
        stop_at: usize::MAX,
        calls: Vec::new(),
    };
    backend
        .run(&plain_request(&"a".repeat(40)), &mut probe)
        .unwrap();
    let (done, total) = *probe.calls.last().unwrap();
    assert_eq!(done, total, "{:?}", probe.calls);
    assert_eq!(probe.calls[0].0, 0);
}

/// A stop pressed after the engine took its new restore point (here at the last progress call,
/// with the mark at 48 of a 53-token prompt) must not leave the backend believing in the old
/// one: the next request would rewind to the engine's mark and feed from the backend's.
#[test]
fn a_stop_after_the_new_mark_keeps_the_bookkeeping_true() {
    use inkling::server::Backend;
    let mut backend = LocalBackend::new(
        ScriptedEngine::new(reply("", "ok")),
        ByteCodec,
        MARKERS,
        vec![EOS],
    );
    // 40 tokens ("user:" + 34 + "\n"): the mark goes to 32.
    let first = "m".repeat(34);
    let mut probe = Probe {
        stop_at: usize::MAX,
        calls: Vec::new(),
    };
    backend.run(&plain_request(&first), &mut probe).unwrap();
    assert_eq!(backend.engine().marked_position(), Some(32));
    // 53 tokens that share the first 33 with the first prompt: reuse 32, new mark at 48; the
    // stop comes with the 20 of 21 tokens done (after the mark was taken).
    let second = format!("{}{}", &first[..28], "Q".repeat(19));
    let mut probe = Probe {
        stop_at: 20,
        calls: Vec::new(),
    };
    let outcome = backend.run(&plain_request(&second), &mut probe).unwrap();
    assert!(outcome.stopped);
    assert_eq!(backend.engine().marked_position(), Some(48));
    // The third request extends the second: whatever the backend reuses, the engine must end up
    // holding exactly its prompt.
    let third = format!("{second}and more text");
    let request = plain_request(&third);
    let mut probe = Probe {
        stop_at: usize::MAX,
        calls: Vec::new(),
    };
    backend.run(&request, &mut probe).unwrap();
    let prompt = ByteCodec.prompt(&request.messages).unwrap();
    assert_eq!(&backend.engine().fed[..prompt.len()], prompt.as_slice());
}

/// Like [`request`], with the `Host` and extra header lines given.
fn request_with(addr: SocketAddr, host: &str, extra: &str, path: &str, body: &[u8]) -> u16 {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(20)))
        .unwrap();
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: {host}\r\n{extra}Connection: close\r\n\
         Content-Type: text/plain\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .unwrap();
    s.write_all(body).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    String::from_utf8_lossy(&raw)
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn a_web_page_cannot_drive_the_server() {
    let s = start();
    let body = serde_json::to_vec(&json!({"messages": user("hi"), "max_tokens": 4})).unwrap();
    // A cross-origin POST, as any page could send without a preflight.
    let page = "Origin: https://evil.example\r\n";
    assert_eq!(
        request_with(s.addr, "localhost", page, "/v1/chat/completions", &body),
        403
    );
    assert_eq!(
        request_with(s.addr, "localhost", page, "/api/stop", b"{}"),
        403
    );
    // DNS rebinding: the page's own origin, but a Host that is not this machine.
    let rebound = "Origin: http://evil.example:8080\r\n";
    assert_eq!(
        request_with(
            s.addr,
            "evil.example:8080",
            rebound,
            "/v1/chat/completions",
            &body
        ),
        403
    );
    assert_eq!(
        request_with(
            s.addr,
            "evil.example:8080",
            "",
            "/v1/chat/completions",
            &body
        ),
        403
    );
    // Native clients and pages served from this machine are let through.
    for host in ["localhost", "127.0.0.1:8080", "[::1]:8080", "LOCALHOST"] {
        assert_eq!(
            request_with(s.addr, host, "", "/v1/chat/completions", &body),
            200,
            "{host}"
        );
    }
    let local = "Origin: http://localhost:3000\r\n";
    assert_eq!(
        request_with(s.addr, "localhost", local, "/v1/chat/completions", &body),
        200
    );
}

#[test]
fn serves_the_chat_page_at_the_root() {
    let s = start();
    let r = request(s.addr, "GET", "/", b"");
    assert_eq!(r.status, 200);
    let head = r.headers.to_ascii_lowercase();
    assert!(
        head.contains("content-type: text/html; charset=utf-8"),
        "{head}"
    );
    // It may talk only to this server, load nothing from elsewhere and not be framed.
    assert!(head.contains("connect-src 'self'"), "{head}");
    assert!(head.contains("default-src 'none'"), "{head}");
    assert!(head.contains("frame-ancestors 'none'"), "{head}");
    assert!(head.contains("x-content-type-options: nosniff"), "{head}");
    let page = r.text();
    assert!(page.starts_with("<!doctype html>"));
    assert!(page.contains("/v1/chat/completions"));
    // Without it the API default (1024 tokens) can end a turn inside the reasoning, with no answer.
    assert!(page.contains("max_tokens: 1 << 20"));
    // No external resource of any kind.
    assert!(!page.contains("http://") && !page.contains("https://"));
    // The page is GET only, and a rebound Host still cannot read it.
    assert_openai_error(&request(s.addr, "POST", "/", b"{}"), 405);
    assert_eq!(request_with_get(s.addr, "evil.example:8080", "/"), 403);
}

/// The status of a GET with the given `Host`.
fn request_with_get(addr: SocketAddr, host: &str, path: &str) -> u16 {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    String::from_utf8_lossy(&raw)
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
fn openai_tools_and_tool_messages_reach_the_template() {
    let body = json!({
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "d",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": "{\"city\": \"Zurich\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}],
    });
    let r = inkling::server::parse_chat_request(body.to_string().as_bytes()).unwrap();
    let tools = r.tools.expect("declared tools");
    assert_eq!(tools[0]["function"]["name"], "get_weather");
    assert_eq!(r.messages[1].content, "");
    assert_eq!(r.messages[1].tool_calls[0].function.name, "get_weather");
    assert_eq!(
        r.messages[1].tool_calls[0].function.arguments["city"],
        "Zurich"
    );
    assert_eq!(r.messages[2].role, "tool");
    assert_eq!(r.messages[2].name.as_deref(), Some("get_weather"));
    assert!(
        !r.stream_tool_args,
        "only a streamed request streams arguments"
    );

    let none = json!({"tools": body["tools"], "tool_choice": "none", "messages": user("hi")});
    let r = inkling::server::parse_chat_request(none.to_string().as_bytes()).unwrap();
    assert!(r.tools.is_none(), "tool_choice none declares no tools");

    for (bad, why) in [
        (
            json!({"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]}),
            "invalid JSON",
        ),
        (
            json!({"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}),
            "not an object",
        ),
        (
            json!({"role": "assistant", "tool_calls": [{"function": {"arguments": "{}"}}]}),
            "no name",
        ),
    ] {
        let body = json!({"messages": [{"role": "user", "content": "q"}, bad,
                                         {"role": "user", "content": "again"}]});
        assert!(
            inkling::server::parse_chat_request(body.to_string().as_bytes()).is_err(),
            "{why}"
        );
    }
}
