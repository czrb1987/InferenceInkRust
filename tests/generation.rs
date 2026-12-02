//! Generation against a scripted engine, plus the real tokenizer's framing ids.

mod common;

use common::*;
use inkling::default_model_dir;
use inkling::generate::{
    collect, Channel, Completion, FinishReason, GenOptions, Generation, LoopGuard, Markers,
    LOOP_MAX_PERIOD, LOOP_RUN,
};
use inkling::sample::SamplerOptions;
use inkling::tokenizer::Tokenizer;

fn options(stop: &[&str], max_tokens: usize) -> GenOptions {
    GenOptions {
        max_tokens,
        sampler: SamplerOptions::default(),
        stop: stop.iter().map(|s| s.to_string()).collect(),
        eos: vec![EOS],
        stop_after_text: true,
    }
}

fn run(script: Vec<u32>, opts: GenOptions) -> (Completion, ScriptedEngine) {
    let mut engine = ScriptedEngine::new(script);
    let done = {
        let g = Generation::new(&mut engine, &ByteCodec, MARKERS, &bytes("prompt"), opts).unwrap();
        collect(g).unwrap()
    };
    (done, engine)
}

#[test]
fn splits_reasoning_from_content() {
    let (done, _) = run(reply("let me think", "42"), options(&[], 100));
    assert_eq!(done.reasoning, "let me think");
    assert_eq!(done.content, "42");
    assert_eq!(done.finish, Some(FinishReason::Stop));
}

#[test]
fn stops_after_the_text_message_without_waiting_for_eos() {
    let mut script = reply("r", "answer");
    script.truncate(script.len() - 1); // no eos; the engine would run on with `EOS` anyway
    script.extend(bytes("NEVER SEEN"));
    let (done, engine) = run(script, options(&[], 100));
    assert_eq!(done.content, "answer");
    assert_eq!(done.finish, Some(FinishReason::Stop));
    // 13 tokens were sampled (the last one ends the answer), so 13 engine steps in all.
    assert_eq!(engine.steps, 13);
}

#[test]
fn eos_ends_without_being_counted_or_shown() {
    let mut script = vec![MESSAGE_MODEL, TEXT];
    script.extend(bytes("hi"));
    script.push(EOS);
    script.extend(bytes("after"));
    let (done, _) = run(script, options(&[], 100));
    assert_eq!(done.content, "hi");
    assert_eq!(done.completion_tokens, 4);
    assert_eq!(done.finish, Some(FinishReason::Stop));
}

#[test]
fn stop_string_split_over_tokens_is_cut_and_never_emitted() {
    let (done, engine) = run(reply("", "Hello STOP world"), options(&["STOP"], 100));
    assert_eq!(done.content, "Hello ");
    assert_eq!(done.finish, Some(FinishReason::Stop));
    // The tokens after the stop string were never requested from the engine.
    assert!(engine.steps < 2 + 1 + 3 + "Hello STOP".len() + 2);
}

#[test]
fn text_that_only_looks_like_a_stop_prefix_comes_out_later() {
    let (done, _) = run(reply("", "a STO then STOx"), options(&["STOP"], 100));
    assert_eq!(done.content, "a STO then STOx");
}

#[test]
fn held_back_prefix_is_flushed_when_the_message_ends() {
    let (done, _) = run(reply("", "ends with ST"), options(&["STOP"], 100));
    assert_eq!(done.content, "ends with ST");
}

#[test]
fn deltas_never_contain_a_stop_string_or_its_start_beyond_the_cut() {
    let mut engine = ScriptedEngine::new(reply("", "xxENDyy"));
    let g = Generation::new(
        &mut engine,
        &ByteCodec,
        MARKERS,
        &bytes("p"),
        options(&["END", "yy"], 100),
    )
    .unwrap();
    let seen: Vec<_> = g.map(|d| d.unwrap()).collect();
    let text: String = seen.iter().map(|d| d.text.as_str()).collect();
    assert_eq!(text, "xx");
}

#[test]
fn the_earliest_of_several_stop_strings_wins() {
    let (done, _) = run(reply("", "one two three"), options(&["three", "two"], 100));
    assert_eq!(done.content, "one ");
}

#[test]
fn stop_strings_do_not_apply_to_reasoning() {
    let (done, _) = run(reply("think STOP think", "ok"), options(&["STOP"], 100));
    assert_eq!(done.reasoning, "think STOP think");
    assert_eq!(done.content, "ok");
}

#[test]
fn multibyte_characters_split_across_tokens_arrive_whole() {
    let text = "é€😀 ok";
    let mut engine = ScriptedEngine::new(reply("ü", text));
    let g = Generation::new(
        &mut engine,
        &ByteCodec,
        MARKERS,
        &bytes("p"),
        options(&[], 100),
    )
    .unwrap();
    let mut content = String::new();
    for delta in g {
        let delta = delta.unwrap();
        assert!(
            !delta.text.contains('\u{FFFD}'),
            "half a code point: {delta:?}"
        );
        if delta.channel == Channel::Content {
            content.push_str(&delta.text);
        }
    }
    assert_eq!(content, text);
}

#[test]
fn a_multibyte_stop_string_works() {
    let (done, _) = run(reply("", "abc€def"), options(&["€d"], 100));
    assert_eq!(done.content, "abc");
}

#[test]
fn max_tokens_ends_with_length() {
    let (done, engine) = run(reply("", "a long answer"), options(&[], 6));
    assert_eq!(done.finish, Some(FinishReason::Length));
    assert_eq!(done.completion_tokens, 6);
    // Prompt tokens, then no step past the budget.
    assert_eq!(engine.steps, 6);
}

#[test]
fn length_flushes_held_back_text() {
    // 5 framing tokens + "ST" with a budget of exactly 7: "ST" is a stop prefix, still shown.
    let (done, _) = run(reply("", "STOP"), options(&["STOP"], 7));
    assert_eq!(done.finish, Some(FinishReason::Length));
    assert_eq!(done.content, "ST");
}

#[test]
fn a_context_that_is_nearly_full_ends_with_length() {
    let mut engine = ScriptedEngine::new(reply("", "plenty of text"));
    engine.context = "prompt".len() + 5;
    let g = Generation::new(
        &mut engine,
        &ByteCodec,
        MARKERS,
        &bytes("prompt"),
        options(&[], 100),
    )
    .unwrap();
    let done = collect(g).unwrap();
    assert_eq!(done.finish, Some(FinishReason::Length));
    assert_eq!(done.completion_tokens, 5);
}

#[test]
fn a_prompt_beyond_the_context_is_an_error() {
    let mut engine = ScriptedEngine::new(vec![]);
    engine.context = 3;
    let r = Generation::new(
        &mut engine,
        &ByteCodec,
        MARKERS,
        &bytes("prompt"),
        options(&[], 10),
    );
    assert!(r.is_err());
}

#[test]
fn zero_max_tokens_is_an_immediate_length() {
    let (done, engine) = run(reply("", "x"), options(&[], 0));
    assert_eq!(done.finish, Some(FinishReason::Length));
    assert_eq!(engine.steps, 0);
}

#[test]
fn other_special_tokens_carry_no_text() {
    let mut script = vec![MESSAGE_MODEL, TEXT, OTHER_SPECIAL];
    script.extend(bytes("ok"));
    script.push(END_MESSAGE);
    let (done, _) = run(script, options(&[], 100));
    assert_eq!(done.content, "ok");
}

#[test]
fn text_without_any_framing_counts_as_content() {
    let mut script = bytes("raw text");
    script.push(EOS);
    let (done, _) = run(script, options(&[], 100));
    assert_eq!(done.content, "raw text");
    assert!(done.reasoning.is_empty());
}

#[test]
fn the_prompt_is_fed_in_order_and_the_engine_reset() {
    let (_, engine) = run(reply("", "x"), options(&[], 100));
    assert_eq!(engine.resets, 1);
    assert_eq!(&engine.fed[..6], bytes("prompt").as_slice());
}

#[test]
fn a_reuse_claim_the_engine_does_not_bear_out_is_an_error() {
    let prompt = bytes("prompt text");
    let resume = |engine: &mut ScriptedEngine, reused: usize| {
        Generation::resume(
            engine,
            &ByteCodec,
            MARKERS,
            &prompt,
            reused,
            options(&[], 100),
            &mut |_, _| Ok(()),
        )
        .map(|_| ())
    };
    let mut engine = ScriptedEngine::new(reply("", "x"));
    engine.fed = prompt[..5].to_vec();
    // The engine holds 5 tokens: claiming 3 (or 7) would feed the tail onto the wrong sequence.
    for wrong in [3, 7] {
        let error = resume(&mut engine, wrong).unwrap_err();
        assert!(format!("{error:#}").contains("holds 5"), "{error:#}");
        assert_eq!(engine.fed.len(), 5, "nothing was fed");
        assert_eq!(engine.resets, 0, "and nothing was reset");
    }
    resume(&mut engine, 5).unwrap();
    assert_eq!(&engine.fed[..prompt.len()], prompt.as_slice());
}

#[test]
fn sampling_with_logits_follows_the_distribution_and_the_seed() {
    let sampled = |seed| {
        let mut opts = options(&[], 100);
        opts.sampler = SamplerOptions {
            temperature: 0.7,
            top_p: 0.9,
            seed,
        };
        run(reply("t", "sampled"), opts).0
    };
    let a = sampled(1);
    assert_eq!(a.content, "sampled");
    assert_eq!(a.reasoning, "t");
    assert_eq!(sampled(1).content, a.content);
}

// ---- the real tokenizer ----

#[test]
fn framing_ids_come_from_the_tokenizer() {
    if inkling::skip_without_checkpoint("framing_ids_come_from_the_tokenizer") {
        return;
    }
    let tokenizer = Tokenizer::open(&default_model_dir()).expect("open tokenizer");
    let markers = Markers::from_tokenizer(&tokenizer).unwrap();
    assert_eq!(markers.message_model, 200001);
    assert_eq!(markers.content_thinking, 200008);
    assert_eq!(markers.content_text, 200004);
    assert_eq!(markers.end_message, 200010);
    for id in [200001, 200004, 200006, 200008, 200010] {
        assert!(tokenizer.is_special(id), "{id}");
    }
    assert!(!tokenizer.is_special(371));
}

#[test]
fn a_real_tokenized_reply_streams_back_as_text() {
    if inkling::skip_without_checkpoint("a_real_tokenized_reply_streams_back_as_text") {
        return;
    }
    let dir = default_model_dir();
    let tokenizer = Tokenizer::open(&dir).expect("open tokenizer");
    let markers = Markers::from_tokenizer(&tokenizer).unwrap();
    let answer = "Grüße, 世界! 😀 — done.\nSecond line.";
    let mut script = vec![markers.message_model, markers.content_thinking];
    script.extend(tokenizer.encode("Thinking about it…").unwrap());
    script.extend([
        markers.end_message,
        markers.message_model,
        markers.content_text,
    ]);
    script.extend(tokenizer.encode(answer).unwrap());
    script.extend([markers.end_message, 200006]);
    let mut engine = ScriptedEngine::new(script);
    engine.vocab = 200_100;
    let opts = GenOptions {
        eos: vec![200006],
        ..options(&[], 1000)
    };
    let g = Generation::new(&mut engine, &tokenizer, markers, &[1, 2, 3], opts).unwrap();
    let done = collect(g).unwrap();
    assert_eq!(done.reasoning, "Thinking about it…");
    assert_eq!(done.content, answer);
}

#[test]
fn eos_ids_are_read_from_config() {
    if inkling::skip_without_checkpoint("eos_ids_are_read_from_config") {
        return;
    }
    let ids = inkling::generate::eos_token_ids(&default_model_dir()).unwrap();
    assert_eq!(ids, vec![200006]);
}

#[test]
fn a_config_without_eos_ids_is_an_error() {
    let dir = std::env::temp_dir().join(format!("inkling-eos-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let read = |config: &str| {
        std::fs::write(dir.join("config.json"), config).unwrap();
        inkling::generate::eos_token_ids(&dir)
    };
    assert_eq!(read(r#"{"eos_token_id": 7}"#).unwrap(), vec![7]);
    assert_eq!(read(r#"{"eos_token_id": [7, 9]}"#).unwrap(), vec![7, 9]);
    assert_eq!(
        read(r#"{"text_config": {"eos_token_id": 3}}"#).unwrap(),
        vec![3]
    );
    assert!(read("{}").is_err(), "absent");
    assert!(read(r#"{"eos_token_id": []}"#).is_err(), "empty");
    assert!(read(r#"{"eos_token_id": [7, "x"]}"#).is_err(), "not an id");
    assert!(read(r#"{"eos_token_id": -1}"#).is_err(), "negative");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- tool calls ----

fn call_options() -> GenOptions {
    GenOptions {
        stop_after_text: false,
        ..options(&[], 200)
    }
}

/// `<|message_model|>NAME<|content_invoke_tool_json|>JSON<|end_message|>`
fn tool_call(name: &str, json: &str) -> Vec<u32> {
    let mut ids = vec![MESSAGE_MODEL];
    ids.extend(bytes(name));
    ids.push(INVOKE);
    ids.extend(bytes(json));
    ids.push(END_MESSAGE);
    ids
}

fn deltas(script: Vec<u32>, opts: GenOptions) -> Vec<(Channel, String)> {
    let mut engine = ScriptedEngine::new(script);
    let g = Generation::new(&mut engine, &ByteCodec, MARKERS, &bytes("p"), opts).unwrap();
    // The iterator hands text out as it is decoded; whole messages are what matters here.
    let mut merged: Vec<(Channel, String)> = Vec::new();
    for d in g {
        let d = d.unwrap();
        match merged.last_mut() {
            Some((channel, text)) if *channel == d.channel && *channel != Channel::ToolCall => {
                text.push_str(&d.text)
            }
            _ => merged.push((d.channel, d.text)),
        }
    }
    merged
}

#[test]
fn a_tool_call_message_is_one_complete_delta() {
    let mut script = tool_call(
        "web_search",
        r#"{"name":"web_search","args":{"q":"x","n":2}}"#,
    );
    script.push(EOS);
    let seen = deltas(script, call_options());
    assert_eq!(
        seen,
        vec![(
            Channel::ToolCall,
            r#"{"name":"web_search","arguments":{"n":2,"q":"x"}}"#.to_owned()
        )]
    );
}

#[test]
fn poll_steps_once_and_says_nothing_while_a_tool_call_is_written() {
    let json = format!(
        r#"{{"name":"w","args":{{"content":"{}"}}}}"#,
        "x".repeat(60)
    );
    let mut script = tool_call("w", &json);
    script.push(EOS);
    let tokens = script.len() - 1; // the end token is not a step's text
    let mut engine = ScriptedEngine::new(script);
    let mut g = Generation::new(
        &mut engine,
        &ByteCodec,
        MARKERS,
        &bytes("p"),
        call_options(),
    )
    .unwrap();
    let (mut quiet, mut calls) = (0, Vec::new());
    let mut steps = 0;
    while let Some(step) = g.poll() {
        steps += 1;
        match step.unwrap() {
            None => quiet += 1,
            Some(delta) => calls.push(delta),
        }
        assert!(
            steps <= tokens + 1,
            "poll must advance at most one token per call"
        );
    }
    // Every step inside the call produced nothing; the call came out whole with the last one.
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].channel, Channel::ToolCall);
    assert!(calls[0].text.contains(&"x".repeat(60)));
    assert!(
        quiet >= tokens - 2,
        "{quiet} quiet steps of {tokens} tokens"
    );
    // Past the end it stays finished.
    assert!(g.poll().is_none());
    assert_eq!(g.finish_reason(), Some(FinishReason::Stop));
}

// ---- streamed tool-call arguments (D-023, amended) ----

fn streamed(script: Vec<u32>, max_tokens: usize) -> Vec<(Channel, String)> {
    let mut engine = ScriptedEngine::new(script);
    let opts = GenOptions {
        stop_after_text: false,
        ..options(&[], max_tokens)
    };
    let mut g = Generation::new(&mut engine, &ByteCodec, MARKERS, &bytes("p"), opts).unwrap();
    g.stream_tool_args(true);
    g.map(|d| {
        let d = d.unwrap();
        (d.channel, d.text)
    })
    .collect()
}

/// The pieces of the `args` text, the name, and how the call ended.
fn parts(events: &[(Channel, String)]) -> (String, String, String) {
    let join = |c: Channel| {
        events
            .iter()
            .filter(|(k, _)| *k == c)
            .map(|(_, t)| t.as_str())
            .collect::<String>()
    };
    (
        join(Channel::ToolStart),
        join(Channel::ToolArgs),
        join(Channel::ToolEnd),
    )
}

/// What the whole-call path makes of the same script.
fn whole_args(script: Vec<u32>) -> serde_json::Value {
    let seen = deltas(script, call_options());
    let call: serde_json::Value = serde_json::from_str(&seen[0].1).unwrap();
    call["arguments"].clone()
}

#[test]
fn streamed_arguments_equal_the_whole_call_as_json_values() {
    let cases = [
        // The model's order (file_path first), a nested object and array, escapes, unicode.
        r#"{"name":"Write","args":{"file_path":"/a/b.rs","content":"fn main() {\n\tprintln!(\"héllo ü 日本 \\ \/\");\n}","opts":{"x":[1,2.5,{"y":null}],"t":true}}}"#,
        r#"{"name":"Write","args":{}}"#,
        r#"{"name":"Write","args":{"a":"}{]["}}"#,
    ];
    for json in cases {
        for header in ["Write", ""] {
            let mut script = tool_call(header, json);
            script.push(EOS);
            let events = streamed(script.clone(), 4000);
            let (name, args, end) = parts(&events);
            assert_eq!(name, "Write");
            assert_eq!(end, "ok", "{json}");
            let got: serde_json::Value = serde_json::from_str(&args).unwrap();
            assert_eq!(got, whole_args(script), "{json}");
            // Nothing but the start, the pieces and the end came out.
            assert!(events.iter().all(|(c, _)| !matches!(
                c,
                Channel::ToolCall | Channel::Content | Channel::Reasoning
            )));
            // The start comes first and the end last.
            assert_eq!(events.first().unwrap().0, Channel::ToolStart);
            assert_eq!(events.last().unwrap().0, Channel::ToolEnd);
        }
    }
}

#[test]
fn pieces_never_end_inside_an_escape_or_a_character() {
    let json = r#"{"name":"W","args":{"s":"aéb€\n\"q\" é€ 日"}}"#;
    let mut script = tool_call("W", json);
    script.push(EOS);
    let events = streamed(script, 4000);
    let mut seen = String::new();
    for (channel, text) in &events {
        if *channel != Channel::ToolArgs {
            continue;
        }
        seen.push_str(text); // a piece is a `String`: a split UTF-8 sequence would not exist
        let tail: String = seen
            .chars()
            .rev()
            .take(6)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let open_escape = tail.rfind('\\').is_some_and(|at| {
            let rest = &tail[at + 1..];
            // `\x` is complete with its character; `\u` needs four hex digits.
            rest.is_empty() || (rest.starts_with('u') && rest.chars().count() < 5)
        });
        // A backslash that is itself escaped (`\\`) is not an open escape.
        let backslashes = seen.chars().rev().take_while(|&c| c == '\\').count();
        assert!(
            !open_escape || backslashes % 2 == 0,
            "cut inside an escape after {seen:?}"
        );
    }
    assert_eq!(seen, r#"{"s":"aéb€\n\"q\" é€ 日"}"#);
}

#[test]
fn a_malformed_call_closes_unrepaired_and_says_nothing_else() {
    // The model ends the message itself, with the arguments broken.
    let mut script = tool_call("a", r#"{"name":"a","args":{"k":}}"#);
    script.push(EOS);
    let events = streamed(script, 200);
    let (name, args, end) = parts(&events);
    assert_eq!(
        (name.as_str(), args.as_str(), end.as_str()),
        ("a", r#"{"k":}"#, "malformed")
    );
    assert!(events.iter().all(|(c, _)| *c != Channel::Content));
}

#[test]
fn a_call_cut_by_the_end_of_the_sequence_or_the_budget_is_not_completed() {
    let json = r#"{"name":"a","args":{"k":"some text that goes on"#;
    let mut ended = vec![MESSAGE_MODEL];
    ended.extend(bytes("a"));
    ended.push(INVOKE);
    ended.extend(bytes(json));
    ended.push(EOS);
    let events = streamed(ended, 400);
    let (_, args, end) = parts(&events);
    assert_eq!(end, "cut");
    assert_eq!(args, r#"{"k":"some text that goes on"#);
    // The budget runs out inside the call.
    let mut script = tool_call("a", r#"{"name":"a","args":{"k":"some text that goes on"}}"#);
    script.push(EOS);
    let events = streamed(script, 40);
    let (name, args, end) = parts(&events);
    assert_eq!((name.as_str(), end.as_str()), ("a", "cut"));
    assert!(
        args.starts_with(r#"{"k":"so"#) && !args.ends_with('}'),
        "{args}"
    );
}

#[test]
fn a_call_that_cannot_be_streamed_stays_whole() {
    // No name before `args` and none in the header; `args` not an object; `arguments` spelled out.
    for json in [
        r#"{"args":{"k":1},"name":"a"}"#,
        r#"{"name":"a","args":[1]}"#,
        r#"{"name":"a","arguments":{"k":1}}"#,
    ] {
        let header = if json.contains("\"args\":{") { "" } else { "a" };
        let mut script = tool_call(header, json);
        script.push(EOS);
        let streamed = streamed(script.clone(), 200);
        let whole = deltas(script, call_options());
        assert!(
            streamed.iter().all(|(c, _)| !matches!(
                c,
                Channel::ToolStart | Channel::ToolArgs | Channel::ToolEnd
            )),
            "{json}: {streamed:?}"
        );
        assert_eq!(streamed, whole, "{json}");
    }
}

#[test]
fn text_may_be_followed_by_tool_calls_when_the_text_does_not_end_the_turn() {
    let mut script = reply("think", "Let me look.");
    script.pop(); // the end token comes after the calls
    script.extend(tool_call("a", r#"{"name":"a","args":{}}"#));
    script.extend(tool_call("b", r#"{"name":"b","args":{"k":[1,2]}}"#));
    script.push(EOS);
    let seen = deltas(script, call_options());
    assert_eq!(
        seen,
        vec![
            (Channel::Reasoning, "think".to_owned()),
            (Channel::Content, "Let me look.".to_owned()),
            (
                Channel::ToolCall,
                r#"{"name":"a","arguments":{}}"#.to_owned()
            ),
            (
                Channel::ToolCall,
                r#"{"name":"b","arguments":{"k":[1,2]}}"#.to_owned()
            ),
        ]
    );
}

#[test]
fn by_default_the_end_of_the_text_still_ends_the_turn() {
    let mut script = reply("", "answer");
    script.pop();
    script.extend(tool_call("a", r#"{"name":"a","args":{}}"#));
    let seen = deltas(script, options(&[], 200));
    assert_eq!(seen, vec![(Channel::Content, "answer".to_owned())]);
}

#[test]
fn a_broken_tool_call_is_reported_in_the_text() {
    let mut script = tool_call("a", r#"{"name":"a","args":"#); // cut off
    script.push(EOS);
    let seen = deltas(script, call_options());
    assert_eq!(
        seen,
        vec![(Channel::Content, "[invalid tool call: a]".to_owned())]
    );
    // Arguments that are not an object are just as unusable.
    let mut script = tool_call("a", r#"{"name":"a","args":[1]}"#);
    script.push(EOS);
    assert_eq!(deltas(script, call_options())[0].0, Channel::Content);
}

#[test]
fn the_header_of_a_prose_message_is_dropped_and_a_headerless_call_names_itself() {
    let mut script = vec![MESSAGE_MODEL];
    script.extend(bytes("author"));
    script.push(TEXT);
    script.extend(bytes("hi"));
    script.push(END_MESSAGE);
    script.extend([MESSAGE_MODEL, INVOKE]);
    script.extend(bytes(r#"{"name":"solo","args":{"x":1}}"#));
    script.extend([END_MESSAGE, EOS]);
    let seen = deltas(script, call_options());
    assert_eq!(
        seen,
        vec![
            (Channel::Content, "hi".to_owned()),
            (
                Channel::ToolCall,
                r#"{"name":"solo","arguments":{"x":1}}"#.to_owned()
            ),
        ]
    );
}

#[test]
fn the_generated_tokens_that_were_fed_back_are_reported() {
    let mut engine = ScriptedEngine::new(reply("", "ab"));
    let mut g = Generation::new(
        &mut engine,
        &ByteCodec,
        MARKERS,
        &bytes("p"),
        options(&[], 100),
    )
    .unwrap();
    while g.next().is_some() {}
    let fed = g.fed_generated().to_vec();
    // Every sampled token went back in except the one that ended the answer (and the end token).
    let mut expected = reply("", "ab");
    expected.truncate(expected.len() - 2);
    assert_eq!(fed, expected);
    drop(g);
    assert_eq!(&engine.fed[..1], bytes("p").as_slice());
    assert_eq!(&engine.fed[1..], expected.as_slice());
}

#[test]
fn a_stop_string_applies_to_a_header_that_turned_out_to_be_content() {
    // A message with no content marker after `<|message_model|>`: its text counts as content.
    let mut script = vec![MESSAGE_MODEL];
    script.extend(bytes("abc STOP def"));
    script.extend([END_MESSAGE, EOS]);
    let (done, _) = run(script, options(&["STOP"], 100));
    assert_eq!(done.content, "abc ");
}

#[test]
fn a_stop_string_in_a_header_message_ends_the_generation() {
    // The stop string is found only when the header message closes; the generation must end
    // there, not run on into the next message.
    let mut script = vec![MESSAGE_MODEL];
    script.extend(bytes("abc STOP def"));
    script.push(END_MESSAGE);
    script.push(MESSAGE_MODEL);
    script.push(TEXT);
    script.extend(bytes("later"));
    script.extend([END_MESSAGE, EOS]);
    let (done, _) = run(script, options(&["STOP"], 100));
    assert_eq!(done.content, "abc ");
    assert_eq!(done.finish, Some(FinishReason::Stop));
}

/// Fails its `fail_at`-th step.
struct Failing {
    inner: ScriptedEngine,
    fail_at: usize,
}

impl inkling::generate::TokenEngine for Failing {
    fn reset(&mut self) -> anyhow::Result<()> {
        self.inner.reset()
    }

    fn feed(&mut self, token: u32) -> anyhow::Result<()> {
        self.inner.feed(token)
    }

    fn step(&mut self, token: u32, logits: bool) -> anyhow::Result<inkling::generate::Step> {
        anyhow::ensure!(self.inner.steps + 1 != self.fail_at, "the GPU went away");
        self.inner.step(token, logits)
    }

    fn context(&self) -> usize {
        self.inner.context()
    }
}

#[test]
fn an_engine_error_is_not_a_stop() {
    let mut engine = Failing {
        inner: ScriptedEngine::new(reply("", "a long enough answer")),
        fail_at: 6,
    };
    let mut g = Generation::new(
        &mut engine,
        &ByteCodec,
        MARKERS,
        &bytes("prompt"),
        options(&[], 100),
    )
    .unwrap();
    let results: Vec<_> = g.by_ref().collect();
    let error = results.last().unwrap().as_ref().unwrap_err();
    assert!(format!("{error:#}").contains("GPU"), "{error:#}");
    assert_eq!(results.iter().filter(|r| r.is_err()).count(), 1);
    assert_eq!(g.finish_reason(), None, "an error is not a finish reason");
    assert!(g.next().is_none(), "and the iterator stays ended");
}

#[test]
fn a_loop_of_one_token_ends_the_generation() {
    // The case seen in the app: reasoning that turns into an endless run of spaces.
    let mut script = vec![MESSAGE_MODEL, THINKING];
    script.extend(bytes("map: \""));
    let head = script.len();
    script.extend(std::iter::repeat_n(u32::from(b' '), 5000));
    let (done, engine) = run(script, options(&[], 4000));
    assert_eq!(done.finish, Some(FinishReason::Repetition));
    // The first space has nothing equal before it; the next `LOOP_RUN` do.
    assert_eq!(done.completion_tokens, head + 1 + LOOP_RUN);
    // No step past the token that closed the loop.
    assert_eq!(engine.steps, done.completion_tokens);
    assert!(done.reasoning.starts_with("map: \""));
}

#[test]
fn a_loop_of_a_longer_period_ends_the_generation() {
    let period = bytes("the same line again and again and once more, forty-nine bytes..\n");
    assert_eq!(period.len(), LOOP_MAX_PERIOD);
    let mut script = vec![MESSAGE_MODEL, TEXT];
    for _ in 0..40 {
        script.extend(&period);
    }
    let (done, _) = run(script, options(&[], 4000));
    assert_eq!(done.finish, Some(FinishReason::Repetition));
    assert_eq!(done.completion_tokens, 2 + LOOP_MAX_PERIOD + LOOP_RUN);
}

#[test]
fn text_that_repeats_for_a_while_is_left_alone() {
    let mut guard = LoopGuard::default();
    // A run just short of the limit, broken, and again: never a loop.
    for round in 0..4u32 {
        for _ in 0..LOOP_RUN {
            assert!(!guard.push(7));
        }
        assert!(!guard.push(100 + round));
    }
    // A period longer than the guard looks at.
    let mut guard = LoopGuard::default();
    for i in 0..20 * (LOOP_MAX_PERIOD + 1) {
        assert!(!guard.push((i % (LOOP_MAX_PERIOD + 1)) as u32));
    }
}
