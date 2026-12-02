use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand};
use inkling::archive::{self, Archive};
use inkling::archiving::{ArchiveOptions, Archived};
use inkling::chat::ChatTemplate;
use inkling::generate::{
    eos_token_ids, Channel, GenOptions, Generation, Markers, NativeEngine, TokenEngine,
};
use inkling::model::engine::{Engine, EngineOptions, Model, Want};
use inkling::model::parity;
use inkling::sample::{Sampler, SamplerOptions};
use inkling::server::{self, ChatCodec, HttpServer, LocalBackend};
use inkling::tokenizer::Tokenizer;

/// Extra lanes `serve` offers the Anthropic route, and the context of each.
const SIDE_LANES: usize = 2;
const SIDE_CONTEXT: usize = 32768;
/// The context `serve` offers when `--ctx` does not say.
const SERVE_CONTEXT: usize = 32768;

/// The prompt of the "fridge" golden, which the benchmark uses.
const BENCH_PROMPT: &str = "Explain in detail how a refrigerator works.";

#[derive(Parser)]
#[command(name = "inkling", about = "Native engine for Inkling 2 Mini")]
struct Cli {
    /// Checkpoint directory (default: INKLING_MODEL_DIR, then the LM Studio location).
    #[arg(long, global = true)]
    model: Option<PathBuf>,
    /// Context limit of the global-attention caches, in tokens (default: 32768 for `serve`,
    /// 8192 for the other commands). Measured: 32768 instead of 8192 costs 0.7 GB of process
    /// footprint once a prompt has been processed (9.2 GB against 8.4 GB), nothing before.
    #[arg(long, global = true)]
    ctx: Option<usize>,
    /// Decode global attention over 4096+ rows with the unsplit kernel (the reference's order of
    /// sums) instead of the split one (D-021): slower at long context, closer to the reference.
    #[arg(long, global = true)]
    no_split_attention: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the checkpoint directory that would be used.
    Where,
    /// Teacher-forced parity run over golden files (SPEC section 4); exit code 1 on a failure.
    Parity {
        goldens: Vec<PathBuf>,
        /// Also compare sub-block outputs with `<name>.trace.safetensors`. With the environment
        /// variable INKLING_TRACE_VERBOSE set, the error of every sub-block of the first 8 visits
        /// goes to stderr as well.
        #[arg(long)]
        trace: bool,
        /// Measure only the steps after the prompt (comparison with `tools/ref_noise.py`).
        #[arg(long)]
        decode_only: bool,
        /// Feed the prompt (up to its last token) through the batched prefill instead of one
        /// token at a time; implies `--decode-only`.
        #[arg(long)]
        batched_prefill: bool,
    },
    /// Generate text for a prompt.
    Generate {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Feed the prompt as it is, without the chat template.
        #[arg(long)]
        raw: bool,
        /// Stop before the first occurrence of this text (repeatable).
        #[arg(long)]
        stop: Vec<String>,
        /// Also print the model's reasoning, dimmed when stdout is a terminal.
        #[arg(long)]
        show_reasoning: bool,
    },
    /// Serve an OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`), the Anthropic
    /// Messages API (`/v1/messages`) and the app protocol (`/health`, `/api/info`, `/api/chat`,
    /// `/api/stop`, `/api/typing`, `/api/progress`).
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port to listen on; 0 picks a free one (see the `listening` line on stdout).
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Exit when standard input reaches end of file, i.e. when the parent process that
        /// holds the other end of the pipe is gone.
        #[arg(long)]
        exit_with_parent: bool,
        /// Extra engines (lanes) for the Anthropic route (`/v1/messages`): a conversation that
        /// shares no prefix with what another holds (a title request, a subagent) gets a lane
        /// of its own instead of resetting the main one. They share the weights; each costs its
        /// KV cache (about 30 KB per token of `--side-ctx`) and prefill scratch. 0: one engine.
        #[arg(long, default_value_t = SIDE_LANES)]
        side_lanes: usize,
        /// Context of each extra lane in tokens (at most `--ctx`).
        #[arg(long, default_value_t = SIDE_CONTEXT)]
        side_ctx: usize,
        /// Keep the engine state of conversation prefixes in this directory (created with mode
        /// 0700) as it is produced, and read it back instead of prefilling again, also after a
        /// restart. Off by default. About 32 KB per token plus about 170 MB per snapshot.
        #[arg(long)]
        archive: Option<PathBuf>,
        /// Disk budget of the archive in GB; the least recently used conversations go first.
        #[arg(long, default_value_t = archive::DEFAULT_MAX_GB)]
        archive_max_gb: f64,
        /// A sequence shorter than this many tokens is not archived.
        #[arg(long, default_value_t = ArchiveOptions::default().min_tokens)]
        archive_min_tokens: usize,
        /// A prefill takes a snapshot every this many tokens (at a chunk end): what an
        /// interrupted prefill can lose.
        #[arg(long, default_value_t = ArchiveOptions::default().snapshot_every)]
        archive_snapshot_every: usize,
    },
    /// Measure prefill and decode speed on a fixed prompt, greedy.
    Bench {
        #[arg(long, default_value_t = 200)]
        tokens: usize,
        /// Per-kernel GPU time (each dispatch in its own command buffer; total speed is then
        /// meaningless).
        #[arg(long)]
        profile: bool,
        /// Exit with code 1 when decoding is slower than this.
        #[arg(long)]
        min_tokens_per_second: Option<f64>,
        /// Prefill this many tokens (the benchmark text repeated) instead of the 24-token
        /// chat prompt.
        #[arg(long)]
        prompt_tokens: Option<usize>,
        /// Tokens per chunk of the batched prefill.
        #[arg(long)]
        chunk: Option<usize>,
        /// Decode by sampling at this temperature (0 = greedy, the engine's chained path); the
        /// sampled path reads all logits back and draws on the CPU, one step per command buffer.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Print an FNV-1a hash of the bit patterns of the logits after the prefill (a bit-identity
        /// probe: two builds that print the same hash computed the same prefill).
        #[arg(long)]
        logits_hash: bool,
        /// Correctness run (T803): one prefill for the logits hash and one for the greedy
        /// continuation, which is printed as token ids; no cold prefill, no speed figures worth reading.
        #[arg(long)]
        check: bool,
        /// Nucleus mass of the sampled decode.
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        /// Seed of the sampled decode.
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
}

fn main() -> Result<ExitCode> {
    let cli = Cli::parse();
    let dir = cli.model.unwrap_or_else(inkling::default_model_dir);
    let default_ctx = if matches!(cli.command, Command::Serve { .. }) {
        SERVE_CONTEXT
    } else {
        EngineOptions::default().context
    };
    let options = EngineOptions {
        context: cli.ctx.unwrap_or(default_ctx),
        sliding_rows: None,
        trace: false,
        prefill_chunk: inkling::model::engine::DEFAULT_PREFILL_CHUNK,
        split_attention: !cli.no_split_attention,
    };
    match cli.command {
        Command::Where => {
            println!("{}", dir.display());
            Ok(ExitCode::SUCCESS)
        }
        Command::Parity {
            goldens,
            trace,
            decode_only,
            batched_prefill,
        } => parity_command(&dir, &goldens, trace, decode_only, batched_prefill, options),
        Command::Generate {
            prompt,
            max_tokens,
            temperature,
            top_p,
            seed,
            raw,
            stop,
            show_reasoning,
        } => {
            let sampler = SamplerOptions {
                temperature,
                top_p,
                seed,
            };
            sampler.validate()?;
            let text = GenerateArgs {
                prompt: &prompt,
                max_tokens,
                sampler,
                raw,
                stop,
                show_reasoning,
            };
            generate(&dir, options, text)?;
            Ok(ExitCode::SUCCESS)
        }
        Command::Serve {
            host,
            port,
            exit_with_parent,
            side_lanes,
            side_ctx,
            archive,
            archive_max_gb,
            archive_min_tokens,
            archive_snapshot_every,
        } => serve(
            &dir,
            options,
            &host,
            port,
            exit_with_parent,
            (side_lanes, side_ctx),
            archive.map(|dir| ArchiveArgs {
                dir,
                max_bytes: (archive_max_gb * 1e9) as u64,
                options: ArchiveOptions {
                    min_tokens: archive_min_tokens,
                    snapshot_every: archive_snapshot_every,
                    ..ArchiveOptions::default()
                },
            }),
        ),
        Command::Bench {
            tokens,
            profile,
            min_tokens_per_second,
            prompt_tokens,
            chunk,
            logits_hash,
            check,
            temperature,
            top_p,
            seed,
        } => {
            let options = EngineOptions {
                prefill_chunk: chunk.unwrap_or(options.prefill_chunk),
                ..options
            };
            bench(
                &dir,
                options,
                &BenchRun {
                    tokens,
                    profile,
                    min_tokens_per_second,
                    prompt_length: prompt_tokens,
                    logits_hash: logits_hash || check,
                    check,
                    sampler: SamplerOptions {
                        temperature,
                        top_p,
                        seed,
                    },
                },
            )
        }
    }
}

fn parity_command(
    dir: &Path,
    goldens: &[PathBuf],
    trace: bool,
    decode_only: bool,
    batched: bool,
    options: EngineOptions,
) -> Result<ExitCode> {
    ensure!(!goldens.is_empty(), "no golden files given");
    let model = Model::open(dir)?;
    let mut engine = Engine::new(&model, EngineOptions { trace, ..options })?;
    let mut all_passed = true;
    let mut tokens = parity::TokenCounts::default();
    for path in goldens {
        let report = parity::run(&mut engine, path, trace, decode_only, batched)
            .with_context(|| format!("parity on {}", path.display()))?;
        print!("{report}");
        all_passed &= report.passed();
        tokens.add(&report.tokens);
    }
    println!("tokens, pooled: {tokens}");
    all_passed &= tokens.passed();
    println!("parity: {}", if all_passed { "PASS" } else { "FAIL" });
    Ok(if all_passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// Prompt token ids: the chat template around `prompt`, or the text as it is.
fn prompt_tokens(dir: &Path, prompt: &str, raw: bool) -> Result<(Tokenizer, Vec<i32>)> {
    let tokenizer = Tokenizer::open(dir)?;
    let text = if raw {
        prompt.to_owned()
    } else {
        // The prompt is user text: a `<|...|>` in it must not become framing (`--raw` is the way
        // to feed special tokens on purpose).
        ChatTemplate::open(dir)?.render_user(&inkling::app_api::defang(prompt))?
    };
    let ids = tokenizer
        .encode(&text)?
        .into_iter()
        .map(|id| i32::try_from(id).context("token id out of range"))
        .collect::<Result<Vec<_>>>()?;
    ensure!(!ids.is_empty(), "the prompt has no tokens");
    Ok((tokenizer, ids))
}

struct GenerateArgs<'a> {
    prompt: &'a str,
    max_tokens: usize,
    sampler: SamplerOptions,
    raw: bool,
    stop: Vec<String>,
    show_reasoning: bool,
}

fn generate(dir: &Path, options: EngineOptions, args: GenerateArgs) -> Result<()> {
    let (tokenizer, prompt) = prompt_tokens(dir, args.prompt, args.raw)?;
    let prompt: Vec<u32> = prompt.into_iter().map(|id| id as u32).collect();
    let markers = Markers::from_tokenizer(&tokenizer)?;
    let gen_options = GenOptions {
        max_tokens: args.max_tokens,
        sampler: args.sampler,
        stop: args.stop,
        eos: eos_token_ids(dir)?,
        stop_after_text: true,
    };
    let model = Model::open(dir)?;
    let mut engine = Engine::new(&model, options)?;
    let mut engine = NativeEngine::new(&mut engine, options.context);

    let started = Instant::now();
    let mut generation = Generation::new(&mut engine, &tokenizer, markers, &prompt, gen_options)?;
    let prefill_time = started.elapsed();

    let dim = args.show_reasoning && std::io::stdout().is_terminal();
    let started = Instant::now();
    let mut stdout = std::io::stdout().lock();
    let mut in_reasoning = false;
    for delta in generation.by_ref() {
        let delta = delta?;
        match delta.channel {
            Channel::Reasoning if !args.show_reasoning => continue,
            Channel::Reasoning if dim && !in_reasoning => write!(stdout, "\x1b[2m")?,
            Channel::Content if in_reasoning => {
                // Reasoning and answer are separate messages: keep them on separate lines.
                write!(stdout, "{}\n\n", if dim { "\x1b[0m" } else { "" })?;
            }
            _ => {}
        }
        in_reasoning = delta.channel == Channel::Reasoning;
        write!(stdout, "{}", delta.text)?;
        stdout.flush()?;
    }
    let decode_time = started.elapsed();
    if dim && in_reasoning {
        write!(stdout, "\x1b[0m")?;
    }
    writeln!(stdout)?;
    let generated = generation.completion_tokens();
    eprintln!(
        "prefill: {} tokens, {:.1} tok/s; decode: {} tokens, {:.1} tok/s",
        prompt.len(),
        rate(prompt.len(), prefill_time),
        generated,
        rate(generated, decode_time)
    );
    Ok(())
}

/// `serve --archive`: where and how.
struct ArchiveArgs {
    dir: PathBuf,
    max_bytes: u64,
    options: ArchiveOptions,
}

/// Runs the server over `engines` (the first is the main lane).
fn serve_lanes<E: TokenEngine>(
    server: &HttpServer,
    codec: ChatCodec,
    markers: Markers,
    eos: Vec<u32>,
    engines: Vec<E>,
) {
    let mut engines = engines.into_iter();
    let first = engines.next().expect("at least the main lane");
    let mut backend = LocalBackend::new(first, codec, markers, eos);
    for lane in engines {
        backend = backend.with_lane(lane);
    }
    println!("ready");
    server.serve(&mut backend);
}

/// Binds first and announces the address on stdout (`listening on http://host:port`), so that a
/// supervisor learns the port of `--port 0` at once; `ready` follows when the model is loaded
/// and requests are being answered. Connections made in between wait in the accept queue.
fn serve(
    dir: &Path,
    options: EngineOptions,
    host: &str,
    port: u16,
    exit_with_parent: bool,
    (side_lanes, side_ctx): (usize, usize),
    archive: Option<ArchiveArgs>,
) -> Result<ExitCode> {
    let name = dir
        .file_name()
        .map_or_else(|| "inkling".into(), |n| n.to_string_lossy().into_owned());
    let server = HttpServer::bind(&format!("{host}:{port}"), &name)?;
    if let Some(addr) = server.local_addr() {
        println!("listening on http://{addr}");
    }
    if exit_with_parent {
        // Detached on purpose: the process ends with it.
        drop(server::on_eof(std::io::stdin(), || {
            eprintln!("standard input closed; the parent is gone, exiting");
            std::process::exit(0);
        }));
    }
    let loading = Instant::now();
    // From here on `/health` answers 503 "loading" instead of not at all.
    server.app_state().begin_loading();
    server.listen();
    let tokenizer = Tokenizer::open(dir)?;
    let markers = Markers::from_tokenizer(&tokenizer)?;
    let codec = ChatCodec {
        tokenizer,
        template: ChatTemplate::open(dir)?,
    };
    let eos = eos_token_ids(dir)?;
    let model = Model::open(dir)?;
    let mut engine = Engine::new(&model, options)?;
    let side_options = EngineOptions {
        context: side_ctx.min(options.context),
        ..options
    };
    let mut side_engines = (0..side_lanes)
        .map(|_| Engine::new(&model, side_options))
        .collect::<Result<Vec<_>>>()?;
    let archive = archive
        .map(|a| -> Result<(Arc<Archive>, ArchiveOptions)> {
            let fingerprint = archive::fingerprint(dir)?;
            let archive =
                Archive::open(&a.dir, fingerprint, engine.archive_geometry(), a.max_bytes)?;
            let stats = archive.stats();
            eprintln!(
                "archive {}: {} entries, {} snapshots, {:.2} GB (budget {:.1} GB)",
                a.dir.display(),
                stats.entries,
                stats.snapshots,
                stats.bytes as f64 / 1e9,
                a.max_bytes as f64 / 1e9
            );
            Ok((archive, a.options))
        })
        .transpose()?;
    let main_lane = NativeEngine::new(&mut engine, options.context);
    eprintln!(
        "serving {name} on http://{}/v1 (context {})",
        server
            .local_addr()
            .map_or_else(|| "?".into(), |a| a.to_string()),
        main_lane.context()
    );
    server
        .app_state()
        .set_model(loading.elapsed().as_secs_f64(), main_lane.context());
    let mut lanes = vec![main_lane];
    lanes.extend(
        side_engines
            .iter_mut()
            .map(|side| NativeEngine::new(side, side_options.context)),
    );
    if side_lanes > 0 {
        eprintln!("{side_lanes} side lanes of {} tokens", side_options.context);
    }
    match archive {
        None => serve_lanes(&server, codec, markers, eos, lanes),
        Some((archive, options)) => {
            let lanes = lanes
                .into_iter()
                .map(|lane| Archived::new(lane, Arc::clone(&archive), options))
                .collect();
            serve_lanes(&server, codec, markers, eos, lanes);
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// Prints a kernel profile: dispatches and GPU milliseconds per `unit` (token), and per call.
fn print_profile(
    title: &str,
    tokens: usize,
    unit: &str,
    profile: &std::collections::BTreeMap<String, (usize, f64)>,
) {
    let mut rows: Vec<_> = profile.iter().collect();
    rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    let total: f64 = rows.iter().map(|(_, (_, seconds))| seconds).sum();
    println!(
        "profile, {title}: {:.1} ms GPU in {} dispatches ({:.3} ms per {unit})",
        total * 1e3,
        rows.iter().map(|(_, (count, _))| count).sum::<usize>(),
        total * 1e3 / tokens as f64
    );
    println!(
        "{:<28} {:>9} {:>10} {:>9} {:>6}",
        "kernel", "dispatches", "ms total", "us each", "share"
    );
    for (name, (count, seconds)) in rows {
        println!(
            "{name:<28} {:>9} {:>10.3} {:>9.1} {:>5.1}%",
            count,
            seconds * 1e3,
            seconds * 1e6 / *count as f64,
            100.0 * seconds / total
        );
    }
}

/// `count` token ids: the benchmark text repeated.
fn repeated_prompt(dir: &Path, count: usize) -> Result<Vec<i32>> {
    let tokenizer = Tokenizer::open(dir)?;
    let mut text = String::new();
    let mut ids = Vec::new();
    while ids.len() < count {
        text.push_str(BENCH_PROMPT);
        text.push(' ');
        ids = tokenizer
            .encode(&text)?
            .into_iter()
            .map(|id| i32::try_from(id).context("token id out of range"))
            .collect::<Result<Vec<_>>>()?;
    }
    ids.truncate(count);
    Ok(ids)
}

/// FNV-1a over the bit patterns of the logits.
fn fnv1a_logits(logits: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for logit in logits {
        for byte in logit.to_bits().to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn rate(tokens: usize, elapsed: Duration) -> f64 {
    tokens as f64 / elapsed.as_secs_f64()
}

/// What `bench` was asked to do.
struct BenchRun {
    tokens: usize,
    profile: bool,
    min_tokens_per_second: Option<f64>,
    prompt_length: Option<usize>,
    logits_hash: bool,
    check: bool,
    sampler: SamplerOptions,
}

fn bench(dir: &Path, options: EngineOptions, run: &BenchRun) -> Result<ExitCode> {
    let BenchRun {
        tokens,
        profile,
        min_tokens_per_second,
        prompt_length,
        logits_hash,
        check,
        sampler,
    } = *run;
    ensure!(tokens > 0, "--tokens must be positive");
    sampler.validate()?;
    let mut sampler = Sampler::new(sampler);
    let prompt = match prompt_length {
        Some(n) => repeated_prompt(dir, n)?,
        None => prompt_tokens(dir, BENCH_PROMPT, false)?.1,
    };
    let model = Model::open(dir)?;
    let mut engine = Engine::new(&model, options)?;

    // The first call also allocates the prefill scratch and touches its pages; the second one
    // is the figure.
    let started = Instant::now();
    if !check {
        engine.prefill(&prompt, Want::Token)?;
        engine.reset()?;
    }
    let cold_time = started.elapsed();
    let started = Instant::now();
    let mut out = engine.prefill(&prompt, Want::Token)?;
    let prefill_time = started.elapsed();
    if logits_hash {
        engine.reset()?;
        out = engine.prefill(&prompt, Want::Logits)?;
        let hash = fnv1a_logits(out.logits.as_deref().unwrap_or_default());
        println!("logits hash after the prefill: {hash:016x}");
    }
    if profile {
        // One more prefill with every dispatch in its own command buffer: GPU time by kernel.
        engine.reset()?;
        inkling::gpu::set_profiling(true);
        out = engine.prefill(&prompt, Want::Token)?;
        inkling::gpu::set_profiling(false);
        print_profile(
            "prefill",
            prompt.len(),
            "token",
            &inkling::gpu::take_profile(),
        );
    }

    inkling::gpu::set_profiling(profile);
    let (mut gpu, mut dispatches) = (Duration::ZERO, 0usize);
    let mut sampling = Duration::ZERO;
    let started = Instant::now();
    let mut generated = Vec::new();
    for _ in 0..tokens {
        let Some(mut next) = out.token else {
            bail!("engine returned no token");
        };
        if let Some(logits) = &out.logits {
            let drawn = Instant::now();
            next = i32::try_from(sampler.sample(logits))?;
            sampling += drawn.elapsed();
        }
        generated.push(next);
        // The chained path commits the next step before this one is read; the profile needs one
        // command buffer per dispatch instead; sampling needs the logits.
        // `--check` steps unchained so that one more step can read the logits back at the end.
        out = if sampler.is_greedy() && !profile && !check {
            engine.step_chained(next)?
        } else if sampler.is_greedy() {
            engine.step(next, Want::Token)?
        } else {
            engine.step(next, Want::Logits)?
        };
        gpu += out.timing.gpu;
        dispatches = out.timing.dispatches;
    }
    let decode_time = started.elapsed();
    if check {
        println!("generated: {generated:?}");
        // One more decode step that reads the logits back: a bit-identity probe of the decode
        // kernels at a context of prompt + generated tokens (the greedy tokens alone hide small
        // differences).
        if let Some(next) = out.token {
            let last = engine.step(next, Want::Logits)?;
            let hash = fnv1a_logits(last.logits.as_deref().unwrap_or_default());
            println!("logits hash after the decode: {hash:016x}");
        }
    }

    let decode_rate = rate(tokens, decode_time);
    // `--check` makes a single prefill call: its speed is the cold first call and there is no
    // second figure to compare it with.
    let first_call = if check {
        "cold call, check run".to_string()
    } else {
        format!("first call {:.1} tok/s", rate(prompt.len(), cold_time))
    };
    println!(
        "prefill: {} tokens, {:.1} tok/s (batched, chunk {}; {first_call}; {} MB scratch)",
        prompt.len(),
        rate(prompt.len(), prefill_time),
        options.prefill_chunk,
        engine.prefill_scratch_bytes() >> 20
    );
    println!("decode: {tokens} tokens, {decode_rate:.1} tok/s");
    println!(
        "gpu: {:.2} ms/token",
        gpu.as_secs_f64() * 1e3 / tokens as f64
    );
    println!(
        "wall: {:.2} ms/token",
        decode_time.as_secs_f64() * 1e3 / tokens as f64
    );
    println!("dispatches: {dispatches} per token");
    if !sampler.is_greedy() {
        println!(
            "sampler: {:.3} ms/token",
            sampling.as_secs_f64() * 1e3 / tokens as f64
        );
    }
    if profile {
        print_profile("decode", tokens, "token", &inkling::gpu::take_profile());
    }
    Ok(match min_tokens_per_second {
        Some(min) if decode_rate < min => {
            eprintln!("bench: {decode_rate:.1} tok/s is below the required {min}");
            ExitCode::FAILURE
        }
        _ => ExitCode::SUCCESS,
    })
}
