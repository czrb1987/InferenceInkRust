//! The engine is reproducible across resets on a long run with a tight sliding cache (1025 rows: every compaction
//! overlaps source and destination and goes through scratch), single steps and chained. Slow, ignored.
use inkling::model::engine::{Engine, EngineOptions, Model, Want};

#[test]
#[ignore = "long: five 1100-token runs on a tight cache"]
fn tight_cache_runs_reproduce() {
    let model = Model::open(&inkling::default_model_dir()).unwrap();
    let options = EngineOptions {
        sliding_rows: Some(1025),
        ..EngineOptions::default()
    };
    let mut engine = Engine::new(&model, options).unwrap();
    let prompt = [1042, 2931, 77, 20511, 311];
    let mut runs: Vec<(String, Vec<i32>)> = Vec::new();
    for (i, chained) in [false, false, true, true, false, true]
        .into_iter()
        .enumerate()
    {
        engine.reset().unwrap();
        for &t in &prompt[..4] {
            engine.step(t, Want::Nothing).unwrap();
        }
        let mut token = prompt[4];
        let mut out = Vec::new();
        for _ in 0..1100 {
            token = if chained {
                engine.step_chained(token).unwrap().token.unwrap()
            } else {
                engine.step(token, Want::Token).unwrap().token.unwrap()
            };
            out.push(token);
        }
        runs.push((
            format!("{}{i}", if chained { "chain" } else { "single" }),
            out,
        ));
    }
    for a in 0..runs.len() {
        for b in a + 1..runs.len() {
            let d = runs[a].1.iter().zip(&runs[b].1).position(|(x, y)| x != y);
            println!("{} vs {}: first difference {:?}", runs[a].0, runs[b].0, d);
            assert_eq!(d, None, "{} vs {}", runs[a].0, runs[b].0);
        }
    }
}
