use inkling::golden::{max_abs_diff, rel_rms, visit_key, Golden};

const NAMES: [&str; 3] = ["fridge", "merge", "riddle"];
const HIDDEN: usize = 2304;
const VISITS: usize = 48;
const VOCAB_LOGITS: usize = 200_058;

fn open(name: &str) -> Golden {
    Golden::open(&inkling::golden_dir().join(format!("{name}.safetensors"))).unwrap()
}

#[test]
fn tokens_match_metadata() {
    if inkling::skip_without_checkpoint("tokens_match_metadata") {
        return;
    }
    for name in NAMES {
        let g = open(name);
        let m = g.meta();
        assert_eq!(m.tokens.len(), m.n_prompt + m.n_generate, "{name}");
        assert_eq!(g.i32("tokens").unwrap(), m.tokens, "{name}");
    }
}

#[test]
fn recorded_steps_are_complete() {
    if inkling::skip_without_checkpoint("recorded_steps_are_complete") {
        return;
    }
    for name in NAMES {
        let g = open(name);
        for &s in &g.meta().recorded_steps {
            for v in 0..VISITS {
                for key in ["x_in", "x_out", "attn_out", "mlp_in", "mlp_out"] {
                    let k = visit_key(s, v, key);
                    assert_eq!(g.f32(&k).unwrap().len(), HIDDEN, "{name} {k}");
                }
                let mut idx = g.i32(&visit_key(s, v, "route_idx")).unwrap();
                assert_eq!(idx.len(), 8);
                assert!(
                    idx.iter().all(|&e| (0..128).contains(&e)),
                    "{name} s{s} v{v}"
                );
                idx.sort_unstable();
                idx.dedup();
                assert_eq!(idx.len(), 8, "{name} s{s} v{v}: experts not distinct");
                let w = g.f32(&visit_key(s, v, "route_w")).unwrap();
                assert_eq!(w.len(), 8);
                assert!(
                    (w.iter().sum::<f32>() - 8.0).abs() < 1e-3,
                    "{name} s{s} v{v}"
                );
            }
            assert!(!g.has(&visit_key(s, VISITS, "x_in")));
        }
    }
}

#[test]
fn logits_argmax_is_top1() {
    if inkling::skip_without_checkpoint("logits_argmax_is_top1") {
        return;
    }
    for name in NAMES {
        let g = open(name);
        let top_ids = g.i32("top_ids").unwrap();
        for &s in &g.meta().recorded_steps {
            let logits = g.f32(&format!("s{s}.logits")).unwrap();
            assert_eq!(logits.len(), VOCAB_LOGITS);
            let argmax = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(argmax as i32, top_ids[s * 8], "{name} step {s}");
        }
    }
}

#[test]
fn metrics() {
    assert_eq!(rel_rms(&[0.0; 4], &[0.0; 4]), 0.0);
    assert_eq!(rel_rms(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    // error [3, 4] has norm 5, reference [0, 10] has norm 10
    assert!((rel_rms(&[3.0, 14.0], &[0.0, 10.0]) - 0.5).abs() < 1e-12);
    assert!(rel_rms(&[1.0], &[0.0]).is_infinite());
    assert_eq!(max_abs_diff(&[1.0, -2.0, 3.0], &[1.5, 1.0, 3.0]), 3.0);
    assert_eq!(max_abs_diff(&[], &[]), 0.0);
}
