//! Token sampling from logits: greedy, temperature and top-p with a small seeded PRNG.

use anyhow::{ensure, Result};

/// xorshift64*: enough randomness for sampling, reproducible from the seed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        // The state must not be zero; mix the seed so that small seeds differ a lot.
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// Uniform in `[0, 1)`.
    fn next_unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        bits as f64 / (1u64 << 53) as f64
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SamplerOptions {
    /// 0 selects the arg-max.
    pub temperature: f32,
    /// Nucleus mass in `(0, 1]`; 1 keeps the whole distribution.
    pub top_p: f32,
    pub seed: u64,
}

impl SamplerOptions {
    /// Rejects what no sampler can use: a temperature that is negative or not a number, a
    /// `top_p` outside `[0, 1]` (NaN and infinities included).
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "temperature must be a finite number of at least 0, got {}",
            self.temperature
        );
        ensure!(
            (0.0..=1.0).contains(&self.top_p),
            "top_p must be between 0 and 1, got {}",
            self.top_p
        );
        Ok(())
    }
}

impl Default for SamplerOptions {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

/// Terms whose exponent `(logit - top) / temperature` is below this are not summed: each is under
/// `e^-52 = 2.6e-23` of the top term, so all 200 058 of them together change a total (at least 1)
/// by under `5e-18`, less than one unit in the last place of the sum itself.
const EXPONENT_FLOOR: f64 = -52.0;

/// Slack of the mass a selected head must hold beyond the mass it is selected for, so that the
/// rounding of the per-bin sums (about 1e-13) can never leave the head short.
const HEAD_MARGIN: f64 = 1e-9;

/// Binary exponent field of a weight in `(0, 1]`: its bin, 0 ..= 1023.
const BINS: usize = 1024;

fn bin_of(weight: f64) -> usize {
    (weight.to_bits() >> 52) as usize & (BINS - 1)
}

/// Logit counts from which the pass over all weights runs on [`WEIGH_PARTS`] threads (about 5 ns
/// per exponential, so 200 058 of them take 1 ms on one).
const PARALLEL_FROM: usize = 1 << 15;
/// Fixed (not the core count): the order of the additions, hence the total, must not depend on the
/// machine.
const WEIGH_PARTS: usize = 4;

/// The weights of one slice of the logits: their sum and, per bin, the mass.
struct Weighed {
    total: f64,
    bins: [f64; BINS],
}

impl Weighed {
    fn of(logits: &[f32], top: f64, inverse_temperature: f64) -> Self {
        let mut weighed = Self {
            total: 0.0,
            bins: [0.0; BINS],
        };
        for &logit in logits {
            // A NaN logit (a blown-up state) has no probability, and the comparison also skips NaN
            // exponents (an infinite top logit minus itself).
            let exponent = (f64::from(logit) - top) * inverse_temperature;
            if exponent >= EXPONENT_FLOOR {
                let weight = exponent.exp();
                weighed.total += weight;
                weighed.bins[bin_of(weight)] += weight;
            }
        }
        weighed
    }
}

pub struct Sampler {
    options: SamplerOptions,
    rng: Rng,
    /// The head of the last draw; kept between draws so a token allocates nothing.
    head: Vec<(usize, f64)>,
}

impl Sampler {
    pub fn new(options: SamplerOptions) -> Self {
        Self {
            rng: Rng::new(options.seed),
            options,
            head: Vec::new(),
        }
    }

    /// Whether [`Sampler::sample`] needs the logits (otherwise the engine's arg-max will do).
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // deliberate: NaN is not positive
    pub fn is_greedy(&self) -> bool {
        // Not `<= 0.0`: a NaN temperature must not select the sampling branch.
        !(self.options.temperature > 0.0)
    }

    /// Draws a token id from `logits`.
    ///
    /// The distribution is softmax(logits / temperature) restricted to the smallest set of most
    /// probable tokens (ties: lowest id first) whose mass reaches `top_p`, drawn by inverse CDF
    /// over that set in descending order. Only the head of the descending order that the draw
    /// can reach is sorted: the weights are binned by binary exponent, the bins from the top are
    /// added until they hold the mass the draw needs, and the tokens of those bins (usually a few
    /// dozen of 200 058) are collected and sorted. The head is a true prefix of the full order, so
    /// the walk over it is the walk over the full sorted list; what differs from sorting everything
    /// is only the order in which the terms of the total are added (its last bits) and the terms
    /// below [`EXPONENT_FLOOR`], both under 1e-15 of the total, which moves a draw only when it
    /// falls within that distance of a boundary between two tokens.
    pub fn sample(&mut self, logits: &[f32]) -> usize {
        if self.is_greedy() {
            return argmax(logits);
        }
        let inverse_temperature = 1.0 / f64::from(self.options.temperature);
        let top = f64::from(logits[argmax(logits)]);

        let mut parts = if logits.len() >= PARALLEL_FROM {
            let slice_len = logits.len().div_ceil(WEIGH_PARTS);
            std::thread::scope(|scope| {
                let handles: Vec<_> = logits
                    .chunks(slice_len)
                    .map(|slice| scope.spawn(move || Weighed::of(slice, top, inverse_temperature)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("the weighing threads do not panic"))
                    .collect::<Vec<_>>()
            })
        } else {
            vec![Weighed::of(logits, top, inverse_temperature)]
        };
        let mut weighed = parts.remove(0);
        for part in &parts {
            weighed.total += part.total;
            for (sum, add) in weighed.bins.iter_mut().zip(&part.bins) {
                *sum += add;
            }
        }
        let total = weighed.total;
        if !(total > 0.0 && total.is_finite()) {
            // Nothing usable (all NaN, or an infinite top logit): the arg-max is all there is.
            return argmax(logits);
        }

        let nucleus_is_everything = self.options.top_p >= 1.0;
        let budget = f64::from(self.options.top_p).clamp(f64::MIN_POSITIVE, 1.0) * total;
        let unit = self.rng.next_unit();
        // The mass the head must hold: the whole nucleus, or (when the nucleus is everything)
        // just the distance the draw walks.
        let needed = (if nucleus_is_everything {
            unit * total
        } else {
            budget
        }) * (1.0 + HEAD_MARGIN);
        let mut held = 0.0;
        let mut lowest_bin = 0;
        for bin in (0..BINS).rev() {
            held += weighed.bins[bin];
            if held >= needed {
                lowest_bin = bin;
                break;
            }
        }

        // The tokens of the head: weights in bin `lowest_bin` or above, i.e. exponent at least
        // `(lowest_bin - 1023) ln 2`; the cheap test on the exponent comes first (with slack for
        // its rounding), the exact one on the bin second.
        let bound =
            ((lowest_bin as f64 - 1023.0) * std::f64::consts::LN_2 - 1e-9).max(EXPONENT_FLOOR);
        self.head.clear();
        for (id, &logit) in logits.iter().enumerate() {
            let exponent = (f64::from(logit) - top) * inverse_temperature;
            if exponent >= bound {
                let weight = exponent.exp();
                if bin_of(weight) >= lowest_bin {
                    self.head.push((id, weight));
                }
            }
        }
        let head = &mut self.head;
        head.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        // The smallest prefix of the sorted distribution whose mass reaches top_p.
        let cut = if nucleus_is_everything {
            head.len()
        } else {
            let mut kept = 0.0;
            head.iter()
                .position(|c| {
                    kept += c.1;
                    kept >= budget
                })
                .map_or(head.len(), |p| p + 1)
        };
        let mass = if nucleus_is_everything {
            total
        } else {
            head[..cut].iter().map(|c| c.1).sum::<f64>()
        };
        let mut draw = unit * mass;
        for &(id, weight) in &head[..cut] {
            if draw < weight {
                return id;
            }
            draw -= weight;
        }
        head[cut - 1].0
    }
}

/// Index of the largest value; the lowest index wins ties, like the GPU kernel. NaNs are never
/// the largest (an all-NaN slice gives 0).
pub fn argmax(values: &[f32]) -> usize {
    // Two passes that the compiler turns into vector code (the maximum ignores NaNs; a single
    // pass with an indexed comparison is 15 times slower on 200 058 logits).
    let largest = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    values.iter().position(|&v| v == largest).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_first_maximum() {
        let mut sampler = Sampler::new(SamplerOptions::default());
        assert_eq!(sampler.sample(&[1.0, 5.0, 5.0, 2.0]), 1);
    }

    #[test]
    fn same_seed_same_draws() {
        let options = SamplerOptions {
            temperature: 1.0,
            top_p: 0.95,
            seed: 7,
        };
        let logits: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        let draw = |options| {
            let mut s = Sampler::new(options);
            (0..20).map(|_| s.sample(&logits)).collect::<Vec<_>>()
        };
        assert_eq!(draw(options), draw(options));
    }

    #[test]
    fn top_p_keeps_only_the_nucleus() {
        // Token 2 holds more than 90 % of the mass, so top_p = 0.9 can only draw it.
        let logits = [0.0, 0.0, 6.0, 0.0];
        let mut sampler = Sampler::new(SamplerOptions {
            temperature: 1.0,
            top_p: 0.9,
            seed: 1,
        });
        assert!((0..200).all(|_| sampler.sample(&logits) == 2));
    }

    fn sampling(seed: u64) -> Sampler {
        Sampler::new(SamplerOptions {
            temperature: 1.0,
            top_p: 1.0,
            seed,
        })
    }

    #[test]
    fn a_nan_temperature_is_rejected_and_never_samples() {
        for temperature in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5] {
            let options = SamplerOptions {
                temperature,
                ..SamplerOptions::default()
            };
            assert!(options.validate().is_err(), "{temperature}");
        }
        for top_p in [f32::NAN, f32::INFINITY, -0.1, 1.5] {
            let options = SamplerOptions {
                top_p,
                ..SamplerOptions::default()
            };
            assert!(options.validate().is_err(), "{top_p}");
        }
        assert!(SamplerOptions::default().validate().is_ok());
        // Whatever slips through is greedy, not a draw from NaN weights.
        let sampler = Sampler::new(SamplerOptions {
            temperature: f32::NAN,
            ..SamplerOptions::default()
        });
        assert!(sampler.is_greedy());
    }

    #[test]
    fn nan_logits_are_skipped() {
        let mut sampler = sampling(5);
        let logits = [f32::NAN, 1.0, 3.0, f32::NAN, 2.0];
        for _ in 0..200 {
            let id = sampler.sample(&logits);
            assert!([1, 2, 4].contains(&id), "drew {id}");
        }
        // The first logit being NaN used to make every weight NaN.
        assert_eq!(argmax(&logits), 2);
        assert_eq!(sampler.sample(&[f32::NAN; 4]), 0);
        assert!(sampler.sample(&[f32::NAN, f32::INFINITY, 1.0]) == 1);
    }

    #[test]
    fn low_temperature_approaches_greedy() {
        let logits = [1.0, 1.5, 0.5];
        let mut sampler = Sampler::new(SamplerOptions {
            temperature: 0.01,
            top_p: 1.0,
            seed: 3,
        });
        assert!((0..200).all(|_| sampler.sample(&logits) == 1));
    }

    /// The sampler before the head selection (a full sort of every candidate), as the oracle.
    fn sample_by_full_sort(options: SamplerOptions, rng: &mut Rng, logits: &[f32]) -> usize {
        let inverse_temperature = 1.0 / f64::from(options.temperature);
        let top = f64::from(logits[argmax(logits)]);
        let mut candidates: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .map(|(id, &l)| (id, ((f64::from(l) - top) * inverse_temperature).exp()))
            .filter(|c| !c.1.is_nan())
            .collect();
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let total: f64 = candidates.iter().map(|c| c.1).sum();
        if !(total > 0.0 && total.is_finite()) {
            return argmax(logits);
        }
        let budget = f64::from(options.top_p).clamp(f64::MIN_POSITIVE, 1.0) * total;
        let mut kept = 0.0;
        let cut = candidates
            .iter()
            .position(|c| {
                kept += c.1;
                kept >= budget
            })
            .map_or(candidates.len(), |p| p + 1);
        let mut draw = rng.next_unit() * candidates[..cut].iter().map(|c| c.1).sum::<f64>();
        for &(id, weight) in &candidates[..cut] {
            if draw < weight {
                return id;
            }
            draw -= weight;
        }
        candidates[cut - 1].0
    }

    /// Logits shaped like the model's: soft-capped at 30, a few dozen near the top, the rest far
    /// below, with ties (equal logits) and a few NaNs.
    fn model_like_logits(vocab: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let mut logits: Vec<f32> = (0..vocab)
            .map(|_| (-30.0 + 22.0 * rng.next_unit().powf(0.6)) as f32)
            .collect();
        for (rank, l) in logits.iter_mut().take(24).enumerate() {
            *l = 28.0 - rank as f32 * 0.45 * (rng.next_unit() as f32 + 0.5);
        }
        if vocab > 100 {
            logits[30] = logits[31]; // a tie
            logits[40] = logits[3];
            if seed.is_multiple_of(3) {
                logits[77] = f32::NAN;
            }
        }
        logits
    }

    #[test]
    fn head_selection_draws_the_token_a_full_sort_draws() {
        let mut compared = 0;
        for (vocab, temperature, top_p) in [
            (200_058, 0.7, 0.95),
            (200_058, 1.0, 1.0),
            (200_058, 1.0, 0.9),
            (200_058, 0.3, 1.0),
            (200_058, 2.0, 1.0),
            (200_058, 2.0, 0.999),
            (200_058, 1.5, 0.05),
            (200_058, 1.0, 0.0),
            (5_000, 1.0, 1.0),
            (5_000, 0.8, 0.5),
            (50, 1.0, 1.0),
            (50, 5.0, 0.99),
            (2, 1.0, 0.5),
            (1, 1.0, 1.0),
        ] {
            let options = SamplerOptions {
                temperature,
                top_p,
                seed: 11,
            };
            let mut sampler = Sampler::new(options);
            let mut oracle = Rng::new(options.seed);
            for round in 0..(if vocab > 10_000 { 30 } else { 600 }) {
                let logits = model_like_logits(vocab, round);
                let fast = sampler.sample(&logits);
                let slow = sample_by_full_sort(options, &mut oracle, &logits);
                assert_eq!(
                    fast, slow,
                    "vocab {vocab} T {temperature} top_p {top_p} round {round}"
                );
                compared += 1;
            }
        }
        assert!(compared > 2500);
    }

    #[test]
    fn many_draws_from_one_distribution_match_a_full_sort() {
        // One distribution, hundreds of draws: every boundary of the cumulative distribution
        // gets probed, including the deep tail (top_p = 1 draws near 1 walk past the head).
        let logits = model_like_logits(200_058, 1);
        for (temperature, top_p) in [(1.0, 1.0), (0.7, 1.0), (1.3, 0.97), (3.0, 1.0)] {
            let options = SamplerOptions {
                temperature,
                top_p,
                seed: 5,
            };
            let mut sampler = Sampler::new(options);
            let mut oracle = Rng::new(options.seed);
            for draw in 0..700 {
                assert_eq!(
                    sampler.sample(&logits),
                    sample_by_full_sort(options, &mut oracle, &logits),
                    "T {temperature} top_p {top_p} draw {draw}"
                );
            }
        }
    }

    /// `cargo test --release --lib sample_time -- --ignored --nocapture`: microseconds per draw.
    #[test]
    #[ignore = "timing probe"]
    fn sample_time() {
        let logits = model_like_logits(200_058, 1);
        for (temperature, top_p) in [(0.7, 1.0), (0.7, 0.95), (1.0, 1.0), (1.0, 0.9)] {
            let mut sampler = Sampler::new(SamplerOptions {
                temperature,
                top_p,
                seed: 9,
            });
            let started = std::time::Instant::now();
            for _ in 0..200 {
                std::hint::black_box(sampler.sample(std::hint::black_box(&logits)));
            }
            println!(
                "T {temperature} top_p {top_p}: {:?} per draw",
                started.elapsed() / 200
            );
        }
        let started = std::time::Instant::now();
        for _ in 0..200 {
            std::hint::black_box(argmax(std::hint::black_box(&logits)));
        }
        println!("argmax: {:?}", started.elapsed() / 200);
    }

    #[test]
    fn argmax_edge_cases() {
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(argmax(&[f32::NAN, f32::NEG_INFINITY]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 3]), 0);
        assert_eq!(
            argmax(&[1.0, f32::NAN, 7.0, 7.0, f32::INFINITY, f32::INFINITY]),
            4
        );
        assert_eq!(argmax(&[-3.0, -1.0, -1.0]), 1);
        let mut long = vec![0.0f32; 200_058];
        long[199_999] = 2.0;
        long[123_456] = 2.0;
        assert_eq!(argmax(&long), 123_456);
    }
}
