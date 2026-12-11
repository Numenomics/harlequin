//! One isolated run of the 17-target release protocol. The parent owns timeouts.
use atlas_core::Engine;
use atlas_core::samplers::METHOD_KEYS;
use atlas_core::targets::{Target, TargetId};
use numenomics_vnext::target::FnTarget;
use numenomics_vnext::types::{InferenceOutcome, ModelInput};
use numenomics_vnext::{HardwareProfile, UserContract, infer};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;

const TRUTH_CELLS: usize = 20;
const LIMIT: usize = 1500;

fn truth_histogram(t: &Target) -> Vec<f64> {
    let b = t.bounds();
    let sub = 6;
    let n = TRUTH_CELLS * sub;
    let mut lps = vec![0.0; n * n];
    let mut m = f64::NEG_INFINITY;
    for iy in 0..n {
        for ix in 0..n {
            let x = b[0] + (ix as f64 + 0.5) / n as f64 * (b[1] - b[0]);
            let y = b[2] + (iy as f64 + 0.5) / n as f64 * (b[3] - b[2]);
            let lp = t.log_prob([x, y]);
            lps[iy * n + ix] = lp;
            if lp > m {
                m = lp;
            }
        }
    }
    let mut hist = vec![0.0; TRUTH_CELLS * TRUTH_CELLS];
    for iy in 0..n {
        for ix in 0..n {
            hist[(iy / sub) * TRUTH_CELLS + ix / sub] += (lps[iy * n + ix] - m).exp();
        }
    }
    let tot: f64 = hist.iter().sum();
    hist.iter().map(|h| h / tot).collect()
}

// Both methods use the same normalized viewport grid. Missing or invalid
// mass has no TV estimate. Never turn a failed run into a distance of 1.
fn score(t: &Target, points: impl Iterator<Item = (f64, f64, f64)>) -> Option<f64> {
    let b = t.bounds();
    let mut hist = [0.0; TRUTH_CELLS * TRUTH_CELLS];
    let mut total = 0.0;
    for (x, y, w) in points {
        if !(x.is_finite() && y.is_finite() && w.is_finite() && w >= 0.0) {
            return None;
        }
        let ix = ((x - b[0]) / (b[1] - b[0]) * TRUTH_CELLS as f64).floor();
        let iy = ((y - b[2]) / (b[3] - b[2]) * TRUTH_CELLS as f64).floor();
        if ix >= 0.0 && iy >= 0.0 && ix < TRUTH_CELLS as f64 && iy < TRUTH_CELLS as f64 {
            hist[iy as usize * TRUTH_CELLS + ix as usize] += w;
            total += w;
        }
    }
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let tv = 0.5
        * hist
            .iter()
            .zip(truth_histogram(t))
            .map(|(h, r)| (h / total - r).abs())
            .sum::<f64>();
    tv.is_finite().then_some(tv.min(1.0))
}

fn cascade(id: TargetId, seed: u32, epsilon: f64) -> Value {
    let t_lp = Target::new(id, 1);
    let t_gr = Target::new(id, 1);
    let target = FnTarget::new(
        2,
        move |x: &[f64]| t_lp.log_prob([x[0], x[1]]),
        move |x: &[f64], g: &mut [f64]| {
            g.copy_from_slice(&t_gr.grad_log_prob([x[0], x[1]]));
            t_gr.log_prob([x[0], x[1]])
        },
    );
    let cores = std::thread::available_parallelism().unwrap().get();
    let hw = HardwareProfile::multicore(1e-5, cores, 16, 1 << 16);
    let contract = UserContract {
        seed: seed.into(),
        epsilon,
        ..UserContract::default()
    };
    let t0 = Instant::now();
    let outcome = infer(&ModelInput::Opaque(Arc::new(target)), &hw, &contract);
    let time = t0.elapsed().as_secs_f64();
    let out = match outcome {
        Ok(o) => o,
        Err(e) => return json!({"status":"error","error":e.to_string(),"time_s":time,"draws":0}),
    };
    let res = out.result();
    let draws = if res.full_draws.is_empty() {
        &res.draws
    } else {
        &res.full_draws
    };
    let used = draws.len().min(LIMIT);
    let tv = score(
        &Target::new(id, 1),
        draws.iter().take(used).map(|d| (d[0], d[1], 1.0)),
    );
    let unresolved = match &out {
        InferenceOutcome::Completed(_) => &[][..],
        InferenceOutcome::Incomplete(i) => i.unresolved_claims.as_slice(),
    };
    json!({"status":if out.is_completed() {"ok"} else {"incomplete"},
        "time_s":time,"draws":draws.len(),"scored_draws":used,"tv":tv,"epsilon":epsilon,
        "max_rhat":res.diagnostics.rhat,"divs":res.diagnostics.divergences,
        "evals":res.diagnostics.n_evals,"route":res.route,"unresolved":unresolved})
}

fn baseline(id: TargetId, method: &str, seed: u32) -> Value {
    let key = if method == "cascade" {
        "cascade_v02"
    } else {
        method
    };
    assert!(METHOD_KEYS.contains(&key) && key != "cascade");
    let t0 = Instant::now();
    let mut engine = Engine::new(id.key(), 1, key, seed, f64::NAN, f64::NAN);
    for _ in 0..10_000 {
        if engine.sample_count() >= LIMIT as u32 || engine.step_draws(1) == 0 {
            break;
        }
    }
    let time = t0.elapsed().as_secs_f64();
    let draws = engine.sample_count();
    let points = engine.samples(draws);
    let weighted = engine.draw_kind() == 1;
    let tv = score(
        &Target::new(id, 1),
        points
            .as_chunks::<3>()
            .0
            .iter()
            .take(LIMIT)
            .map(|p| (p[0], p[1], if weighted { p[2] } else { 1.0 })),
    );
    json!({"status":if draws >= LIMIT as u32 {"ok"} else {"incomplete"},
        "time_s":time,"draws":draws,"scored_draws":(draws as usize).min(LIMIT),
        "tv":tv,"evals":engine.evals(),"route":key})
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [target, method, seed] = args.as_slice() else {
        panic!("expected TARGET METHOD SEED")
    };
    let id = TargetId::from_key(target).expect("unknown target");
    let seed = seed.parse().expect("expected u32 seed");
    let mut record = match method.as_str() {
        "vnext" => cascade(id, seed, 0.10),
        "vnext_eps004" => cascade(id, seed, 0.04),
        other => baseline(id, other, seed),
    };
    record["target"] = json!(target);
    record["method"] = json!(method);
    record["seed"] = json!(seed);
    println!("{record}");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grid_matches_atlas_and_rejects_empty_mass() {
        let t = Target::new(TargetId::Banana, 1);
        assert!(score(&t, std::iter::empty()).is_none());
        assert!(score(&t, [(0., 0., 0.)].into_iter()).is_none());
        assert!(score(&t, [(f64::NAN, 0., 1.)].into_iter()).is_none());
        for method in ["hmc", "jet_is"] {
            let mut e = Engine::new("banana", 1, method, 1, f64::NAN, f64::NAN);
            e.step_draws(200);
            let xyw = e.samples(e.sample_count());
            let tv = score(
                &t,
                xyw.as_chunks::<3>()
                    .0
                    .iter()
                    .map(|p| (p[0], p[1], if e.draw_kind() == 1 { p[2] } else { 1.0 })),
            )
            .unwrap();
            assert!((tv - e.tv_to_truth()).abs() < 1e-12);
        }
    }
}
