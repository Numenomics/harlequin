//! Contract tests every method must pass on every posterior.

use super::*;

fn keys() -> Vec<&'static str> {
    samplers::METHOD_KEYS.to_vec()
}

fn targets() -> Vec<&'static str> {
    ALL_TARGETS.iter().map(|t| t.key()).collect()
}

/// Run a check on every method, one thread each. A panic in any of them fails the test.
fn each_method(check: impl Fn(&'static str) + Sync) {
    std::thread::scope(|s| {
        for m in keys() {
            let check = &check;
            s.spawn(move || check(m));
        }
    });
}

#[test]
fn every_method_runs_on_every_target() {
    each_method(|m| {
        for t in targets() {
            let mut e = Engine::new(t, 1, m, 42, f64::NAN, f64::NAN);
            assert_eq!(e.method(), m);
            check_narration(&e, m, t);
            for i in 0..40 {
                let before = e.sample_count();
                if e.step_draws(1) == 0 {
                    // A method may refuse a posterior (INLA needs a positive-definite latent
                    // precision); it must then say so and stop, not invent draws.
                    assert!(e.sampler.halted(), "{m} on {t}: draw {i} did not complete");
                    assert_eq!(e.sample_count(), before, "{m} on {t}: halted but kept drawing");
                    break;
                }
                assert!(e.sample_count() > before, "{m} on {t}: draw {i} published no sample");
                check_narration(&e, m, t);
            }
            check_narration(&e, m, t);
            let xyw = e.samples(5000);
            assert!(!xyw.is_empty() || e.sampler.halted(), "{m} on {t}: no samples");
            assert!(xyw.iter().all(|v| v.is_finite()), "{m} on {t}: non-finite sample");
            // A method that refuses a posterior outright may stop before its first evaluation.
            assert!(e.evals() > 0.0 || e.sampler.halted(), "{m} on {t}: no evaluations counted");
            assert!(e.ess().is_finite() && e.ess() >= 0.0, "{m} on {t}: bad ESS");
            let ops = e.scene();
            let _ = e.scene_labels();
            assert!(ops.iter().all(|v| v.is_finite()), "{m} on {t}: non-finite scene");
            check_scene_layout(&ops, m, t);
            assert!(!e.phase_label().is_empty());
            let tv = e.tv_to_truth();
            assert!((0.0..=1.0).contains(&tv), "{m} on {t}: tv {tv}");
        }
    });
}

/// The page prints these strings as they are, so none may be empty or carry a raw NaN.
fn check_narration(e: &Engine, m: &str, t: &str) {
    let text = e.narration();
    let mut records = text.split('\u{1e}');
    let head: Vec<_> = records.next().unwrap().split('\u{1f}').collect();
    assert_eq!(head.len(), 3, "{m} on {t}: narration head {head:?}");
    assert!(head.iter().all(|s| !s.trim().is_empty()), "{m} on {t}: empty narration {head:?}");
    for r in records {
        let pair: Vec<_> = r.split('\u{1f}').collect();
        assert!(pair.len() == 2 && pair.iter().all(|s| !s.is_empty()), "{m} on {t}: bad fact {r:?}");
    }
    assert!(!text.contains("NaN"), "{m} on {t}: {text}");
    let chart = e.narration_chart();
    let (head, width) = [(1, 1), (2, 2), (1, 2), (1, 1)][chart[0] as usize];
    assert!(chart.len() >= head && (chart.len() - head) % width == 0, "{m} on {t}: bad chart");
    assert!(chart.iter().all(|v| v.is_finite()), "{m} on {t}: non-finite chart {chart:?}");
}

/// Back in the page replays a run from its seed and stops one micro-step earlier.
#[test]
fn a_replay_repeats_every_step() {
    each_method(|m| {
        let mut a = Engine::new("banana", 1, m, 9, f64::NAN, f64::NAN);
        let mut b = Engine::new("banana", 1, m, 9, f64::NAN, f64::NAN);
        for _ in 0..57 {
            a.step_micro();
            b.step_micro();
            assert_eq!(a.scene(), b.scene(), "{m}: scenes differ");
            assert_eq!(a.narration(), b.narration(), "{m}: narration differs");
        }
        assert_eq!(a.samples(100_000), b.samples(100_000), "{m}: draws differ");
        assert_eq!(a.evals(), b.evals(), "{m}: evaluation counts differ");
    });
}

fn check_scene_layout(ops: &[f64], m: &str, t: &str) {
    let mut i = 0;
    while i < ops.len() {
        assert!(i + 6 <= ops.len(), "{m} on {t}: truncated header");
        let op = ops[i] as u32;
        assert!((1..=11).contains(&op), "{m} on {t}: unknown op {op}");
        let n = ops[i + 5] as usize;
        i += 6 + n;
    }
    assert_eq!(i, ops.len(), "{m} on {t}: payload overrun");
}

#[test]
fn micro_steps_and_draws_agree() {
    each_method(|m| {
        let mut a = Engine::new("banana", 1, m, 7, f64::NAN, f64::NAN);
        let mut b = Engine::new("banana", 1, m, 7, f64::NAN, f64::NAN);
        let mut completed = 0;
        let mut guard = 0;
        while completed < 15 && guard < 200_000 {
            if a.step_micro() {
                completed += 1;
            }
            guard += 1;
        }
        assert_eq!(completed, 15, "{m}: micro-steps never completed 15 draws");
        assert_eq!(b.step_draws(15), 15);
        assert_eq!(a.samples(100_000), b.samples(100_000), "{m}: draws differ");
        assert_eq!(a.evals(), b.evals(), "{m}: evaluation counts differ");
    });
}

#[test]
fn methods_approach_the_posterior_on_banana() {
    each_method(|m| {
        let mut e = Engine::new("banana", 1, m, 3, f64::NAN, f64::NAN);
        let mut guard = 0;
        while e.sample_count() < 1500 && guard < 3000 {
            e.step_draws(1);
            guard += 1;
        }
        let tv = e.tv_to_truth();
        // Random-walk Metropolis mixes slowly; INLA is a Laplace mixture polished by importance
        // weights, which stays visibly off on a curved valley. Both still have to get close.
        let ceiling = match m {
            "rwm" => 0.45,
            "inla" => 0.5,
            // Spends most of its time on high ground by design, so few of the 1,500 states carry
            // weight. `weights_recover_the_mode_masses` checks that it converges.
            "flat_histogram" => 0.55,
            _ => 0.35,
        };
        assert!(tv < ceiling, "{m}: TV to truth {tv:.3} after {} samples", e.sample_count());
    });
}

#[test]
fn surfaces_keep_the_viewport_and_follow_visible_tails() {
    let n = 101;
    for id in [TargetId::Banana, TargetId::Funnel, TargetId::Bod, TargetId::FourModes] {
        let grid = surface_grid(id.key(), 1, n);
        let (values, bounds) = grid.split_at(n * n);
        let original = Target::new(id, 1).bounds();
        assert_eq!(bounds.len(), 4);
        for axis in [0, 2] {
            assert!(bounds[axis] <= original[axis]);
            assert!(bounds[axis + 1] >= original[axis + 1]);
        }
        assert!(values.contains(&0.));
        for i in 0..n {
            for j in [i, i * n, i * n + n - 1, n * (n - 1) + i] {
                assert!(values[j] < -6., "{id:?} touches edge at {j}");
            }
        }
    }
}
