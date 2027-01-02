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
        assert!((1..=14).contains(&op), "{m} on {t}: unknown op {op}");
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

/// Geometry that tiles or crosses parameter space must reach every edge of the 3D surface. It
/// used to stop at the 2D viewport, which left a cropped box in the middle of the surface.
/// (Laguerre edges need not reach every side; `laguerre_sdot` checks them exactly.)
#[test]
fn space_filling_geometry_covers_the_surface() {
    use crate::scene::{flag, op};
    for t in ["funnel", "banana", "student_t", "four_modes", "crossing_traces"] {
        let d = Target::new(TargetId::from_key(t).unwrap(), 1).domain();
        for m in ["crown_os", "fermi_sea", "levy_curl", "inla"] {
            let mut e = Engine::new(t, 1, m, 3, f64::NAN, f64::NAN);
            e.step_draws(1);
            let ops = e.scene();
            let mut reach = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
            let mut i = 0;
            while i < ops.len() {
                let (kind, flags, n) = (ops[i] as u32, ops[i + 4] as u32, ops[i + 5] as usize);
                if m == "fermi_sea" && kind == op::RASTER && n >= 6 {
                    let b = &ops[i + 6..i + 10];
                    reach = [reach[0].min(b[0]), reach[1].max(b[1]), reach[2].min(b[2]), reach[3].max(b[3])];
                    i += 6 + n;
                    continue;
                }
                let stride = match (m, kind) {
                    ("crown_os", op::RECT) | ("levy_curl", op::SEGS) => 2,
                    ("fermi_sea", op::WDOTS) => 3,
                    ("inla", op::PATH) if flags & flag::SLICE != 0 => 2,
                    _ => 0,
                };
                if stride > 0 {
                    for p in ops[i + 6..i + 6 + n].chunks_exact(stride) {
                        reach = [reach[0].min(p[0]), reach[1].max(p[0]), reach[2].min(p[1]), reach[3].max(p[1])];
                    }
                }
                i += 6 + n;
            }
            // Tile centres and field arrows stop up to a cell short of the edge.
            let slack = if matches!(m, "fermi_sea" | "levy_curl") { 0.12 } else { 1e-6 };
            for side in 0..4 {
                // An INLA slice crosses one axis and sits at one value on the other.
                if m == "inla" && side / 2 == usize::from(t == "funnel") {
                    continue;
                }
                let axis = 2 * (side / 2);
                let gap = if side % 2 == 0 { reach[side] - d[side] } else { d[side] - reach[side] };
                assert!(gap <= slack * (d[axis + 1] - d[axis]), "{m} on {t}: side {side} of {d:?}, reached {reach:?}");
            }
        }
    }
}

#[test]
fn draw_epoch_advances_only_on_draw_or_weight_mutations() {
    // Markov sampler: trajectory micro-steps do not bump draw_epoch until a draw completes.
    let mut hmc = Engine::new("banana", 1, "hmc", 42, 0.16, 12.0);
    let e0 = hmc.draw_epoch();
    assert_eq!(e0, 0.0);
    assert!(!hmc.step_micro());
    assert_eq!(hmc.draw_epoch(), e0, "leapfrog substep must not bump draw_epoch");
    assert_eq!(hmc.step_draws(1), 1);
    assert!(hmc.draw_epoch() > e0, "completing a draw must bump draw_epoch");

    // Weighted sampler: in-place rescaling when a new larger weight arrives must bump both
    // draw_epoch and draw_rewrite_epoch.
    let mut d = crate::core::Draws::new(crate::core::DrawKind::Weighted);
    let mut reference = f64::NEG_INFINITY;
    crate::samplers::weights::push_log_weighted(&mut d, &mut reference, [0.0, 0.0], 1.0);
    let before_rescale = d.epoch();
    let before_rewrite = d.rewrite_epoch();
    crate::samplers::weights::push_log_weighted(&mut d, &mut reference, [1.0, 0.0], 3.0);
    assert!(
        d.epoch() > before_rescale,
        "in-place weight rescaling must bump draw_epoch"
    );
    assert!(
        d.rewrite_epoch() > before_rewrite,
        "in-place weight rescaling must bump draw_rewrite_epoch"
    );
    // Plain Markov append bumps draw_epoch without bumping draw_rewrite_epoch.
    let rw_before = hmc.draw_rewrite_epoch();
    assert_eq!(hmc.step_draws(1), 1);
    assert_eq!(hmc.draw_rewrite_epoch(), rw_before);
}

#[test]
fn narrate_step_matches_narration_and_chart_exactly() {
    for m in ["hmc", "smc", "flat_histogram", "att_psm", "cascade_v08"] {
        let mut e = Engine::new("banana", 1, m, 17, f64::NAN, f64::NAN);
        e.step_draws(2);
        let expected_text = e.narration();
        let expected_chart = e.narration_chart();
        let combined_text = e.narrate_step();
        let combined_chart = e.take_narration_chart();
        assert_eq!(combined_text, expected_text, "{m}: narration text mismatch");
        assert_eq!(combined_chart, expected_chart, "{m}: narration chart mismatch");
    }
}

#[test]
fn refit_params_preserves_frozen_pilot_for_live_sliders() {
    // Non-live method returns false cleanly.
    let mut hmc = Engine::new("banana", 1, "hmc", 7, 0.16, 12.0);
    hmc.step_draws(2);
    assert!(!hmc.refit_params(0.2, 8.0));

    // Before pilot completes, live methods fall back cleanly (return false).
    let mut early = Engine::new("four_modes", 1, "att_psm", 7, 3.14, 0.08);
    early.step_micro();
    assert!(!early.refit_params(1.5, 0.08));

    // Once pilot is frozen, all four live-slider methods preserve pilot evaluations (0 new oracle evals)
    // and keep drawing cleanly under the new parameters.
    for (method, target, p_init, p_new) in [
        ("att_psm", "four_modes", [3.14, 0.08], [1.2, 0.08]),
        ("att_psm", "four_modes", [3.14, 0.08], [2.1, 0.15]),
        ("beckmann_coulomb", "four_modes", [3.0, 0.15], [4.5, 0.25]),
        ("litho_ilt", "banana", [0.4, 20.0], [0.4, 30.0]),
        ("litho_ilt", "banana", [0.4, 20.0], [0.6, 10.0]),
        ("smo_sadp", "banana", [0.55, 0.7], [1.1, 0.5]),
    ] {
        let mut e = Engine::new(target, 1, method, 1710, p_init[0], p_init[1]);
        assert_eq!(e.step_draws(1), 1, "{method}");
        let evals_before = e.evals();
        assert!(e.refit_params(p_new[0], p_new[1]), "{method} should refit in-place");
        assert_eq!(
            e.evals(),
            evals_before,
            "{method}: refit_params must preserve frozen pilot with 0 new oracle evals"
        );
        assert_eq!(e.sample_count(), 0, "{method}: refit clears stale draws");
        assert_eq!(e.step_draws(2), 2, "{method}: sampling must resume cleanly after refit");
        assert!(e.samples(100).iter().all(|v| v.is_finite()), "{method}");
        let ops = e.scene();
        check_scene_layout(&ops, method, target);
    }
}

/// Stepping -> refit_params -> stepping 5 more micro-steps -> clicking Back (replaying a fresh
/// Engine from the same seed with the new params to `micro_steps() - 1`) must reproduce the exact
/// `step_4` state bit-for-bit across all four live-slider samplers.
#[test]
fn back_replay_after_refit_params_matches_fresh_engine_bit_for_bit() {
    for (method, target, p_init, p_new) in [
        ("att_psm", "four_modes", [3.14, 0.08], [1.2, 0.08]),
        ("att_psm", "four_modes", [3.14, 0.08], [2.1, 0.15]),
        ("beckmann_coulomb", "four_modes", [3.0, 0.15], [4.5, 0.25]),
        ("litho_ilt", "banana", [0.4, 20.0], [0.4, 30.0]),
        ("litho_ilt", "banana", [0.4, 20.0], [0.6, 10.0]),
        ("smo_sadp", "banana", [0.55, 0.7], [1.1, 0.5]),
    ] {
        let mut e = Engine::new(target, 1, method, 1710, p_init[0], p_init[1]);
        assert_eq!(e.step_draws(3), 3, "{method}");
        assert!(e.refit_params(p_new[0], p_new[1]), "{method}");
        for _ in 0..4 {
            e.step_micro();
        }
        let expected_samples = e.samples(10_000);
        let expected_scene = e.scene();
        let expected_narration = e.narration();
        let expected_count = e.sample_count();
        // Take a 5th micro-step, then simulate Back: replay a fresh Engine to `micro_steps() - 1`.
        e.step_micro();
        let target_step = e.micro_steps() as u64 - 1;
        let mut replay = Engine::new(target, 1, method, 1710, p_new[0], p_new[1]);
        while (replay.micro_steps() as u64) < target_step {
            replay.step_micro();
        }
        assert_eq!(replay.sample_count(), expected_count, "{method}: draw count mismatch after Back");
        assert_eq!(replay.samples(10_000), expected_samples, "{method}: samples mismatch after Back");
        assert_eq!(replay.scene(), expected_scene, "{method}: scene mismatch after Back");
        assert_eq!(replay.narration(), expected_narration, "{method}: narration mismatch after Back");
    }
}

#[test]
fn cached_pareto_k_matches_direct_pareto_k_on_cadence() {
    use crate::samplers::weights::{pareto_k, CachedParetoK};
    let mut rng = Rng::new(123);
    let mut lw = Vec::new();
    let mut cache = CachedParetoK::default();
    for i in 1..=256 {
        lw.push(-0.4 * rng.uniform().ln());
        cache.update(&lw);
        if i == 64 || i == 128 || i == 192 || i == 256 {
            assert_eq!(cache.get(), pareto_k(&lw), "mismatch at n={i}");
        }
    }
}

#[test]
fn curated_sampler_roster_matches_expected() {
    let keys = samplers::METHOD_KEYS;
    assert_eq!(keys.len(), 37, "expected 37 curated samplers, got {}", keys.len());
    for kept in [
        "fermi_sea",
        "litho_ilt",
        "mams",
        "kelvin_mobius",
        "bohmian_pilot_wave",
        "physarum_slime_mold",
        "ring_polymer",
        "lorentz_magnetic_hmc",
        "romanesco_phyllotaxis",
        "breathing_mass_barostat",
        "quark_chromodynamics",
        "zonotope_cftp",
        "lifted_ecmc_wolff_cluster",
        "ald_ale_conformal_shells",
    ] {
        assert!(keys.contains(&kept), "required sampler {kept} missing from METHOD_KEYS");
    }
    let o = Oracle::new(Target::new(TargetId::Banana, 1));
    let mut rng = Rng::new(1);
    for removed in ["cascade_v04", "mbar", "speculative", "psis_is", "teleport"] {
        assert!(!keys.contains(&removed), "removed sampler {removed} still in METHOD_KEYS");
        assert!(
            samplers::build(removed, &o, [f64::NAN, f64::NAN], &mut rng).is_none(),
            "samplers::build must not construct removed sampler {removed}"
        );
    }
}

const TOP10_SHOWCASES: &[&str] = &[
    "bohmian_pilot_wave",
    "physarum_slime_mold",
    "ring_polymer",
    "lorentz_magnetic_hmc",
    "romanesco_phyllotaxis",
    "breathing_mass_barostat",
    "quark_chromodynamics",
    "zonotope_cftp",
    "lifted_ecmc_wolff_cluster",
    "ald_ale_conformal_shells",
];

#[test]
fn top10_showcases_emit_distinct_scene_geometry_across_standard_targets() {
    for &method in TOP10_SHOWCASES {
        for target in ["banana", "four_modes", "funnel", "student_t"] {
            let mut e = Engine::new(target, 1, method, 42, f64::NAN, f64::NAN);
            assert_eq!(e.step_draws(5), 5, "{method} on {target}: failed to produce 5 draws");
            assert!(e.sample_count() >= 5, "{method} on {target}: sample_count {}", e.sample_count());
            let ops = e.scene();
            assert!(!ops.is_empty(), "{method} on {target}: empty scene");
            assert!(ops.iter().all(|v| v.is_finite()), "{method} on {target}: non-finite scene");
            check_scene_layout(&ops, method, target);
        }
    }
}

#[test]
fn back_replay_is_bit_exact_for_all_top10_showcases() {
    std::thread::scope(|s| {
        for &method in TOP10_SHOWCASES {
            s.spawn(move || {
                for target in ["banana", "four_modes"] {
                    let mut live = Engine::new(target, 1, method, 1710, f64::NAN, f64::NAN);
                    for cp in [1u64, 5, 18, 45] {
                        while (live.micro_steps() as u64) < cp {
                            live.step_micro();
                        }
                        let expected_samples = live.samples(10_000);
                        let expected_scene = live.scene();
                        let expected_narration = live.narration();
                        let expected_evals = live.evals();

                        // Advance one more micro-step and simulate Back by replaying a fresh Engine to `cp`.
                        live.step_micro();
                        assert_eq!(live.micro_steps() as u64, cp + 1);

                        let mut replay = Engine::new(target, 1, method, 1710, f64::NAN, f64::NAN);
                        while (replay.micro_steps() as u64) < cp {
                            replay.step_micro();
                        }
                        assert_eq!(replay.samples(10_000), expected_samples, "{method}/{target}@{cp}: samples");
                        assert_eq!(replay.scene(), expected_scene, "{method}/{target}@{cp}: scene");
                        assert_eq!(replay.narration(), expected_narration, "{method}/{target}@{cp}: narration");
                        assert_eq!(replay.evals(), expected_evals, "{method}/{target}@{cp}: evals");
                    }
                }
            });
        }
    });
}

#[test]
fn mams_engine_emits_curved_orbits_with_rolling_marble() {
    use crate::scene::{flag, op};
    for target in ["banana", "funnel", "donut"] {
        let mut e = Engine::new(target, 1, "mams", 42, f64::NAN, f64::NAN);
        let mut max_verts = 0usize;
        let mut max_bend = 0.0f64;
        let mut saw_head = false;
        let mut saw_arrow = false;
        for _ in 0..160 {
            e.step_micro();
            let ops = e.scene();
            let mut i = 0;
            while i < ops.len() {
                let (kind, flags, n) = (ops[i] as u32, ops[i + 4] as u32, ops[i + 5] as usize);
                let payload = &ops[i + 6..i + 6 + n];
                if kind == op::HEAD && n == 4 {
                    saw_head = true;
                }
                if kind == op::ARROW {
                    saw_arrow = true;
                }
                if kind == op::PATH && (flags & flag::ROLL) != 0 && n >= 8 {
                    let verts = n / 2;
                    max_verts = max_verts.max(verts);
                    let p0 = [payload[0], payload[1]];
                    let pn = [payload[n - 2], payload[n - 1]];
                    let chord = (pn[0] - p0[0]).hypot(pn[1] - p0[1]);
                    if chord > 1e-3 {
                        for k in 1..verts - 1 {
                            let pk = [payload[2 * k], payload[2 * k + 1]];
                            let cross = ((pk[0] - p0[0]) * (pn[1] - p0[1]) - (pk[1] - p0[1]) * (pn[0] - p0[0])).abs();
                            max_bend = max_bend.max((cross / chord) / chord);
                        }
                    }
                }
                i += 6 + n;
            }
        }
        assert!(saw_head, "mams on {target}: never emitted rolling HEAD");
        assert!(saw_arrow, "mams on {target}: never emitted velocity ARROW");
        assert!(max_verts >= 4, "mams on {target}: expected >= 4 orbit vertices, got {max_verts}");
        assert!(
            max_bend > 0.015,
            "mams on {target}: expected curved non-collinear orbit, max bend = {max_bend:.5}"
        );
    }
}

#[test]
fn back_replay_is_bit_exact_for_mams_and_kelvin_mobius() {
    for (method, target, checkpoints) in [
        ("mams", "banana", &[1u64, 5, 14, 37][..]),
        ("mams", "funnel", &[1u64, 6, 20][..]),
        ("kelvin_mobius", "four_modes", &[10u64, 70, 120, 150][..]),
        ("kelvin_mobius", "funnel", &[10u64, 80, 130][..]),
    ] {
        let mut live = Engine::new(target, 1, method, 1710, f64::NAN, f64::NAN);
        for &cp in checkpoints {
            while (live.micro_steps() as u64) < cp {
                live.step_micro();
            }
            let expected_samples = live.samples(10_000);
            let expected_scene = live.scene();
            let expected_narration = live.narration();
            let expected_evals = live.evals();

            // Advance one more micro-step and simulate Back by replaying a fresh Engine to `cp`.
            live.step_micro();
            assert_eq!(live.micro_steps() as u64, cp + 1);

            let mut replay = Engine::new(target, 1, method, 1710, f64::NAN, f64::NAN);
            while (replay.micro_steps() as u64) < cp {
                replay.step_micro();
            }
            assert_eq!(replay.samples(10_000), expected_samples, "{method}/{target}@{cp}: samples");
            assert_eq!(replay.scene(), expected_scene, "{method}/{target}@{cp}: scene");
            assert_eq!(replay.narration(), expected_narration, "{method}/{target}@{cp}: narration");
            assert_eq!(replay.evals(), expected_evals, "{method}/{target}@{cp}: evals");
        }
    }
}
