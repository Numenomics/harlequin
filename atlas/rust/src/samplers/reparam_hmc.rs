//! Paper 07: compiler reparameterization, then NUTS in the flat coordinates z. Engine-backed.
//!
//! 1. Where the atlas knows the model as a DAG (funnel and banana exactly),
//!    `numenomics_algo::compiler_reparam::analyze_dag` reads the white-box
//!    passes from it: non-centering for scale-location children, shearing for quadratic ridges.
//! 2. `fit_flattening_bijection` freezes the bijection θ = T(z): those passes, then affine
//!    whitening at the mode, kept only if the score-discrepancy gate ρ_aff allows it.
//! 3. Step NUTS on the flattened evaluator and map the endpoint back to θ.
use std::sync::Arc;

use crate::core::{at, DrawKind, Draws, Metric, Narration, Oracle, Phase, Sampler, Tone};
use crate::nmx::NutsChain;
use crate::nmx::{NmxTarget, OracleError};
use crate::rng::Rng;
use crate::scene::{flag, Ink, Scene};
use crate::targets::TargetId;
use crate::vendored::compiler_reparam::{
    analyze_dag, fit_flattening_bijection, CompilerDiagnostics, CompilerReparamConfig, DagNode, DistNode,
    FlattenedEvaluator, FlatteningBijection, ModelDag, ReparamPlan,
};
use numenomics_algo::nuts::NutsConfig;

const FIRST_WARMUP: usize = 200;
const TAIL: usize = 8;

/// The white-box model the atlas can declare for a target, and whether it is exact.
pub fn declared_dag(id: TargetId) -> Option<(ModelDag, bool)> {
    let node = |name: &str, i: usize, dist: DistNode| DagNode {
        name: name.into(),
        param_index: Some(i),
        dist,
    };
    let names = |a: &str, b: &str| vec![a.to_string(), b.to_string()];
    let built = match id {
        // log p = N(y; 0, 1.35) + N(x; 0, e^{y/2}): exactly a scale-location child.
        TargetId::Funnel => ModelDag::new(
            "funnel",
            2,
            names("x", "y"),
            vec![
                node("y", 1, DistNode::NormalFixed { loc: 0.0, scale: 1.35 }),
                node(
                    "x",
                    0,
                    DistNode::NormalScaleLocation {
                        loc_parent: None,
                        loc_offset: 0.0,
                        scale_parent: 1,
                        alpha: 0.5,
                        beta: 0.0,
                    },
                ),
            ],
        )
        .map(|d| (d, true)),
        // log p = N(x; 0, 1.6) + N(y; 0.45 (x² − 1), 0.35): exactly a quadratic ridge.
        TargetId::Banana => ModelDag::new(
            "banana",
            2,
            names("x", "y"),
            vec![
                node("x", 0, DistNode::NormalFixed { loc: 0.0, scale: 1.6 }),
                node(
                    "y",
                    1,
                    DistNode::NormalQuadraticRidge {
                        parent: 0,
                        quad_coeff: 0.45,
                        offset: -0.45,
                        scale: 0.35,
                    },
                ),
            ],
        )
        .map(|d| (d, true)),
        _ => return None,
    };
    built.ok()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Analyse,
    Fit,
    Sample,
    Failed,
}

pub struct ReparamHmc {
    id: TargetId,
    nuts: NutsConfig,
    stage: Stage,
    plan: Option<ReparamPlan>,
    exact_dag: bool,
    bij: Option<Arc<FlatteningBijection>>,
    diag: Option<CompilerDiagnostics>,
    /// Cached warped coordinate grid lines `(pts, width, alpha)` built once when `bij` freezes.
    cached_grid: Vec<(Vec<f64>, f64, f64)>,
    chain: NutsChain,
    /// The last few z draws, for the mapped segments.
    tail_z: Vec<[f64; 2]>,
    draws: Draws,
    error: Option<String>,
}

impl ReparamHmc {
    pub fn new(o: &Oracle, params: [f64; 2]) -> Self {
        let delta = if params[0].is_finite() {
            params[0].clamp(0.6, 0.95)
        } else {
            0.8
        };
        let depth = if params[1].is_finite() {
            params[1].clamp(2.0, 10.0) as usize
        } else {
            8
        };
        Self {
            id: o.target.id,
            nuts: NutsConfig {
                target_accept: delta,
                max_tree_depth: depth,
                ..NutsConfig::default()
            },
            stage: Stage::Analyse,
            plan: None,
            exact_dag: false,
            bij: None,
            diag: None,
            cached_grid: Vec::new(),
            chain: NutsChain::default(),
            tail_z: Vec::new(),
            draws: Draws::new(DrawKind::Markov),
            error: None,
        }
    }

    fn fail(&mut self, e: impl ToString) {
        self.error = Some(e.to_string());
        self.stage = Stage::Failed;
    }

    fn map(&self, z: [f64; 2]) -> Option<[f64; 2]> {
        let t = self.bij.as_ref()?.forward(&z).ok()?;
        (t[0].is_finite() && t[1].is_finite()).then_some([t[0], t[1]])
    }

    fn fit(&mut self, o: &Oracle) -> Result<(), OracleError> {
        let cfg = CompilerReparamConfig {
            nuts: self.nuts.clone(),
            ..CompilerReparamConfig::default()
        };
        let (bij, diag) = fit_flattening_bijection(&NmxTarget::new(o), self.plan.as_ref(), &cfg)?;
        self.bij = Some(Arc::new(bij));
        self.diag = Some(diag);
        self.cached_grid.clear();
        let n = 40;
        for line in 0..13 {
            let c = -3.0 + 0.5 * line as f64;
            let width = if line == 6 { 1.1 } else { 0.8 };
            let alpha = if line == 6 { 0.55 } else { 0.22 };
            for axis in 0..2 {
                let mut pts = Vec::with_capacity(2 * (n + 1));
                for k in 0..=n {
                    let v = -3.0 + 6.0 * k as f64 / n as f64;
                    let z = if axis == 0 { [c, v] } else { [v, c] };
                    if let Some(th) = self.map(z).filter(|t| t[0].abs() < 1e3 && t[1].abs() < 1e3) {
                        pts.extend_from_slice(&th);
                    }
                }
                self.cached_grid.push((pts, width, alpha));
            }
        }
        Ok(())
    }

    fn grid(&self, s: &mut Scene) {
        for (pts, width, alpha) in &self.cached_grid {
            s.path(Ink::Frame, pts, *width, *alpha);
        }
    }

    /// The straight z-segment between two draws, mapped into θ.
    fn mapped_segment(&self, a: [f64; 2], b: [f64; 2]) -> Vec<f64> {
        let mut pts = Vec::with_capacity(34);
        for k in 0..=16 {
            let t = k as f64 / 16.0;
            if let Some(th) = self.map([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]) {
                pts.extend_from_slice(&th);
            }
        }
        pts
    }

    fn pass_summary(&self) -> String {
        let Some(bij) = &self.bij else {
            return match &self.plan {
                Some(p) if p.has_whitebox_structure => format!(
                    "declared {} DAG: {} non-centering rule(s), {} ridge edge(s)",
                    if self.exact_dag { "exact" } else { "approximate" },
                    p.non_center_rules.len(),
                    p.ridge_edges.len()
                ),
                Some(_) => "declared DAG has no funnel or ridge to undo".into(),
                None => "no declared model: black-box whitening only".into(),
            };
        };
        let mut parts = Vec::new();
        for r in bij.non_center_rules() {
            parts.push(format!(
                "non-center x{} on x{} (λ = {:.2})",
                r.child + 1,
                r.scale_parent + 1,
                r.lambda
            ));
        }
        for e in bij.ridge_edges() {
            parts.push(format!(
                "unbend x{} − {:.2}·x{}²",
                e.child + 1,
                e.quad_coeff,
                e.parent + 1
            ));
        }
        if let Some(d) = &self.diag {
            parts.push(if d.affine_active {
                format!("whiten (ρ_aff = {:.2})", d.rho_aff)
            } else {
                format!("whitening refused (ρ_aff = {:.2})", d.rho_aff)
            });
        }
        parts.join(", ")
    }
}

impl Sampler for ReparamHmc {
    fn step(&mut self, o: &Oracle, rng: &mut Rng) -> bool {
        match self.stage {
            Stage::Analyse => {
                if let Some((dag, exact)) = declared_dag(self.id) {
                    self.plan = Some(analyze_dag(&dag));
                    self.exact_dag = exact;
                }
                self.stage = Stage::Fit;
                false
            }
            Stage::Fit => {
                match self.fit(o) {
                    Ok(()) => self.stage = Stage::Sample,
                    Err(e) => self.fail(e),
                }
                false
            }
            Stage::Sample => {
                let mut eval = FlattenedEvaluator::new(NmxTarget::new(o).eval(), self.bij.clone().unwrap());
                let z = match self
                    .chain
                    .advance(o, &mut eval, &self.nuts, rng.next_u64(), FIRST_WARMUP)
                {
                    Ok(z) => z,
                    Err(e) => {
                        self.fail(e);
                        return false;
                    }
                };
                let Some(th) = self.map(z) else {
                    self.fail("bijection produced a non-finite point");
                    return false;
                };
                self.tail_z.push(z);
                if self.tail_z.len() > TAIL {
                    self.tail_z.remove(0);
                }
                self.draws.push(th, 1.0);
                true
            }
            Stage::Failed => false,
        }
    }

    fn phase(&self) -> Phase {
        match self.stage {
            Stage::Analyse => Phase::new("Passes 1–2: read the model structure", Tone::Secondary),
            Stage::Fit => Phase::new(format!("Passes 1–2: {}", self.pass_summary()), Tone::Secondary),
            Stage::Sample => Phase::new("NUTS in the frozen coordinates", Tone::Active),
            Stage::Failed => Phase::new(
                format!("Engine refused: {}", self.error.as_deref().unwrap_or("unknown error")),
                Tone::Warning,
            ),
        }
    }

    fn halted(&self) -> bool {
        matches!(self.stage, Stage::Failed)
    }

    fn narrate(&self) -> Narration {
        match self.stage {
            Stage::Analyse => Narration::new(
                "Ready to analyze model structure",
                "The first pass inspects the target for a declared dependency graph, such as a hierarchical scale or quadratic ridge.",
                "Recognizing analytic structure lets the compiler remove funnels and bends before MCMC starts.",
            ),
            Stage::Fit => Narration::new(
                "Analyzed model structure",
                format!("Compiled plan: {}.", self.pass_summary()),
                "Funnels and curved ridges are artifacts of the parameterization; an analytic change of variables straightens them before sampling.",
            ),
            Stage::Failed => Narration::new(
                "Run stopped",
                self.error.clone().unwrap_or_default(),
                "The engine could not construct a valid reparameterization for this posterior.",
            ),
            Stage::Sample => {
                let Some((&z, th)) = self.tail_z.last().and_then(|z| Some((z, self.map(*z)?))) else {
                    return Narration::new(
                        "Froze coordinate transform",
                        "Fitted the flattening bijection T(z); the warped grid shows straight latent lines mapped into parameter space.",
                        "In latent coordinates z the posterior is nearly isotropic, so NUTS can use a single step size everywhere.",
                    );
                };
                let mut said = Narration::new(
                    "Sampled in flattened coordinates",
                    format!("NUTS moved to latent z = {}, which maps back to θ = {}.", at(z), at(th)),
                    "Adding the log-Jacobian determinant log |det DT(z)| to the latent target ensures mapped draws follow the exact original posterior.",
                );
                if let Some(d) = &self.diag {
                    said = said.fact("Condition number κ", format!("{:.1} → {:.1}", d.kappa_before, d.kappa_after));
                }
                said
            }
        }
    }

    fn draws(&self) -> &Draws {
        &self.draws
    }

    fn metrics(&self, out: &mut Vec<Metric>) {
        let (nc, ridge) = match &self.bij {
            Some(b) => (
                b.non_center_rules()
                    .first()
                    .map(|r| format!("x{} on x{}, λ = {:.2}", r.child + 1, r.scale_parent + 1, r.lambda)),
                b.ridge_edges().first().map(|e| {
                    format!(
                        "x{} −= {:.2}·x{}² + {:.2}",
                        e.child + 1,
                        e.quad_coeff,
                        e.parent + 1,
                        e.offset
                    )
                }),
            ),
            None => (None, None),
        };
        out.push(Metric::new("Non-centering", nc.unwrap_or_else(|| "none".into())));
        out.push(Metric::new("Ridge shear", ridge.unwrap_or_else(|| "none".into())));
        if let Some(d) = &self.diag {
            out.push(Metric::new(
                "Whitening gate ρ_aff",
                format!("{:.2} ({})", d.rho_aff, if d.affine_active { "on" } else { "off" }),
            ));
            out.push(Metric::new(
                "Condition κ before → after",
                format!("{:.1} → {:.1}", d.kappa_before, d.kappa_after),
            ));
        }
        if let Some(state) = &self.chain.state {
            out.push(Metric::new(
                "NUTS step size in z",
                format!("{:.3}", state.final_step_size),
            ));
            out.push(Metric::new("Divergences", format!("{}", self.chain.divergences)));
        }
    }

    fn scene(&self, s: &mut Scene) {
        let Some(bij) = &self.bij else { return };
        s.transport(flag::GRID, |p| bij.inverse(p).ok(), |s| self.grid(s));
        if let Some(z0) = self.map([0.0, 0.0]) {
            s.ring(Ink::Focus, z0, 6.0, 0.8);
            s.label(Ink::Focus, z0, "T(0)");
        }
        let n = self.tail_z.len();
        for (k, w) in self.tail_z.windows(2).enumerate() {
            let seg = self.mapped_segment(w[0], w[1]);
            if k + 2 == n {
                s.path(Ink::Primary, &seg, 2.0, 0.95);
            } else {
                s.path(Ink::Ghost, &seg, 1.1, 0.25 + 0.5 * k as f64 / TAIL as f64);
            }
        }
        if let Some(th) = self.tail_z.last().and_then(|&z| self.map(z)) {
            s.marker(Ink::Primary, th, 5.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::Target;

    fn fitted(id: TargetId) -> (Oracle, ReparamHmc) {
        let o = Oracle::new(Target::new(id, 1));
        let mut r = ReparamHmc::new(&o, [f64::NAN, f64::NAN]);
        let mut rng = Rng::new(1);
        r.step(&o, &mut rng);
        r.step(&o, &mut rng);
        assert_eq!(r.stage, Stage::Sample, "{:?}", r.error);
        (o, r)
    }

    #[test]
    fn declared_funnel_is_fully_non_centred() {
        let (_, r) = fitted(TargetId::Funnel);
        let rules = r.bij.as_ref().unwrap().non_center_rules();
        assert_eq!(rules.len(), 1);
        assert_eq!((rules[0].child, rules[0].scale_parent), (0, 1));
        assert!((rules[0].lambda - 0.5).abs() < 1e-12, "{}", rules[0].lambda);
    }

    #[test]
    fn declared_banana_is_unbent() {
        let (_, r) = fitted(TargetId::Banana);
        let e = r.bij.as_ref().unwrap().ridge_edges();
        assert_eq!(e.len(), 1);
        assert!((e[0].quad_coeff - 0.45).abs() < 1e-12);
    }

    #[test]
    fn bijection_round_trips() {
        for id in [
            TargetId::Funnel,
            TargetId::Banana,
            TargetId::StiffGaussian,
        ] {
            let (_, r) = fitted(id);
            let b = r.bij.as_ref().unwrap();
            for z in [[0.3, -1.2], [1.5, 0.7], [-2.0, 2.0]] {
                let th = b.forward(&z).unwrap();
                let back = b.inverse(&th).unwrap();
                assert!(
                    (back[0] - z[0]).abs() < 1e-8 && (back[1] - z[1]).abs() < 1e-8,
                    "{id:?}: {z:?} -> {back:?}"
                );
            }
        }
    }

    #[test]
    fn funnel_neck_is_reached() {
        // In the flat coordinates NUTS should visit the narrow neck (y < -2) at the right rate.
        let (o, mut r) = fitted(TargetId::Funnel);
        let mut rng = Rng::new(2);
        for _ in 0..1200 {
            while !r.step(&o, &mut rng) {}
        }
        let neck = r.draws.xyw.chunks_exact(3).filter(|c| c[1] < -2.0).count() as f64 / 1200.0;
        // P(y < -2) = Φ(-2/1.35) ≈ 0.069.
        assert!(neck > 0.035 && neck < 0.12, "neck fraction {neck}");
        assert_eq!(r.chain.divergences, 0);
    }
}
