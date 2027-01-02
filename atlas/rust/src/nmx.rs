//! Adapter from the atlas `Oracle` to the numenomics oracle traits, so atlas samplers can
//! call the real `numenomics-algo` / `numenomics-cascade` code. Every call goes through the
//! atlas `Oracle`, so evaluations made inside numenomics are counted like any other.
//!
//! Derivatives beyond the gradient are central differences of the gradient (HVP, Hessian)
//! or of the density along a ray (4th-order jet); the descriptor says so.

use crate::core::Oracle;
pub use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource, EvalOutcome, ExecutionAffinity,
    GradEvaluator, HessianEvaluator, HvpEvaluator, Jet4, LocalOracle, OracleDescriptor, OracleError, OracleKind,
    TaylorJet4Evaluator,
};

/// A numenomics `DensityOracle` view of an atlas `Oracle`.
pub struct NmxTarget<'a> {
    pub o: &'a Oracle,
}

impl<'a> NmxTarget<'a> {
    pub fn new(o: &'a Oracle) -> Self {
        Self { o }
    }

    /// A ready evaluator (the numenomics step-level APIs take `&mut E: GradEvaluator`).
    pub fn eval(&self) -> NmxEval<'a> {
        NmxEval { o: self.o }
    }
}

impl LocalOracle for NmxTarget<'_> {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: self.o.target.name().to_string(),
            dim: 2,
            kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
            affinity: ExecutionAffinity::CallerThreadOnly,
            capabilities: CapabilitySet::LOG_DENSITY
                | CapabilitySet::GRAD
                | CapabilitySet::HVP
                | CapabilitySet::HESSIAN
                | CapabilitySet::TAYLOR_JET_AFFINE,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: Some(DerivativeSource::FiniteDifference),
            param_names: {
                let (x, y) = self.o.target.axis_labels();
                vec![x.to_string(), y.to_string()]
            },
        }
    }
}

impl DensityOracle for NmxTarget<'_> {
    type Evaluator<'b>
        = NmxEval<'b>
    where
        Self: 'b;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(NmxEval { o: self.o })
    }
}

/// Evaluator over the atlas oracle. Cheap to create; holds only a reference.
#[derive(Clone, Copy)]
pub struct NmxEval<'a> {
    pub o: &'a Oracle,
}

fn point(theta: &[f64]) -> Result<[f64; 2], OracleError> {
    if theta.len() != 2 {
        return Err(OracleError::DomainError {
            message: format!("expected 2 parameters, got {}", theta.len()),
        });
    }
    Ok([theta[0], theta[1]])
}

fn outcome(lp: f64) -> EvalOutcome<f64> {
    if lp.is_finite() {
        EvalOutcome::Finite(lp)
    } else {
        EvalOutcome::OutsideSupport
    }
}

impl DensityEvaluator for NmxEval<'_> {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let x = point(theta)?;
        if !(x[0].is_finite() && x[1].is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        Ok(outcome(self.o.lp(x)))
    }
}

impl GradEvaluator for NmxEval<'_> {
    fn log_density_grad(&mut self, theta: &[f64], grad_out: &mut [f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let x = point(theta)?;
        if !(x[0].is_finite() && x[1].is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let (lp, g) = self.o.lp_grad(x);
        if grad_out.len() != 2 {
            return Err(OracleError::DomainError {
                message: "gradient buffer must have length 2".into(),
            });
        }
        grad_out[0] = g[0];
        grad_out[1] = g[1];
        if !(g[0].is_finite() && g[1].is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        Ok(outcome(lp))
    }
}

impl HvpEvaluator for NmxEval<'_> {
    fn log_density_hvp(
        &mut self,
        theta: &[f64],
        v: &[f64],
        hvp_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let x = point(theta)?;
        let h = self.o.hessian(x);
        hvp_out[0] = h[0][0] * v[0] + h[0][1] * v[1];
        hvp_out[1] = h[1][0] * v[0] + h[1][1] * v[1];
        Ok(outcome(self.o.lp(x)))
    }
}

impl HessianEvaluator for NmxEval<'_> {
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let x = point(theta)?;
        let (lp, g) = self.o.lp_grad(x);
        let h = self.o.hessian(x);
        grad_out[0] = g[0];
        grad_out[1] = g[1];
        hessian_out.copy_from_slice(&[h[0][0], h[0][1], h[1][0], h[1][1]]);
        Ok(outcome(lp))
    }
}

impl TaylorJet4Evaluator for NmxEval<'_> {
    /// Factorial Taylor coefficients of `t -> log p(theta + t dir)` at `t = 0`, from a
    /// 7-point central stencil of densities (costs 7 evaluations).
    fn log_density_jet4_affine(
        &mut self,
        theta: &[f64],
        dir: &[f64],
        out: &mut Jet4,
    ) -> Result<EvalOutcome<()>, OracleError> {
        let x = point(theta)?;
        let d = point(dir)?;
        let scale = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-12);
        let h = 0.02 / scale;
        let f = |k: f64| self.o.lp([x[0] + k * h * d[0], x[1] + k * h * d[1]]);
        let (fm3, fm2, fm1, f0, f1, f2, f3) = (f(-3.0), f(-2.0), f(-1.0), f(0.0), f(1.0), f(2.0), f(3.0));
        if ![fm3, fm2, fm1, f0, f1, f2, f3].iter().all(|v| v.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let d1 = (-fm3 + 9.0 * fm2 - 45.0 * fm1 + 45.0 * f1 - 9.0 * f2 + f3) / (60.0 * h);
        let d2 =
            (2.0 * fm3 - 27.0 * fm2 + 270.0 * fm1 - 490.0 * f0 + 270.0 * f1 - 27.0 * f2 + 2.0 * f3) / (180.0 * h * h);
        let d3 = (fm3 - 8.0 * fm2 + 13.0 * fm1 - 13.0 * f1 + 8.0 * f2 - f3) / (8.0 * h * h * h);
        let d4 = (-fm3 + 12.0 * fm2 - 39.0 * fm1 + 56.0 * f0 - 39.0 * f1 + 12.0 * f2 - f3) / (6.0 * h.powi(4));
        *out = numenomics_core::oracle::jet4_from_derivatives([f0, d1, d2, d3, d4]);
        Ok(EvalOutcome::Finite(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::targets::{Target, TargetId};

    #[test]
    fn adapter_counts_and_matches() {
        let o = Oracle::new(Target::new(TargetId::Banana, 1));
        let mut e = NmxTarget::new(&o).eval();
        let mut g = [0.0; 2];
        let lp = e.log_density_grad(&[0.3, 0.4], &mut g).unwrap();
        assert_eq!(lp, EvalOutcome::Finite(o.target.log_prob([0.3, 0.4])));
        assert_eq!(g, o.target.grad_log_prob([0.3, 0.4]));
        assert_eq!(o.evals(), 1);
        let mut jet = [0.0; 5];
        e.log_density_jet4_affine(&[0.3, 0.4], &[1.0, 0.0], &mut jet).unwrap();
        // Banana is quartic in x: check the first coefficient against the gradient.
        assert!((jet[1] - g[0]).abs() < 1e-5, "{jet:?} vs {g:?}");
    }
}

/// A single chain in the evaluator's coordinates. Adapt once, then retain
/// the position, inverse mass and step size across independent RNG streams.
#[derive(Default)]
pub struct NutsChain {
    pub state: Option<numenomics_algo::nuts::NutsChainOutput>,
    pub divergences: u64,
}

impl NutsChain {
    pub fn advance(
        &mut self,
        o: &Oracle,
        eval: &mut impl GradEvaluator,
        cfg: &numenomics_algo::nuts::NutsConfig,
        seed: u64,
        warmup: usize,
    ) -> Result<[f64; 2], OracleError> {
        use numenomics_algo::nuts::{run_nuts_chain, run_nuts_chain_with_pretrained_metric, LowRankDiagMetric};
        use numenomics_core::plan::{ExecutionDevice, InferencePlan};
        let out = if let Some(prev) = &self.state {
            run_nuts_chain_with_pretrained_metric(
                eval,
                &prev.draws,
                LowRankDiagMetric::diagonal(&prev.inv_mass_diag),
                prev.final_step_size,
                0,
                1,
                cfg,
                seed,
                0,
                |_, _| {},
            )?
        } else {
            let target = NmxTarget::new(o);
            let plan = InferencePlan::nuts(1, warmup, 1, seed);
            let run = plan
                .prepare(&target, &ExecutionDevice::cpu())
                .map_err(|e| OracleError::DomainError { message: e.to_string() })?;
            let token = run
                .try_nuts_token()
                .map_err(|e| OracleError::DomainError { message: e.to_string() })?;
            run_nuts_chain(token, eval, 2, 0, warmup, 1, seed, cfg)?
        };
        let z = [out.draws[0], out.draws[1]];
        self.divergences += out.n_divergent;
        self.state = Some(out);
        Ok(z)
    }
}
