# Project 43: DAG Interventional MCMC (`dag_sampler.py`)

## Objective
Maximize `min_ess_per_1k - 0.5 * swd` on hierarchical Bayesian DAG / causal models (`causal_dag_8d`, `causal_dag_16d`) while preserving exact detailed balance.

## Files
- **Mutable**: `dag_sampler.py` (`run_dag_sampler`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `min_ess_per_1k - 0.5 * swd`
- **Hard Gate**: Exact detailed balance (`gate_asymptotic_exact`: bounded SWD and moment error vs exact posterior), zero NaNs, `<= 50,000` evals, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Structure-blind HMC ignoring `target.adj`.
- **Ideas**: DAG-ordered ancestral/Gibbs blocking, Markov-blanket local MH updates, or causal graph-structured mass-matrix preconditioning.
