# Harlequin

Harlequin is an educational showcase and idea incubator for Bayesian posterior approximation. It pairs interactive two-dimensional visualizations in [Inference Atlas](https://atlas.numenomics.com) with self-contained JAX prototypes (`projects/`) exploring geometric, deterministic, and stochastic ways to approximate a posterior distribution.

Promising mechanisms move from here into theory and papers ([papers.numenomics.com](https://papers.numenomics.com)), formal verification ([`pudding`](https://github.com/Numenomics/pudding)), and production Rust samplers ([`numenomics`](https://github.com/Numenomics/numenomics)).

## Explore

- **[Inference Atlas](https://atlas.numenomics.com)** (`atlas/`): Interactive WebAssembly visualizer running 26 samplers side by side across 2D posterior geometries. See [`atlas/README.md`](atlas/README.md).
- **[Ontology](ONTOLOGY.md)**: Defines the six output representations (`mcmc_stream`, `weighted_particles`, `tractable_density`, `implicit_generator`, `functional`, `certified_audit`) and six exactness tiers (`T0`–`T5`) indexed in [`orchestrator_manifest.json`](orchestrator_manifest.json).
- **[Sixteen ways to spend 256 posterior queries](projects/planar_posterior.md)**: Compares the planar low-budget experiments (`projects/146`–`161`).

## Quickstart

```bash
uv sync

# Build the synthetic reference cache on CPU (planar projects 146..161 need no cache)
uv run python scripts/build_cache.py

# Run an individual prototype check
(cd projects/01_auto_bounding_pdmp && uv run python harness.py --no-log)
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
