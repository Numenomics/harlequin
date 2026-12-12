# Cascade benchmarks

> **Deprecated / Archived Runner:** Live benchmarking now runs exclusively through [`Numenomics/apin`](https://github.com/Numenomics/apin) (`apin` Spine). `harlequin/eval/` serves only as a static historical archive for frozen releases (`web/data/releases/`) and a web viewer that can inspect both frozen releases and `apin` `run.json` records.

[Open the results](https://numenomics-eval.m0hawk.workers.dev) or read the [release index](web/data/releases.json).
The static site reads the versioned JSON files in `web/data/releases/` and can also load `apin` `run.json` records. It requires no build.

## Read the results

- **Posterior models** count the status of each run. The median screen uses the reported R̂ and divergence medians, including partial results. The stricter column requires every seed to finish with R̂ ≤ 1.01 and zero divergences. Neither test establishes accuracy.
- **High dimensions** use reference errors and a separate R̂ threshold. The comparison is against Cascade v0.2.
- **Applied models** separate chain diagnostics from predictive scores.
- **2D distributions** compare grid total variation. The two ε settings have different costs. Release `9ed045a` has conflicting completion records. The ε = 0.04 TSV has 170 rows marked successful, while the accompanying report lists 130 failures. Preserve both records until a rerun explains the difference.

The [posterior runner](https://github.com/Numenomics/numenomics/blob/9ed045a/benchmarks/paper_evals/src/runners.rs) calls the same NUTS implementation with position or Fisher adaptation. The historical JSON key `Nutpie` denotes the latter. The simulator group calls TailFlow. The names of model collections do not identify external software runs. Schema 3 also stores legacy pooled summaries for older clients. The page computes completion directly from the seed records.

## Run a benchmark

Use clean, committed sibling checkouts named `numenomics` and `harlequin`. Run these commands from Harlequin with Python 3.11 or newer and Rust. Each command creates a new directory. On Linux, prefix the command with `taskset -c 0-7` to restrict the hardware profile and Rayon pool to those eight available CPUs.

```bash
python3 eval/scripts/run_benchmarks.py atlas-check eval/.bench_runs/grid
python3 eval/scripts/run_benchmarks.py posterior-dev eval/.bench_runs/dev
```

[The protocol](protocol.json) fixes the schedule before execution. The grid check runs Cascade on 17 targets, ten seeds and two requested accuracies. Development runs cover 16 posterior entries and exclude the locked set. Each worker has 30 seconds. The manifest records commits, source and binary hashes, device, build settings and budgets. The target sources embed or generate the data. A crash or timeout leaves one record with unavailable measurements. An interrupted parent leaves an unsealed manifest that the importer rejects.

The [native grid runner](atlas-bench/src/main.rs) fixes the target seed at 1 and scores up to the first 1,500 draws. It normalizes in-view mass on the same 20 by 20 grid as Atlas, with six subdivisions per axis in each cell. TV measures error inside that viewport. Cascade completion means the engine established its requested claims. The comparison methods run to 1,500 draws. Only methods with all seeds complete and scored enter new grid rankings. The method key `cascade` in the historical protocol selects the Atlas v0.2 implementation. Both it and the new sampler use the sibling engine revision. The interactive page keeps its own pin.

## Publishable runs

Use the full schedule only after freezing a candidate. It includes the locked posterior cases. The high-dimensional and applied suites use their original runners. Install JAX, NumPy, SciPy, BlackJAX, Optax and PyTorch for reference scoring. These suites still run in batches. A batch crash prevents publishing the release.

```bash
python3 eval/scripts/run_benchmarks.py release "$RUN_DIR"
python3 eval/scripts/build_release_json.py --bench-dir "$RUN_DIR" --rev "$ENGINE_COMMIT" --date "$RUN_DATE"
```

For a prepared Colab SSH worker, run `bash eval/scripts/run_colab_eval_release.sh "$ENGINE_COMMIT" "$HARLEQUIN_COMMIT" "$RUN_DIR"`. Push both revisions first. Set `COLAB_HOST` to the SSH alias. The script supports optional `COLAB_START_CMD` and `COLAB_STOP_CMD` hooks. The worker needs Git access to both repositories and the dependencies above. Retain the full remote run directory if you need the large raw high-dimensional chains.

The importer checks hashes, run identities and coverage before writing the release and making it the default. Review the release and index diff before deployment. Use `--archive-root` with the parent of `sota_bench_{3c,9,13,16}` only to reconstruct the four historical datasets. Those captures predate manifests. A fresh run cannot recover their missing provenance.

## Check the viewer and runner

```bash
node --test eval/tests/*.test.js
python3 -m unittest discover -s eval/tests
cargo test --locked --release --manifest-path eval/atlas-bench/Cargo.toml
```

For local viewing, serve `eval/web/` as static files. The [Worker configuration](wrangler.toml) publishes only that directory.

## Development experiments

Run the following from the Harlequin root. Use the same CPU allocation for every arm. The first two commands enable the engine’s benchmark feature only in the example binary. Normal inference keeps the production stopping rule.

```bash
python3 eval/scripts/stopping_trial.py eval/.bench_runs/stopping
cargo test --locked --release --manifest-path ../numenomics/benchmarks/paper_evals/Cargo.toml --features stopping-trial --example funnel
python3 eval/scripts/funnel_trial.py eval/.bench_runs/funnel
uv run --frozen --no-install-project --python 3.13 python eval/scripts/funnel_reference.py eval/.bench_runs/reference
```

The stopping trial alternates execution order. Each arm gets the same three seeds, evaluation budget and 30-second process deadline. The capped arm adds a limit of 1.01 to both stationary R̂ summaries and retains the production ESS and trap checks. A divergence still fails the screen. Each chain file contains a pair of arrays with the stationary chains in original coordinates followed by the final sample. The final sample may come from a different estimator. The last phase includes readout and benchmark scoring. Process times include chain export.

The funnel trial compares a hand-coded density, a compiled joint model and a compiled marginal model with Gaussian reconstruction. It repeats all three with final importance refinement disabled. The reference script uses the locked NumPyro implementation and independent draws from the exact distribution. It scores all samples in the same ten coordinates. Its wall times include process startup and JIT compilation. The external diagnostic screen is left empty because the script measures divergence counts and reference errors without computing R̂.
