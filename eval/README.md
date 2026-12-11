# Cascade benchmarks

[Open the results](https://numenomics-eval.m0hawk.workers.dev) or read the [release index](web/data/releases.json).
The static site reads the versioned JSON files in `web/data/releases/`. It requires no build.

## Read the results

- **Posterior models** count the status of each run. The median screen uses the reported R̂ and divergence medians, including partial results. The stricter column requires every seed to finish with R̂ ≤ 1.01 and zero divergences. Neither test establishes accuracy.
- **High dimensions** use reference errors and a separate R̂ threshold. The comparison is against Cascade v0.2.
- **Applied models** separate chain diagnostics from predictive scores.
- **2D distributions** compare grid total variation. The two ε settings have different costs. Release `9ed045a` has conflicting completion records. The ε = 0.04 TSV has 170 rows marked successful, while the accompanying report lists 130 failures. Preserve both records until a rerun explains the difference.

The [posterior runner](https://github.com/Numenomics/numenomics/blob/9ed045a/benchmarks/paper_evals/src/runners.rs) calls the same NUTS implementation with position or Fisher adaptation. The historical JSON key `Nutpie` denotes the latter. The simulator group calls TailFlow. The names of model collections do not identify external software runs. Schema 3 also stores legacy pooled summaries for older clients. The page computes completion directly from the seed records.

## Check a release

From the repository root, run `node --test eval/tests/*.test.js`. For a local preview, serve `eval/web/` as static files. The [Worker configuration](wrangler.toml) publishes only that directory.

To import captured outputs, put these files under a single directory for the engine revision.

```text
atlas/atlas_raw.tsv
atlas/atlas_vnext_eps004_raw.tsv
vnext_bakeoff/vnext_vs_v02.json
friends/friends_stdout.txt
paper_evals/paper_evals.json
```

```bash
python3 eval/scripts/build_release_json.py --bench-dir "$RUN_DIR" --rev "$COMMIT" --date "$RUN_DATE"
```

Use a hexadecimal commit ID and an ISO date. The importer replaces that release and makes it the default. Review both the index and release diff before publishing. To rebuild the four archived releases, use `--archive-root` with the parent of `sota_bench_{3c,9,13,16}`.

## Reproduction limits

The Atlas benchmark executable used for the releases is missing from the engine revision. The interactive Atlas has a different target set. Supply both original TSV files from the same commit and hardware in `$RUN_DIR/atlas/` before invoking `bash eval/scripts/run_colab_eval_release.sh "$COMMIT" "$RUN_DIR"`. The script checks for both inputs before connecting. It runs the other three suites on a prepared SSH worker with Rust, Python and the benchmark dependencies. It cannot verify the provenance of the supplied TSVs. Keep each run in a separate directory.
