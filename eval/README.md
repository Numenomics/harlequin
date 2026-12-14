# Cascade benchmarks

[eval.numenomics.com](https://eval.numenomics.com) serves `web/` without a build step. The browser fetches the [release index](web/data/releases.json) and then the selected release. **Load apin run.json** reads local files in the browser. It accepts CPU and Friends `apin.run.v1` files, GPU lane bake-offs, and individual or grouped apin submissions. **Download JSON** returns the selected release or the original local file.

## Cascade v0.5

The [default release](web/data/releases/v05_sota.json) contains the [apin](https://github.com/Numenomics/apin) bake-off runs from 2026-12-14. Its engine identifiers remain `numenomics` and `numenomics_gpu_t4` (wire lane ID `gpu-T4`; actual device metadata is recorded in `hardware` and `provenance`).

Referee v2 tests each CPU run against empirical nulls at 15, 62, 250 and 1,000 exact draws. The displayed pass size can exceed the number of draws returned. In that case the referee caps `n_rel` at the actual count. Bias-ESS measures performance across replicates on 64 hidden functionals. Rates use the unrounded medians in `per_case`. The GPU runs use a separate moment test alongside Bias-ESS.

The matrix and strip include every scored target. Failed runs and abstentions contribute zero to Bias-ESS and both rates, and infinity to elapsed time. All six CPU splits (`cpu-1` and `cpu-8` across `dev`, `val`, and `holdout`) pass the clock drift limit; the superseded initial GPU holdout run appears in `provenance.excluded`.

The **SBI & Amortized** suite compares `Prism` (`numenomics-sbi`) against native-default BayesFlow 2.1.1 and `sbi` 0.28.0 estimators across 13 simulator-only SBI tasks (8 development and 5 sealed holdouts) and 3 likelihood-equipped amortized tasks on paired `N = 2,000` frozen simulation banks (`prism_lighthouse_sbi_results.json`), scored by Energy Score, Energy Skill, exact held-out `log q`, reference C2ST, 90% coverage and per-observation inference latency.

The **PFN & PPD** suite compares `NumenomicsPFN`, `NumenomicsPFNDyadic` and `NumenomicsPFNAuto` (`numenomics-sbi`) against `TabPFN v2`, `TabPFN Balanced`, `EpICL`, `EpiCopula`, `NGBoost`, `NumPyHMC` and the analytical Grade-A `ExactBayesOracle` across 10 declared structural predictive families (`K = 10` paired tasks spanning `dev`, `val` and `holdout`) and 4 raw-tabular blind discovery stress families (`K = 15` paired tasks, `pfn_ppd_sota_results.json`), scored by joint Energy Score, Joint NLL per response, Marginal CRPS, Marginal NLL, counterfactual Decision CRPS, 90% coverage and warm per-task latency.

Verify that `web/data/releases/v05_sota.json` matches the sibling `apin` bake-off artifacts byte-for-byte:

```bash
python3 eval/scripts/export_v05_apin_release.py --check
```

## Historical Cascade releases (`4527f33` – `9ed045a`)

Four earlier releases (`4527f33`, `bcddd967`, `3c665b32`, and `9ed045a`) capture the pre-`apin` Cascade v0.3 development progression across four internal suites:

- **Posterior models:** counts run completion alongside a median diagnostic screen ($\hat{R}$ and divergences) and an all-seed screen ($\hat{R} \le 1.01$ and zero divergences on every seed). Neither screen alone proves posterior accuracy, and historical method labels (such as `Nutpie` for Fisher-adapted internal NUTS or `TailFlow` in the simulator group) refer to internal `paper_evals` runners rather than external packages.
- **High dimensions and applied models:** report reference errors against Cascade v0.2 and separate chain diagnostics from predictive scores.
- **2D grid distributions:** measure viewport total variation on the same 20 × 20 grid (with 6 × 6 sub-cell quadrature) as Atlas. Note that release `9ed045a` preserves conflicting completion records at $\varepsilon = 0.04$ (170 successful rows in the TSV versus 130 failures in the accompanying summary text); both are kept untouched as archived records.

To keep each file under 180 KB, each archive lists its 2D grid cells in `atlas.cell_files` relative to `web/data/releases/`. Download JSON restores `atlas.cells` in the original order. The Node tests verify the SHA-256 digest of each complete archive.

## Viewer tests

Run from the repository root. The browser check needs Chromium and Playwright. It starts a Python server on a temporary loopback port and closes it on exit.

```bash
node --test eval/tests/results.test.js
python3 -m unittest discover -s eval/tests
uv run --no-project --with playwright python eval/tests/check_browser.py
```

The [Cloudflare Worker configuration](wrangler.toml) serves `eval/web/` directly at `eval.numenomics.com`.

## Historical reproduction scripts

`eval/protocol.json`, `eval/atlas-bench/`, and the runner scripts under `eval/scripts/` (`run_benchmarks.py`, `build_release_json.py`, `run_colab_eval_release.sh`, `stopping_trial.py`, `funnel_trial.py`, and `funnel_reference.py`) are retained only for auditing or replaying the pre-`apin` December 2026 experiments (`9ed045a` and `planning/research/cascade-dec12/`). They target the `numenomics` `9ed045a` / v0.2–v0.3 era rather than v0.5 `SotaPlan`; run new evaluations through `Numenomics/apin`.
