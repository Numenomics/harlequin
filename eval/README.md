# Benchmark results viewer (`eval/`)

[eval.numenomics.com](https://eval.numenomics.com) is a static viewer for saved Numenomics benchmark releases ([`web/data/releases.json`](web/data/releases.json)). All new benchmark execution, paired Referee v2 bake-offs, and open-ended community leaderboards run in [`Numenomics/apin`](https://github.com/Numenomics/apin) ([apin.numenomics.com](https://apin.numenomics.com)).

The viewer requires no build step: `web/` loads versioned JSON releases from `web/data/releases/` and can also inspect compatible `apin` single-record JSON exports locally in the browser.

## Default release (`v05_sota`)

The default dataset (`web/data/releases/v05_sota.json`, dated 2026-12-12, compared against baseline `9ed045a`) exports the frozen `apin` Referee v2 three-lane Colab bake-off (`cpu-1`, `cpu-N`, and `gpu-T4`) described in [Paper 16](https://papers.numenomics.com/html/16-sota-posterior-engine.html):

- **Split-reference Bias-ESS and reliability:** Referee v2 scores draws against two independent reference halves (`A` and `B`) on secret functionals rather than `apin`'s live unbounded single-run `open_score`. Paired comparisons match identical seeds, targets, and hardware lanes (`cpu-1`, eight-core `cpu-N`, and Tesla `gpu-T4`), keeping quarantined or excluded targets separate from lane medians.
- **Completion vs. accuracy:** Numenomics completed 42 CPU runs and 6 GPU runs in the exported bundle. Completing a run within budget does not establish posterior accuracy or diagnostic health: for example, validation funnel cells where a sampler returns draws that miss the neck appear as `silent_fail` rather than timeouts.
- **Unmeasured diagnostics stay `null`:** CPU `apin.run.v1` bake-off cells do not record split-$\hat{R}$ or divergence counts, so the viewer renders those fields as unmeasured (`null`) rather than treating missing values as passes or failures.

Verify that `web/data/releases/v05_sota.json` matches the sibling `apin` Colab artifacts byte-for-byte:

```bash
python3 eval/scripts/export_v05_apin_release.py --check
```

## Historical Cascade releases (`4527f33` – `9ed045a`)

Four earlier releases (`4527f33`, `bcddd967`, `3c665b32`, and `9ed045a`) capture the pre-`apin` Cascade v0.3 development progression across four internal suites:

- **Posterior models:** counts run completion alongside a median diagnostic screen ($\hat{R}$ and divergences) and an all-seed screen ($\hat{R} \le 1.01$ and zero divergences on every seed). Neither screen alone proves posterior accuracy, and historical method labels (such as `Nutpie` for Fisher-adapted internal NUTS or `TailFlow` in the simulator group) refer to internal `paper_evals` runners rather than external packages.
- **High dimensions and applied models:** report reference errors against Cascade v0.2 and separate chain diagnostics from predictive scores.
- **2D grid distributions:** measure viewport total variation on the same 20 × 20 grid (with 6 × 6 sub-cell quadrature) as Atlas. Note that release `9ed045a` preserves conflicting completion records at $\varepsilon = 0.04$ (170 successful rows in the TSV versus 130 failures in the accompanying summary text); both are kept untouched as archived records.

## Viewer tests and local preview

```bash
node --test eval/tests/*.test.js
python3 -m unittest discover -s eval/tests
python3 -m http.server 8788 --directory eval/web
```

The [Cloudflare Worker configuration](wrangler.toml) serves `eval/web/` directly at `eval.numenomics.com`.

## Historical reproduction scripts

`eval/protocol.json`, `eval/atlas-bench/`, and the runner scripts under `eval/scripts/` (`run_benchmarks.py`, `build_release_json.py`, `run_colab_eval_release.sh`, `stopping_trial.py`, `funnel_trial.py`, and `funnel_reference.py`) are retained only for auditing or replaying the pre-`apin` December 2026 experiments (`9ed045a` and `planning/research/cascade-dec12/`). They target the `numenomics` `9ed045a` / v0.2–v0.3 era rather than v0.5 `SotaPlan`; run new evaluations through `Numenomics/apin`.
