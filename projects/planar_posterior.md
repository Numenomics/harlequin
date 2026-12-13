# Six ways to spend 256 posterior queries

Suppose a sensor can tell you the log density at any point in a square. You get 256 readings to draw a map. Which points do you visit, and how much probability do you put between them?

Each project answers those questions differently. You can use the map on its own or spend more queries on importance sampling. The benchmark measures both stages separately.

## The experiments

| Project | How it fills the gaps | Held-in score | Held-out score | Held-out cell TV ↓ | Held-out ESS/N ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Histogram | Copy each reading across a square | 0.483 | 0.140 | 0.2716 | 0.4351 |
| Bicubic control | Interpolate log density along each axis | 0.899 | 0.785 | 0.0863 | 0.8767 |
| [109 · Romanesco](109_romanesco/) | Grow smaller spirals around promising tips | 0.912 | 0.700 | 0.1096 | 0.8150 |
| [110 · Dark Lens](110_dark_lens/) | Bend sightlines toward excess mass | 0.903 | 0.769 | 0.0889 | 0.8645 |
| [111 · Quantum Slits](111_quantum_slits/) | Let amplitudes interfere, then square them | 0.874 | 0.747 | 0.1106 | 0.8666 |
| [112 · Vinyl Grooves](112_vinyl_grooves/) | Reconstruct a series of concentric tracks | 0.819 | 0.007 | 0.4748 | 0.5013 |
| [113 · Ant Bridges](113_ant_bridges/) | Send scouts to check the middle of attractive edges | 0.906 | 0.510 | 0.1176 | 0.6456 |
| [114 · Ice Fracture](114_ice_fracture/) | Drill where a fitted sheet bends sharply | 0.920 | 0.668 | 0.0825 | 0.7598 |

**Keep the bicubic control.** It won on held-out score. Ice Fracture had slightly better average cell TV, yet its importance weights were less even. For a map to inspect, a small misplaced patch may matter little. For estimating an integral, a few samples in a patch that the proposal nearly missed can dominate the estimate.

**Try the crossing traces first.** Vinyl Grooves scored 0.035 cell TV on the tilted ring and 0.904 on the crossing traces. It still passed the checks after importance weighting. The repository awards PoC status for beating the histogram on held-in score and passing all gates. That status can coexist with a poor held-out approximation.

These are initial runs on four synthetic, two-dimensional targets. The probes are deterministic. Three random seeds measure variation in the correction only. Small score differences are weak evidence for choosing a method.

## Reproduce a run

From the repository root, run any of the following with the project directory of interest. No reference cache is required.

```bash
uv run python projects/110_dark_lens/harness.py --no-log
uv run python projects/110_dark_lens/harness.py --baseline --no-log
uv run python projects/110_dark_lens/harness.py --cubic --no-log
uv run python projects/110_dark_lens/harness.py --held-in-only --notes "trial"
```

The [benchmark](../templates/planar_posterior.py) appends to the project's `results.tsv` unless given `--no-log`. The cubic control and held-in trials use status `test` so they cannot become the project's best run. The two controls see the same 16 × 16 center samples.

## Targets and budget

All four targets have support on the unit square. The solver gets only a batch function for log-density queries and an array of output cell centers.

| Split | Target | What the observations leave uncertain |
| :--- | :--- | :--- |
| Held-in | `range_fix` | One noisy distance gives a ring. A tilt favors its right side. |
| Held-in | `phase_alias` | A periodic measurement leaves several locations along a curved band. |
| Held-out | `two_beacons` | Two noisy distances allow two separated intersections. |
| Held-out | `ambiguous_trace` | A possible sign reversal gives two crossing sinusoidal ridges with 70/30 mixture weights. |

1. **Fit once.** Query at most 256 points. Return log masses on a 128 × 128 grid. Normalize and mix in 5% uniform mass. Compute total variation (TV) between this proposal and the reference cell masses as half the sum of absolute differences.
2. **Freeze and sample.** For each of three seeds, draw 2,048 cells with replacement and jitter uniformly inside each. The continuous proposal density in cell $i$ is $q(x)=128^2 m_i$ for cell mass $m_i$. Evaluate the continuous target at each draw. The full run uses 6,400 target calls per target, including the pilot.
3. **Correct.** Use $w=p(x)/q(x)$, estimate $Z$ by the mean weight and posterior expectations by normalized weighted averages. The uniform component guarantees support. With a fixed proposal and increasing draws, the weighted estimator is consistent (T2). Neither a finite set of self-normalized weights nor its log evidence estimate is generally unbiased.
4. **Check independently.** Evaluate a 512 × 512 midpoint rule outside the solver budget. Aggregate 4 × 4 blocks for cell TV and draw 2,048 reference points for distribution checks. These references have discretization and sampling error. [Tests](../tests/test_planar_posterior.py) compare the quadrature with a coarser rule.

The score is the mean of `ESS/N − TV − 0.2 × SWD − 0.5 × |Δlog Z|` over seeds and targets. SWD is sliced Wasserstein distance after resampling. Higher scores are better.

Each seed must have finite weights, finite Pareto shape estimate, SWD at most 0.10, Euclidean mean error at most 0.08 and absolute log evidence error at most 0.15. The experiment has a 20-second timeout. The gate places no upper bound on cell TV or Pareto shape. Inspect the printed per-target values even after a pass.
