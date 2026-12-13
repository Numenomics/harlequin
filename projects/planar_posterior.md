# Sixteen ways to spend 256 posterior queries

Suppose a sensor can tell you the log density at any point in a square. You get 256 readings to draw a map. Which points do you visit, and how much probability do you put between them?

Each project answers those questions differently. You can use the map on its own or spend more queries on importance sampling. The benchmark measures both stages separately.

## The first six experiments

| Project | How it fills the gaps | Held-in score | Held-out score | Held-out cell TV ↓ | Held-out ESS/N ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Histogram | Copy each reading across a square | 0.483 | 0.140 | 0.2716 | 0.4351 |
| Bicubic control | Interpolate log density along each axis | 0.899 | 0.785 | 0.0863 | 0.8767 |
| [146 · Romanesco](146_romanesco/) | Grow smaller spirals around promising tips | 0.912 | 0.700 | 0.1096 | 0.8150 |
| [147 · Dark Lens](147_dark_lens/) | Bend sightlines toward excess mass | 0.903 | 0.769 | 0.0889 | 0.8645 |
| [148 · Quantum Slits](148_quantum_slits/) | Let amplitudes interfere, then square them | 0.874 | 0.747 | 0.1106 | 0.8666 |
| [149 · Vinyl Grooves](149_vinyl_grooves/) | Reconstruct a series of concentric tracks | 0.819 | 0.007 | 0.4748 | 0.5013 |
| [150 · Ant Bridges](150_ant_bridges/) | Send scouts to check the middle of attractive edges | 0.906 | 0.510 | 0.1176 | 0.6456 |
| [151 · Ice Fracture](151_ice_fracture/) | Drill where a fitted sheet bends sharply | 0.920 | 0.668 | 0.0825 | 0.7598 |

**Keep the bicubic control.** It won on held-out score against the first six methods. Ice Fracture had slightly better average cell TV, yet its importance weights were less even. For a map to inspect, a small misplaced patch may matter little. For estimating an integral, a few samples in a patch that the proposal nearly missed can dominate the estimate.

**Try the crossing traces first.** Vinyl Grooves scored 0.035 cell TV on the tilted ring and 0.904 on the crossing traces. It still passed the checks after importance weighting. The repository awards PoC status for beating the histogram on held-in score and passing all gates. That status can coexist with a poor held-out approximation.

These are initial runs on four synthetic, two-dimensional targets. The probes are deterministic. Three random seeds measure variation in the correction only. Small score differences are weak evidence for choosing a method.

## Ten more experiments

Five of these projects change **where to look**. Maxwell’s Demon, Slime Mold, Cuttlefish Skin, Fermi Sea and Sandpile start with the same 144 sites, spend another 112 queries and use the same piecewise cubic reconstruction. Their differences come from probe placement. The other five change **how to reconstruct the density** from fixed measurements.

| Project | How it fills the gaps | Held-in score | Held-out score | Held-out cell TV ↓ | Held-out ESS/N ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| [152 · Spinning Baryons](152_spinning_baryons/) | Read slopes from three arms around each anchor | 0.901 | 0.666 | 0.1168 | 0.7901 |
| [153 · Pulsar Clocks](153_pulsar_clocks/) | Recover log density by unwrapping clock phases | 0.865 | 0.635 | 0.1333 | 0.7794 |
| [154 · Maxwell’s Demon](154_maxwell_demon/) | Probe disagreements about how to average evidence | 0.909 | 0.763 | 0.0891 | 0.8584 |
| [155 · Slime Mold](155_slime_mold/) | Reinforce tubes that carry fluid through a grid | 0.911 | 0.782 | 0.0859 | 0.8736 |
| [156 · Cuttlefish Skin](156_cuttlefish_skin/) | Let pigment cells compete to open new probes | 0.914 | 0.751 | 0.0947 | 0.8519 |
| [157 · Origami Universe](157_origami_universe/) | Separate symmetric and asymmetric layers across folds | 0.891 | 0.322 | 0.2497 | 0.5839 |
| [158 · Fossil Migration](158_fossil_migration/) | Connect equal population ranks across slices | 0.849 | 0.685 | 0.1399 | 0.8317 |
| [159 · Fermi Sea](159_fermi_sea/) | Exclude wavefunctions already represented by earlier probes | 0.922 | 0.811 | 0.0760 | 0.8917 |
| [160 · Sandpile](160_sandpile/) | Choose probes from a record of avalanches | 0.909 | 0.727 | 0.0931 | 0.8265 |
| [161 · Echo Chamber](161_echo_chamber/) | Find the speakers that reproduce a room’s sound field | 0.913 | 0.732 | 0.0982 | 0.8354 |

Fermi Sea beat the bicubic control on both splits among these sixteen experiments, scoring 0.811 on the two held-out targets against 0.785 for bicubic (with the caveat below that those two held-out densities were already known when projects 152–161 were designed). Slime Mold reached 0.782, and on crossing traces Fossil Migration retained 83.5% effective samples despite a lower aggregate score. Which method works best depends on whether grid TV, tail weight balance, or evidence error matters most.

Spinning Baryons failed its first run: the three satellites around each center supplied three differences, and fitting a two-component slope discarded part of that signal. The revised solver fits the remaining discrepancies and avoids extrapolating its outer patches. The table reports the revision, while the [run log](152_spinning_baryons/results.tsv) keeps both attempts; its second held-out score was recorded after observing the first failure.

All sixteen experiments share the same four synthetic 2D targets. Because the two held-out targets were already visible when the second batch (152–161) was written, treat the held-out gains there as exploratory comparisons rather than blind validation.

## Related catalog projects

These pairs share an inspiration. The planar experiments use 256 log-density readings on a square and a common importance correction. The related projects have different inputs, outputs or sampling rules, so their scores are not directly comparable.

| Inspiration | Related project | Planar experiment |
| :--- | :--- | :--- |
| Romanesco | [126](126_romanesco_phyllotaxis/) fits a Gaussian mixture using pooled spiral probes | [146](146_romanesco/) interpolates on nested spiral points |
| Gravitational lensing | [127](127_dark_matter_lensing/) uses halo-guided MCMC jumps | [147](147_dark_lens/) deflects a second survey |
| Quarks | [128](128_quark_chromodynamics/) updates complementary groups of chains | [152](152_spinning_baryons/) estimates local slopes with triplets |
| Slime mold | [131](131_physarum_slime_mold/) fits Gaussian tubes along surviving branches | [155](155_slime_mold/) uses conductance to place midpoint probes |
| Standing waves | [133](133_cymatic_chladni/) reconstructs a field from gradients | [161](161_echo_chamber/) solves for sources from log densities |
| Origami | [136](136_miura_ori_origami/) learns piecewise affine folds | [157](157_origami_universe/) interpolates symmetry components |

## Inference Atlas

Watch [Fermi Sea on Crossing traces](https://atlas.numenomics.com/#posterior=crossing_traces&method=fermi_sea) or [Phase aliases](https://atlas.numenomics.com/#posterior=phase_aliases&method=fermi_sea). The browser shows both targets in log odds, with the Jacobian included. The [teaching implementation](159_fermi_sea/README.md#inference-atlas) illustrates the probe rule. Use the Python harness for the recorded comparisons.

## Reproduce a run

From the repository root, run any of the following with the project directory of interest. No reference cache is required.

```bash
uv run python projects/147_dark_lens/harness.py --no-log
uv run python projects/147_dark_lens/harness.py --baseline --no-log
uv run python projects/147_dark_lens/harness.py --cubic --no-log
uv run python projects/147_dark_lens/harness.py --held-in-only --notes "trial"
```

The [benchmark](../templates/planar_posterior.py) appends to the project's `results.tsv` unless given `--no-log`. Passing cubic-control and held-in trials log status `test` so they cannot overwrite a project's best run (`gate_fail` still overrides `test` if a check fails). The two controls see the same 16 × 16 center samples.

## Targets and budget

All four targets have support on the unit square. The solver gets only a batch function for log-density queries and an array of output cell centers.

| Split | Target | What the observations leave uncertain |
| :--- | :--- | :--- |
| Held-in | `range_fix` | One noisy distance gives a ring. A tilt favors its right side. |
| Held-in | `phase_alias` | A periodic measurement leaves several locations along a curved band. |
| Held-out | `two_beacons` | Two noisy distances allow two separated intersections. |
| Held-out | `ambiguous_trace` | A possible sign reversal gives two crossing sinusoidal ridges with 70/30 mixture weights. |

1. **Fit once.** Query at most 256 points. Return log masses on a 128 × 128 grid. Normalize and mix in 5% uniform mass. Compute total variation (TV) between this proposal and the reference cell masses as half the sum of absolute differences.
2. **Freeze and sample.** For each of three seeds, draw 2,048 cells with replacement and jitter uniformly inside each. The continuous proposal density in cell $i$ is $q(x)=128^2 m_i$ for cell mass $m_i$. Evaluate the continuous target at each draw. A full run uses up to 6,400 target calls per target (up to 256 pilot queries plus 3 × 2,048 importance draws).
3. **Correct.** Use $w=p(x)/q(x)$, estimate $Z$ by the mean weight and posterior expectations by normalized weighted averages. The uniform component guarantees support. With a fixed proposal and increasing draws, the weighted estimator is consistent (T2). Neither a finite set of self-normalized weights nor its log evidence estimate is generally unbiased.
4. **Check independently.** Evaluate a 512 × 512 midpoint rule outside the solver budget. Aggregate 4 × 4 blocks for cell TV and draw 2,048 reference points for distribution checks. These references have discretization and sampling error. [Tests](../tests/test_planar_posterior.py) compare the quadrature with a coarser rule.

The score is the mean of `ESS/N − TV − 0.2 × SWD − 0.5 × |Δlog Z|` over seeds and targets. SWD is sliced Wasserstein distance after resampling. Higher scores are better.

Each seed must have finite weights, finite Pareto shape estimate, SWD at most 0.10, Euclidean mean error at most 0.08 and absolute log evidence error at most 0.15. The experiment has a 20-second timeout. The gate places no upper bound on cell TV or Pareto shape. Inspect the printed per-target values even after a pass.
