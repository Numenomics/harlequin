# 60 · Adaptive multiresolution wavelet trees

A gradient-free, piecewise-constant density on an adaptive dyadic tree of boxes (a Haar scaling-function approximation), used as an importance proposal that also estimates $\log Z$.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score 0.971 held-in / 0.547 held-out, baseline 0.816 / 0.107 |
| Score | $\overline{\text{ESS}/M} - 0.5\,\overline{\lvert \log\hat Z - \log Z \rvert}$, higher is better |

## The idea

A Haar approximation at level $j$ is piecewise constant on dyadic boxes. You can sample it exactly by walking down the tree, and evaluate its density exactly by locating the leaf. A uniform grid wastes evaluations on empty space and has too few cells where the mass is. An adaptive tree refines only where it matters, the way wavelet thresholding keeps only the large detail coefficients.

`fit_wavelet_tree` in `wavelet_tree.py` starts from the bounding box $[-4, 4]^D$ and refines greedily. Each refinement splits a leaf into all $2^D$ children at once and evaluates $\log p$ at each child center. A leaf's mass is $p(\text{center}) \times \text{volume}$. A max-heap picks the next leaf by mass times $0.05 + 0.01\,\delta$, where $\delta \in [0, 1]$ is the spread of $\sqrt{p}$ across the siblings (the code's "Born-rule" detail). Splitting stops when the next split would pass 7952 evaluations, which leaves 2048 for importance sampling. $q$ puts each leaf's normalized mass uniformly on the leaf box.

## Tricks

- Splitting all $2^D$ children at once puts a center in every corner sub-box, so a mode in a corner of a box is reached. A split along one axis at a time can miss it.
- Children are appended after their parent, so one reverse pass sums leaf masses up the tree. Sampling descends with child probabilities proportional to those sums, then draws uniformly inside the leaf.
- Ranking by mass first and detail second puts almost the whole budget where the mass is. The final run moved from a kd-tree to full dyadic splits and cut the detail weight to 0.01. The held-in score rose from 0.93 to 0.97.

## Guarantees

| | |
| :--- | :--- |
| In theory | $q > 0$ on the whole box and is exactly normalized, so self-normalized importance sampling is consistent and $\hat Z = \frac1M \sum p/q$ is unbiased for $Z$ on the box. |
| Where it can break | Leaf masses come from one center value per box. A narrow peak that falls between centers gets too little mass, and its weights $p/q$ become large. The number of leaves per split grows as $2^D$, so in 6 dimensions about 120 splits fit in the budget. Resolution falls fast with dimension. |
| What the harness checks | No gradient calls, fit plus 2048 importance draws within 10,000 evaluations, a uniform Monte Carlo estimate of $\int q$ in $[0.5, 1.5]$, no NaNs, $\lvert \log\hat Z - \log Z \rvert \le 2.5$, wall time $\le 10$ s. |
| Measured | The log holds only the composite scores: 0.971 held-in (2D, 3D) and 0.547 held-out (4D, 6D). ESS and $\log Z$ error are not logged separately. |

## Good to know

- All four targets are the same two-Gaussian mixture truncated to $[-4, 4]^D$, with modes at $-0.8$ (scale 1.1) and $1.0$ (scale 0.35) in every coordinate. The held-out split differs only in dimension. The drop from 0.97 to 0.55 is the cost of dimension.
- The method needs only batched $\log p$ values and a bounding box. It covers every mode inside the box, given enough budget, and gives $\log Z$ directly.
- The "Born-rule" amplitude $\sqrt{p}$ enters only the detail bonus, which moves the priority by at most a factor of 1.2. Sampling uses the masses $p \times \text{volume}$.

## Files

- `wavelet_tree.py`: the tree builder, sampler and density. This is the file the research loop edits.
- `harness.py`: the four box-truncated targets with exact $\log Z$, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
