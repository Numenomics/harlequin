# 13 · Triangular transport maps

Lower-triangular (Knothe-Rosenblatt) transport maps from a reference to the posterior, with an exact closed-form log-determinant, used as importance-sampling proposals.

| | |
| :--- | :--- |
| Output | A density you can sample and evaluate (`tractable_density`) |
| Exactness tier | `T2`, asymptotically exact |
| Status | PoC. Score -0.0120 held-in / -0.0514 held-out, baseline -0.113 / -0.358 |
| Score | Mean IS-ESS ratio minus $0.1 \times$ mean $\min(\hat k, 2)$ minus $0.2 \times$ mean SWD, higher is better |

## The idea

A monotone lower-triangular map $x = T(z)$ has a triangular Jacobian, so $\log\lvert\det \nabla T\rvert$ is the sum of the log diagonal entries and $\log q(x) = \log \rho(z) - \log\lvert\det \nabla T(z)\rvert$ is exact. The map is fit by maximizing the ELBO with reparameterized draws. Importance weights $p/q$ then correct the remaining error.

`transport.py` fits two maps and builds three candidates. Candidate A is a non-linear map with a Gaussian reference: $v_i = z_i + h_i(z_{<i})$, where $h_i$ is linear plus second-order Hermite terms $z_j^2 - 1$ in all earlier coordinates. Then $x_i = \mu_i + e^{r_i} S_i(v_i)$ with $S_i$ a positive-weighted sum of a linear term, six softplus ramps at fixed knots and a $\sinh$ term. Candidates B and C use one affine map $x = \mu + Lz$ with $L$ lower triangular, with a Gaussian reference (B) or a Student-t reference with $\nu = 2.5$ (C). Each candidate draws 256 points, and the code returns the one with the highest IS-ESS.

## Tricks

- All coefficients in $S_i$ are positive (softplus or exp), so $S_i$ is strictly increasing. The derivative of $S_i$ is available in closed form, and so is the log-determinant.
- The Student-t reference gives the affine map polynomial tails. On a heavy-tailed target this keeps the log-weights bounded where a Gaussian reference would give $\hat k > 0.7$.
- Candidate selection uses only $\log p$ at the validation draws, with no reference samples.

## Guarantees

| | |
| :--- | :--- |
| In theory | Self-normalized importance sampling with an exact normalized $q$ that covers $p$ is consistent. A triangular map can represent any target in the limit of a rich enough family (Knothe-Rosenblatt). |
| Where it can break | An affine map or a barely trained non-linear map cannot follow a curved target such as Rosenbrock. With $\hat k$ above 0.5 the weights have infinite variance and the IS estimates converge slowly. The error shows in $\hat k$ and the ESS, so it is not silent. |
| What the harness checks | At 2 points $z \sim \mathcal{N}(0, I)$, the finite-difference Jacobian of `map_fn` has upper triangle $\le 10^{-6}$ and a positive diagonal, and `log_det_fn` matches `slogdet` to $10^{-5}$. SWD $\le 5$ and scaled mean error $\le 5$. Wall time $\le 5$ s. At most 50,000 evaluations per target. |
| Measured | IS-ESS ratio 0.291 held-in and 0.665 held-out. $\hat k$ 0.516 and 0.092. SWD 1.26 and 3.53. The affine Gaussian baseline had ESS 0.235 and 0.415, $\hat k$ 0.835 and 0.267, SWD 1.32 and 3.73. |

## Good to know

- The returned draws are the same 256 draws on which the winning candidate was picked. The reported ESS is the maximum of three noisy estimates on those draws, so it is biased upward. The harness scores 256 draws, not 512 as the function signature suggests.
- The non-linear map gets only 25 Adam steps at learning rate 0.01, so each parameter moves by at most about 0.25 from its initial value. The log does not say which candidate won on which target. The held-out gain on `student_t_10d` fits the Student-t candidate.
- The map is dense lower triangular: $h_i$ uses every earlier coordinate. It is neural-free, but it is not sparse.
- In $S_i$ the argument of $\sinh$ is clipped at $\pm 12$, but the slope still includes the $\cosh$ term there. Beyond the clip the map is flat in that term while the slope keeps a large $\cosh(12)$ factor, so the log-determinant is wrong. The Jacobian gate tests points near the origin and does not reach that region.
- SWD is computed on unweighted draws from $q$, in raw coordinates. The method needs gradients for the ELBO fit and gives no $\log Z$ in its output.

## Files

- `transport.py`: the maps, the fits and the candidate selection. This is the file the research loop edits.
- `harness.py`: the Jacobian checks, the gates and the score. Fixed.
- `program.md`: the research brief.
- `results.tsv`: every recorded run.

Tiers and output types are defined in [`ONTOLOGY.md`](../../ONTOLOGY.md).
