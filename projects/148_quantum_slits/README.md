# 148 · Quantum Slits

Signed diffraction kernels combine square roots of measured densities. Squaring the resulting wave gives a proposal.

**What if evidence can interfere destructively?**

Give each of 256 apertures a real amplitude $A_{ij}=\exp((\ell_{ij}-\max \ell)/2)$. Spread it with a separable, signed kernel $K(t)=\operatorname{sinc}(t)\operatorname{sinc}(t/3)$ for $|t|<3$ and zero beyond. Normalize each row to preserve a constant wave.

Square the summed amplitude at each output cell. Cross terms can cancel in a valley or reinforce a ridge. A tiny floor keeps the logarithm finite. This is a classical interpolation experiment inspired by diffraction. It requires only matrix multiplication.

## Failure mode

Destructive interference can erase a real but weak branch. On the phase aliases the mean Pareto shape estimate reached 0.73, a warning about uneven weights.

## Run

```bash
uv run python projects/148_quantum_slits/harness.py --no-log
```

See the [solver](quantum_slits.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
