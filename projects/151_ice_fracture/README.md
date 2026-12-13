# 151 · Ice Fracture

A thin plate spline directs new queries to places with both high density and high bending energy.

**If the log posterior were a sheet of ice, where would it crack?**

Pin a thin plate spline to 144 log-density observations. On a 48 × 48 candidate lattice, estimate bending energy $B=f_{xx}^2+2f_{xy}^2+f_{yy}^2$ by finite differences. Curvature exposes places where another measurement could change the surface.

Drill twice in batches of 56. Rank holes by $(B+10^{-8})\exp((f-\max f)/2)d^2$, where $d$ is distance to the nearest old or newly selected hole. Update distance after each choice and refit the plate after each batch.

## Failure mode

A smooth sheet can span a deep unseen valley. On crossing traces this gave lower TV than the cubic control but poorer ESS. Concentrating on integrated error can overlook the rare weights that dominate variance.

## Run

```bash
uv run python projects/151_ice_fracture/harness.py --no-log
```

See the [solver](ice_fracture.py), [research brief](program.md), [recorded runs](results.tsv) and [shared experiment](../planar_posterior.md) for the controls, scoring rules and T2 importance correction.
