# Project 145: Spider-Web Pre-Stressed Tensegrity Simplicial Audit (`spider_tensegrity_audit.py`)

## Objective
Minimize certified interval width (maximize `-mean(hi - lo)`) for rigorous enclosures `(lo, hi)` of `log_Z` and `E_p[theta_0]` on oblique high-stiffness ($28:1$ to $52:1$ anisotropy tilted at $30^\circ$–$56^\circ$) anharmonic ridge potentials over $[-3.5, 3.5]^2$ under `<= 600` jet queries (`T1`, Certified Audit).

## Files
- **Mutable**: `spider_tensegrity_audit.py` (`certify_tensegrity_enclosures`)
- **Immutable**: `harness.py`, `shared/`

## Metric & Hard Gate
- **Metric**: `-mean(hi - lo)` across all `log_Z` and `E_p[theta_0]` bounds
- **Hard Gate**: `gate_certified_containment` (**zero** containment violations permitted across all targets), `<= 600` jet queries per target, `wall <= 10s`.

## Baseline & Directions
- **Baseline**: Axis-aligned rectangular box branch-and-bound (`600` queries), which suffers severe off-diagonal $|H_{01}| h_0 h_1$ stair-stepping bloat along oblique diagonal ridges.
- **Ideas**: Mimic an orb-weaving spider plucking the web hub: locate the tension center and principal pre-stress silk axes $Q = [\mathbf{e}_{\text{soft}}, \mathbf{e}_{\text{stiff}}]$, spin an anisotropic tensegrity triangulation stretched along the compliant dragline ridge and compressed across the stiff capture spiral (clipped analytically to $[-R, R]^2$), bisect triangles adaptively along highest silk-tension curvature drop with shared vertex caching, and integrate convex secant-vs-tangent silk membranes analytically via exact 2D simplex exponential divided differences $\exp[a_0, a_1, a_2]$.
