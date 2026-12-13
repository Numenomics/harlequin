# Project brief template

Each folder under `projects/<project_name>/` holds one self-contained Bayesian inference prototype.

## Files

- `README.md`: Plain-English summary of the method, tricks, theoretical guarantees, harness checks, and limitations.
- `program.md`: Idea specification, benchmark targets, metrics, and validity gates.
- `harness.py`: Fixed evaluation script checking mathematical invariants, evaluation budgets, and synthetic accuracy.
- `<method>.py`: Prototype implementation of the method.
- `results.tsv`: Recorded verification runs.

## Conventions

1. Keep `shared/` read-only so every project runs against the same synthetic targets, metrics, and metering wrappers (`MeteredTarget` / `CountedTarget`).
2. Run verification with `(cd projects/<project_name> && uv run python harness.py --no-log)`.
3. Keep implementations faithful to the named mathematical idea and document any approximations or failure modes plainly in `README.md`.
