"""Fixed weighted-particle benchmark for project 154."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from maxwell_demon import fit

from templates.planar_posterior import main

if __name__ == "__main__":
    main(fit, HERE)
