#!/bin/bash
# One-time, on the login node: Python env for the stand-in sweeps.
set -e
module load python/3.10.18
python3 -m venv ~/venvs/lf
source ~/venvs/lf/bin/activate
pip install -q --upgrade pip
pip install -q numpy pandas matplotlib tabulate
python3 -c "import numpy, pandas, matplotlib, tabulate; print('env ok: numpy', numpy.__version__)"
