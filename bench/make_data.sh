#!/bin/bash
# Generate every data set used by bench/run_all.py (simulation only; several hours on 2 cores,
# well under an hour on a 12-core workstation if the loops are run in parallel).
# Output: $MPSCATLAB_DATA (default <repo>/benchdata). T-matrix libraries: $MPSCATLAB_TMATRIX
# (default <repo>/tlib/{spheroids,shapes}), from the Zenodo record doi:10.5281/zenodo.24417949.
set -e
cd "$(dirname "$0")/.."
export MIEPYTHON_USE_JIT=1
for m in PC PE PET PMMA PP PS PVC; do
  for s in train cal test; do python -m bench.simdata_band $m $s; done
  for s in train cal; do python -m bench.simdata_band $m $s 1e-6 3e-4; done
done
python -m bench.simdata_cauchy train; python -m bench.simdata_cauchy cal
python -m bench.b2_data index
python -m bench.final.data all
