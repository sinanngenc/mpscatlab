#!/bin/bash
# Local reproduction of the CI matrix (Linux): python -> fresh venv -> pip install -> pytest
set -u
cd "$(dirname "$0")"
for py in 3.10 3.11 3.12 3.13 3.14; do
  for extra in "test,fast" "test"; do
    [ "$extra" = "test" ] && [ "$py" != "3.12" ] && [ "$py" != "3.14" ] && continue
    v=/tmp/ci_venv_${py}_${extra/,/_}; rm -rf $v
    uv venv -q -p $py $v && VIRTUAL_ENV=$v uv pip install -q ".[$extra]" >/dev/null 2>&1 || { echo "$py [$extra] INSTALL FAILED"; continue; }
    out=$($v/bin/python -m pytest -q -p no:cacheprovider --cov=mpscatlab --cov-fail-under=80 tests 2>&1 | tail -1)
    echo "$py [$extra] $($v/bin/python -c 'import sys,numpy,sklearn,scipy;print(sys.version.split()[0],"numpy",numpy.__version__,"sklearn",sklearn.__version__,"scipy",scipy.__version__)') :: $out"
  done
done
v=/tmp/ci_venv_gui; rm -rf $v; uv venv -q -p 3.12 $v && VIRTUAL_ENV=$v uv pip install -q ".[test,fast,gui,reference]" >/dev/null 2>&1 \
  && echo "3.12 [gui,reference] :: $(QT_QPA_PLATFORM=offscreen $v/bin/python -m pytest -q -p no:cacheprovider tests 2>&1 | tail -1)" \
  || echo "3.12 [gui,reference] INSTALL FAILED"
