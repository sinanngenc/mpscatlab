"""Benchmark data with index uncertainty: each particle's index is the material's nominal n(lambda)
plus a constant offset drawn uniformly from +/- materials.INDEX_BAND (default 0.01).

usage: python -m bench.simdata_band <material> <set>    sets: train | cal | test
Stored in DATA/band/<set>_<material>.npz with the per-particle index n (N, 4).
"""
import os, sys, time, warnings
import numpy as np
from mpscatlab import materials as M
from bench.simdata import profiles, LAMS, _MATIDX

warnings.simplefilter("ignore", M.OutOfRangeWarning)
from bench.common import DATA
OUT = f"{DATA}/band"


def main(mat, kind, k_range=None):
    os.makedirs(OUT, exist_ok=True)
    out = OUT if k_range is None else OUT + "_k" + ("" if k_range[1] >= 1e-3 else f"{k_range[1]:.0e}")
    os.makedirs(out, exist_ok=True)
    fn = f"{out}/{kind}_{mat}.npz"
    if os.path.exists(fn):
        return
    rng = np.random.default_rng(5000 + {"train": 0, "test": 1, "cal": 2}[kind] * 100 + _MATIDX[mat])
    d = np.geomspace(0.1, 100, 300) if kind == "train" else np.exp(rng.uniform(np.log(0.11), np.log(95), 100))
    cv = rng.uniform(0.01, 0.05, len(d))
    band = M.INDEX_BAND.get(mat, M.DEFAULT_INDEX_BAND)
    dn = rng.uniform(-band, band, len(d))
    k = np.zeros(len(d)) if k_range is None else np.exp(rng.uniform(*np.log(k_range), len(d)))
    n0 = M.get(mat).n(LAMS); nw = M.get("water").n(LAMS)
    t = time.time()
    Z = np.empty((len(d), len(LAMS), 4501), np.float32)
    for i in range(len(d)):
        Z[i] = profiles(d[i:i + 1], cv[i:i + 1], n0 + dn[i] + 1j * k[i], nw)[0]
    np.savez(fn, Z=Z, d=d, cv=cv, dn=dn, k=k, n=(n0.real + dn[:, None]), mat=mat)
    print(mat, kind, Z.shape, f"{time.time()-t:.0f} s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], (float(a[2]), float(a[3])) if len(a) > 3 else None)
