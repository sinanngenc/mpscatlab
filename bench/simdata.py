"""Simulated benchmark data (spheres, Mie). One file per material and set.

usage: python -m bench.simdata <material> <set> [out_dir]
sets:  train  300 log-spaced sizes 0.1-100 um, Gaussian CV U(1-5 %), Zhang 2020 index
       test   100 log-uniform random sizes, Gaussian CV U(1-5 %), Zhang 2020 index
       cal    like test, other seed: calibration of flags and conformal intervals
Profiles are stored on forward.DEFAULT_ANGLES (0-180 deg, 0.04 deg) at 405/450/520/650 nm in water.
"""
import sys, time, warnings
import numpy as np
from mpscatlab import forward as F, materials as M

warnings.simplefilter("ignore", M.OutOfRangeWarning)
LAMS = np.array([405.0, 450.0, 520.0, 650.0])
SEEDS = {"train": 0, "test": 1, "cal": 2}
_MATIDX = {"PC": 0, "PET": 1, "PMMA": 2, "PS": 3, "PVC": 4, "PE": 5, "PP": 6}   # fixed seeds


def profiles(d, cv, n_p, n_med, th=F.DEFAULT_ANGLES, lams=LAMS, dist="gauss"):
    out = np.empty((len(d), len(lams), len(th)), np.float32)
    for i in range(len(d)):
        for j, lam in enumerate(lams):
            if dist == "gauss":
                out[i, j] = F.angular_profile(d[i], n_p[j], n_med[j], lam, th, cv=cv[i])
            else:   # log-normal number distribution with the same CV
                s = np.sqrt(np.log(1 + cv[i] ** 2)); z, w = np.polynomial.hermite_e.hermegauss(9); w = w / w.sum()
                out[i, j] = sum(wk * F.angular_profile(d[i] * np.exp(s * zk - s * s / 2), n_p[j], n_med[j], lam, th) for zk, wk in zip(z, w))
    return out


def main(mat, kind, out=None):
    from bench.common import DATA
    out = out or DATA
    rng = np.random.default_rng(SEEDS[kind] * 100 + _MATIDX[mat])
    if kind == "train":
        d = np.geomspace(0.1, 100, 300)
    else:
        d = np.exp(rng.uniform(np.log(0.11), np.log(95), 100))
    cv = rng.uniform(0.01, 0.05, len(d))
    t = time.time()
    Z = profiles(d, cv, M.get(mat).n(LAMS), M.get("water").n(LAMS))
    np.savez(f"{out}/{kind}_{mat}.npz", Z=Z, d=d, cv=cv, mat=mat)
    print(mat, kind, Z.shape, f"{time.time()-t:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
