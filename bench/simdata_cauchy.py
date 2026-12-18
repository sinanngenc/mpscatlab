"""Continuous-index (two-term Cauchy) sphere data for the n(lambda) benchmark.

usage: python -m bench.simdata_cauchy <set>      train: 3000, cal: 600 particles
A, B uniform in library.CAUCHY_A / CAUCHY_B; d log-uniform 0.1-100 um; CV U(1-5 %).
"""
import os, sys, time, warnings
import numpy as np
from mpscatlab import materials as M, library as L
from bench.simdata import profiles, LAMS

warnings.simplefilter("ignore", M.OutOfRangeWarning)
from bench.common import DATA
OUT = f"{DATA}/cauchy"


def main(kind):
    os.makedirs(OUT, exist_ok=True)
    N = {"train": 3000, "cal": 600}[kind]
    rng = np.random.default_rng({"train": 7000, "cal": 7001}[kind])
    d = np.exp(rng.uniform(np.log(0.1), np.log(100), N)); cv = rng.uniform(0.01, 0.05, N)
    A = rng.uniform(*L.CAUCHY_A, N); B = rng.uniform(*L.CAUCHY_B, N)
    n = A[:, None] + B[:, None] / (LAMS / 1000) ** 2
    nw = M.get("water").n(LAMS)
    Z = np.empty((N, 4, 4501), np.float32); t = time.time()
    for i in range(N):
        Z[i] = profiles(d[i:i + 1], cv[i:i + 1], n[i] + 0j, nw)[0]
        if i % 500 == 499:
            print(kind, i + 1, f"{time.time()-t:.0f} s", flush=True)
    np.savez(f"{OUT}/{kind}.npz", Z=Z, d=d, cv=cv, n=n, A=A, B=B)


if __name__ == "__main__":
    main(*sys.argv[1:])
