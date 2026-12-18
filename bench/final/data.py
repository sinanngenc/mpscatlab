"""Data for the final-configuration studies that the base band sets (bench.simdata_band) do not cover.

Every particle carries its own index offset drawn from materials.INDEX_BAND (as in the band sets),
unless the set is defined by a different index. Stored in DATA/final/<set>_<polymer>.npz.

usage: python -m bench.final.data <set> [<set> ...]      (sets below; 'all' = every set)
  bhmie        30/polymer, independent scipy Mie code (bench.b2_data.bhmie_profile)
  lognormal    50/polymer, log-normal number distribution, CV U(5-10 %)
  lambda       50/polymer, 520 nm channel actually at 513.3 nm
  range        20/polymer, d in 0.05-0.1 um (10) and 100-150 um (10)
  offset       20/polymer for each dn in {-0.03, -0.02, +0.02, +0.03} beyond the band (constant over lambda)
  media        30/polymer in water 5 C, water 30 C, seawater S35 15 C (Quan & Fry 1995)
  sea_train / sea_cal    library in seawater S35 15 C (remedy: declared medium), 300 / 100 per polymer
  dist_train / dist_cal  distribution-robust library: CV U(1-10 %), half Gaussian, half log-normal
  sub_train    200/polymer extra training particles, d log-uniform 0.1-1 um (submicron densification, part of
               the default library); sub_train_k / sea_sub / dist_sub: the same for the absorption-aware,
               seawater and distribution-robust libraries
"""
import os, sys, time, warnings
import numpy as np
from mpscatlab import materials as M
from bench.common import DATA, M7
from bench.simdata import profiles, LAMS, _MATIDX

warnings.simplefilter("ignore", M.OutOfRangeWarning)
OUT = f"{DATA}/final"
SETS = ["bhmie", "lognormal", "lambda", "range", "offset", "media", "sea_train", "sea_cal", "dist_train", "dist_cal", "sub_train",
        "sub_train_k", "sea_sub", "dist_sub"]
SEA = "seawater:35,15"


def _band(m, rng, n):
    b = M.INDEX_BAND.get(m, M.DEFAULT_INDEX_BAND)
    return rng.uniform(-b, b, n)


def make(kind, m):
    fn = f"{OUT}/{kind}_{m}.npz"
    if os.path.exists(fn):
        return
    rng = np.random.default_rng(7000 + 100 * SETS.index(kind) + _MATIDX[m])
    n0 = M.get(m).n(LAMS).real; nw = M.get("water").n(LAMS)
    logu = lambda lo, hi, k: np.exp(rng.uniform(np.log(lo), np.log(hi), k))
    extra = {}
    if kind == "bhmie":
        from bench.b2_data import bhmie_profile
        d = logu(0.11, 95, 30); cv = rng.uniform(0.01, 0.05, 30); dn = _band(m, rng, 30)
        Z = np.array([[bhmie_profile(d[i], cv[i], n0[j] + dn[i], nw[j], LAMS[j]) for j in range(4)] for i in range(30)], np.float32)
    elif kind in ("lognormal", "lambda", "media", "sea_train", "sea_cal", "dist_train", "dist_cal", "sub_train", "range",
                  "sub_train_k", "sea_sub", "dist_sub"):
        k = {"lognormal": 50, "lambda": 50, "media": 30, "sea_train": 300, "sea_cal": 100, "dist_train": 300,
             "dist_cal": 100, "sub_train": 200, "range": 20, "sub_train_k": 200, "sea_sub": 200, "dist_sub": 200}[kind]
        if kind in ("sea_train", "dist_train"):
            d = np.geomspace(0.1, 100, k)
        elif kind in ("sub_train", "sub_train_k", "sea_sub", "dist_sub"):
            d = logu(0.1, 1.0, k)
        elif kind == "range":
            d = np.r_[logu(0.05, 0.1, 10), logu(100, 150, 10)]
        else:
            d = logu(0.11, 95, k)
        cv = rng.uniform(0.05, 0.10, k) if kind == "lognormal" else rng.uniform(0.01, 0.10 if kind.startswith("dist") else 0.05, k)
        kabs = np.exp(rng.uniform(np.log(1e-6), np.log(3e-4), k)) if kind == "sub_train_k" else np.zeros(k)
        dn = _band(m, rng, k); n = n0[None] + dn[:, None]
        if kind == "lambda":
            lt = np.array([405.0, 450.0, 513.3, 650.0]); nl = M.get(m).n(lt).real
            Z = np.stack([profiles(d[i:i + 1], cv[i:i + 1], nl + dn[i] + 0j, M.get("water").n(lt), lams=lt)[0] for i in range(k)])
        elif kind == "media":
            Z = {}
            for name, med in (("w5", M.seawater(0, 5)), ("w30", M.seawater(0, 30)), ("sea", M.medium(SEA))):
                Z[name] = np.stack([profiles(d[i:i + 1], cv[i:i + 1], n[i] + 0j, med.n(LAMS))[0] for i in range(k)])
            extra = {f"Z_{a}": b for a, b in Z.items()}; Z = Z["sea"]
        elif kind.startswith("sea"):
            nm = M.medium(SEA).n(LAMS)
            Z = np.stack([profiles(d[i:i + 1], cv[i:i + 1], n[i] + 0j, nm)[0] for i in range(k)])
        elif kind == "sub_train_k":
            Z = np.stack([profiles(d[i:i + 1], cv[i:i + 1], n[i] + 1j * kabs[i], nw)[0] for i in range(k)])
        elif kind in ("lognormal",) or kind.startswith("dist"):
            ln = np.ones(k, bool) if kind == "lognormal" else (np.arange(k) % 2 == 1)
            extra["lognormal"] = ln
            Z = np.stack([profiles(d[i:i + 1], cv[i:i + 1], n[i] + 0j, nw, dist="lognormal" if ln[i] else "gauss")[0] for i in range(k)])
        else:
            Z = np.stack([profiles(d[i:i + 1], cv[i:i + 1], n[i] + 0j, nw)[0] for i in range(k)])
    elif kind == "offset":
        offs = np.repeat([-0.03, -0.02, 0.02, 0.03], 20); k = len(offs)
        d = logu(0.11, 95, k); cv = rng.uniform(0.01, 0.05, k); dn = offs
        Z = np.stack([profiles(d[i:i + 1], cv[i:i + 1], n0 + dn[i] + 0j, nw)[0] for i in range(k)])
    os.makedirs(OUT, exist_ok=True)
    np.savez(fn, Z=Z, d=d, cv=cv, dn=dn, n=n0[None] + np.asarray(dn)[:, None], mat=m, **extra)


if __name__ == "__main__":
    sets = SETS if sys.argv[1:] == ["all"] else sys.argv[1:]
    for s in sets:
        for m in M7:
            t = time.time(); make(s, m); print(s, m, f"{time.time()-t:.0f} s", flush=True)
    print("DONE", sets, flush=True)
