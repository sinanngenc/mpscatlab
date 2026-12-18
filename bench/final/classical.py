"""S13: classical Mie fit vs the final ML inverter on identical features (final configuration).

Test: 10 particles per polymer (default; 100 on a workstation) from the band test set (7 polymers, index offsets inside the band),
spread evenly over 0.11-95 um; features with the final noise model (0.2 deg pixels, 2 % per pixel).
The fitter searches the 7 polymers at their nominal index (global search over all local minima of a
2500-entry monodisperse table per polymer, 4 best refined with Nelder-Mead on log d and CV from two
CV starts). chi2 threshold: 95th percentile over fits to 40 calibration spheres. The ML inverter is
the final model (seed 0) applied to the same feature vectors. Hybrid: ML, with the fit where ML
predicts d < 1 um.
usage: python -m bench.final.classical [workers] [particles_per_polymer]   (default 2, 10; full scale: 12 100)
"""
import multiprocessing as mp, sys, time
import numpy as np
from mpscatlab import fit as FT, forward as F, materials as M
from bench.common import LAMS, M7, feats_pixel
from bench.final.common import data, inverter, save, Timer

_f = None


def _one(x):
    r = _f.fit(x[None, :])
    return float(r.diameter_um[0]), float(r.cv[0]), str(r.material[0]), float(r.chi2[0]), float(r.seconds[0])


def run(workers=2, n_per=10):
    global _f
    T = Timer("S13"); rng = np.random.default_rng(13000)
    inv = inverter(np.random.default_rng(1900), seed=0)
    Zte, Dte, Mte, _, _ = data("test"); Zca, Dca, Mca, _, _ = data("cal")
    sel = np.concatenate([np.where(Mte == m)[0][np.argsort(Dte[Mte == m])][np.linspace(0, 99, n_per).round().astype(int)] for m in M7])
    cal = rng.choice(len(Dca), max(40, 4 * n_per), replace=False)
    X, Xc = feats_pixel(Zte[sel], rng), feats_pixel(Zca[cal], rng); D, Mt = Dte[sel], Mte[sel]
    _f = FT.MieFitter(M7, LAMS, F.DEFAULT_ANGLES, bin_factor=5, n_table=2500, n_candidates=4, cv_starts=(0.015, 0.035), maxfev=60)
    T("table")
    with mp.get_context("fork").Pool(workers) as pool:
        te = pool.map(_one, list(X), chunksize=1); T("test fits")
        ca = pool.map(_one, list(Xc), chunksize=1); T("cal fits")
    d, cv, mat, chi2, sec = map(np.array, zip(*te)); thr = float(np.quantile([c[3] for c in ca], .95))
    t = time.time(); p = inv.predict(X); tml = (time.time() - t) / len(X)
    G = np.array([M.group_of(m) for m in Mt]); g = lambda a: np.array([M.group_of(str(m)) for m in a])
    hy_d, hy_m = p.diameter_um.copy(), p.material.astype(object).copy(); r = p.diameter_um < 1
    hy_d[r], hy_m[r] = d[r], mat[r]
    res = {"n": int(len(D)), "chi2_threshold": thr}
    for name, dd, mm, fl, s in (("fit", d, mat, chi2 > thr, float(sec.mean())), ("ml", p.diameter_um, p.material, p.flagged, tml),
                                ("hybrid", hy_d, hy_m, p.flagged, float(sec[r].sum() / len(D) + tml))):
        e = np.abs(dd / D - 1)
        res[name] = {"median_err": float(np.median(e)), "p90_err": float(np.quantile(e, .9)), "frac_err_gt_5pct": float(np.mean(e > .05)),
                     "polymer_acc": float(np.mean(mm == Mt)), "group_acc": float(np.mean(g(mm) == G)), "flag": float(np.mean(fl)),
                     "mean_s": s}
        for lo, hi in [(0.1, 1), (1, 10), (10, 100)]:
            q = (D >= lo) & (D < hi)
            res[name][f"{lo}-{hi}"] = {"n": int(q.sum()), "median_err": float(np.median(e[q])), "group_acc": float(np.mean(g(mm[q]) == G[q])),
                                       "polymer_acc": float(np.mean(mm[q] == Mt[q])), "frac_err_gt_5pct": float(np.mean(e[q] > .05))}
    res["fit"]["median_s"] = float(np.median(sec))
    save("S13_classical" + ("" if n_per == 10 else f"_n{n_per}"), res); T("done")
    return res


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 2, int(sys.argv[2]) if len(sys.argv) > 2 else 10)
