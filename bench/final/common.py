"""Final configuration shared by every study of bench/run_all.py.

7 polymers with index bands (bench.simdata_band; training: 300 log-spaced sizes 0.1-100 um plus 200
log-uniform 0.1-1 um per polymer), water 20 C, 4 wavelengths, 0-180 deg simulated
at 0.04 deg and averaged to 0.2 deg pixels, 2 % independent noise per pixel, Inverter with PCA 100
(other settings default: k = 10, 5 % false-flag rate, alpha = 0.1). Absorption-aware variant:
training/calibration from band_k3e-04 (k log-uniform 1e-6-3e-4).
"""
import json, os, time
import numpy as np
from mpscatlab import inverse as I, materials as M
from bench.common import DATA, LAMS, M7, feats_pixel, loadb

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "final")
PCA = 100; BIN = 5; NOISE = 0.02
CONFIG = {"polymers": M7, "index_bands": "materials.INDEX_BAND (default +/-0.01)",
          "library": "per polymer: train 300 log-spaced 0.1-100 um + 200 log-uniform 0.1-1 um; cal 100 and test 100 log-uniform; CV 1-5 %",
          "conformal": "normalized (per-tree spread) Mondrian split conformal; finite-sample flag threshold; temperature-calibrated probabilities", "medium": "water 20 C (Daimon 2007)",
          "wavelengths_nm": list(LAMS), "angles": "0-180 deg, simulated 0.04 deg, 0.2 deg pixels", "noise": "2 % per pixel",
          "pca": PCA, "k_neighbors": 10, "false_flag_rate": 0.05, "alpha": 0.1}


SUB = {"": "sub_train", "_k3e-04": "sub_train_k"}   # submicron densification (200 per polymer, 0.1-1 um)


def load(kind, variant="", sub=True):
    """variant '' (non-absorbing) or '_k3e-04' (absorption-aware); returns Z, d, material, n, cv.
    The training set includes the submicron densification unless sub=False."""
    Z, D, Mm, N, CV = [], [], [], [], []
    for m in M7:
        files = [f"{DATA}/band{variant}/{kind}_{m}.npz"] + ([f"{DATA}/final/{SUB[variant]}_{m}.npz"] if kind == "train" and sub else [])
        for fn in files:
            z = np.load(fn)
            Z.append(z["Z"]); D.append(z["d"]); Mm += [m] * len(z["d"]); N.append(z["n"]); CV.append(z["cv"])
    return np.concatenate(Z), np.concatenate(D), np.array(Mm), np.concatenate(N), np.concatenate(CV)


_CACHE = {}


def data(kind, variant="", sub=True):
    key = (kind, variant, sub)
    if key not in _CACHE:
        _CACHE[key] = load(kind, variant, sub)
    return _CACHE[key]


def inverter(rng, variant="", seed=0, cols=None, noise=NOISE, bin_factor=BIN, featfun=None, sub=True, **kw):
    """Inverter trained and calibrated in the final configuration (or a stated deviation)."""
    f = featfun or (lambda Z: feats_pixel(Z, rng, noise=noise, bin_factor=bin_factor, cols=cols))
    Ztr, Dtr, Mtr, _, _ = data("train", variant, sub); Zca, Dca, Mca, _, _ = data("cal", variant)
    kw = {"n_components": PCA, "seed": seed, **kw}
    return I.Inverter(**kw).fit(f(Ztr), Dtr, Mtr, f(Zca), Dca, Mca)


def metrics(p, d, mat, decades=True):
    e = np.abs(p.diameter_um / d - 1); u = ~p.flagged; cov = (d >= p.d_low) & (d <= p.d_high)
    g = np.array([M.group_of(m) for m in mat])
    r = {"n": int(len(d)), "median_err": float(np.median(e)), "p90_err": float(np.quantile(e, .9)),
         "flag": float(p.flagged.mean()), "coverage": float(cov.mean()),
         "coverage_unflagged": float(cov[u].mean()) if u.any() else None,
         "median_err_unflagged": float(np.median(e[u])) if u.any() else None,
         "polymer_acc": float(np.mean(p.material == mat)), "group_acc": float(np.mean(p.index_group == g))}
    if decades:
        for lo, hi in [(0.1, 1), (1, 10), (10, 100)]:
            s = (d >= lo) & (d < hi)
            if s.any():
                r[f"{lo}-{hi}"] = {"n": int(s.sum()), "median_err": float(np.median(e[s])), "flag": float(p.flagged[s].mean()),
                                   "coverage": float(cov[s].mean()), "group_acc": float(np.mean(p.index_group[s] == g[s]))}
    return r


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    obj = {"config": CONFIG, **obj}
    json.dump(obj, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)


class Timer:
    def __init__(self, name):
        self.name, self.t = name, time.time()

    def __call__(self, msg):
        print(f"[{self.name} {time.time()-self.t:6.0f}s] {msg}", flush=True)
