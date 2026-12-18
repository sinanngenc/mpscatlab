"""Shared loading, noise and feature helpers for the benchmarks."""
import numpy as np

from mpscatlab import fit as FT, forward as F, inverse as I

import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
# generated benchmark data (several GB); override with MPSCATLAB_DATA
DATA = _os.environ.get("MPSCATLAB_DATA", _os.path.join(ROOT, "benchdata"))
# T-matrix libraries (Zenodo record of shapebias_sim): spheroids (library_<MAT>.npz) and
# Chebyshev / cylinders (library_shapes_<MAT>.npz); override with MPSCATLAB_TMATRIX
TMATRIX = _os.environ.get("MPSCATLAB_TMATRIX", _os.path.join(ROOT, "tlib"))
MATS = ["PC", "PET", "PMMA", "PS", "PVC"]
LAMS = [405.0, 450.0, 520.0, 650.0]
BIN = 5            # 0.04 deg simulation grid averaged in 5-sample bins: 0.2 deg detector pixels
NOISE = 0.02


def load(kind, mats=MATS):
    Z, D, M, CV = [], [], [], []
    for m in mats:
        z = np.load(f"{DATA}/{kind}_{m}.npz")
        Z.append(z["Z"]); D.append(z["d"]); CV.append(z["cv"]); M += [m] * len(z["d"])
    return np.concatenate(Z), np.concatenate(D), np.array(M), np.concatenate(CV)


def feats(Z, rng, noise=NOISE, cols=None, bin_factor=BIN):
    Z = Z if cols is None else Z[:, :, cols]
    return FT.features(I.add_noise(Z.astype(float), noise, rng), bin_factor)


def angles(cols=None):
    th = F.DEFAULT_ANGLES if cols is None else F.DEFAULT_ANGLES[cols]
    a = (len(th) // BIN) * BIN
    return th[:a].reshape(-1, BIN).mean(1)


def subset(d, mats, per_material=5):
    """Test indices spread evenly over the size range of each material."""
    out = []
    for m in MATS:
        idx = np.where(mats == m)[0]
        idx = idx[np.argsort(d[idx])]
        out += list(idx[np.linspace(0, len(idx) - 1, per_material).round().astype(int)])
    return np.array(out)


BAND = f"{DATA}/band"
M7 = ["PC", "PE", "PET", "PMMA", "PP", "PS", "PVC"]


def loadb(kind, mats=M7):
    """Index-band data (bench.simdata_band): Z, d, material, n(lambda) per particle."""
    Z, D, M, N = [], [], [], []
    for m in mats:
        z = np.load(f"{BAND}/{kind}_{m}.npz"); Z.append(z["Z"]); D.append(z["d"]); N.append(z["n"]); M += [m] * len(z["d"])
    return np.concatenate(Z), np.concatenate(D), np.array(M), np.concatenate(N)


def feats_pixel(Z, rng, noise=NOISE, bin_factor=BIN, cols=None):
    """Detector pixels first (average of bin_factor samples), then independent noise per pixel.
    Same code path as the package (mpscatlab.pipeline.pixel_integrate / features)."""
    from mpscatlab import pipeline
    Z = Z if cols is None else Z[:, :, cols]
    return pipeline.features(pipeline.pixel_integrate(Z, bin_factor), noise, rng)
