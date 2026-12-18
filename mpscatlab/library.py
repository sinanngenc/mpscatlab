"""Training-library generation from the forward model."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from . import forward, materials

DEFAULT_WAVELENGTHS = (405.0, 450.0, 520.0, 650.0)


@dataclass
class Library:
    X: np.ndarray            # (N, n_wavelengths * n_angles) features
    diameter_um: np.ndarray  # (N,)
    material: np.ndarray     # (N,) str
    n_real: np.ndarray       # (N, n_wavelengths) particle index at each wavelength
    wavelengths_nm: tuple
    angles_deg: np.ndarray
    cv: np.ndarray           # (N,)


def generate(materials_list=("PS", "PMMA", "PET", "PVC", "PC"), d_range_um=(0.1, 100.0), n_sizes=300,
             wavelengths_nm=DEFAULT_WAVELENGTHS, angles_deg=forward.DEFAULT_ANGLES,
             medium="water", cv_range=(0.01, 0.05), seed=0, index_jitter=0.0, sizes="log", k_range=None):
    """Sphere library: sizes x materials, random CV per sample, all wavelengths stacked.

    index_jitter: half-width of a constant index offset drawn per sample (float for all
    materials, dict per material, or "band" for materials.INDEX_BAND with the default 0.01).
    sizes: "log" (log-spaced grid) or "random" (log-uniform draws).
    k_range: e.g. (1e-6, 3e-4) draws an absorption index log-uniformly per sample (absorption-aware
    training for weathered or lightly pigmented particles; benchmark 18). None: non-absorbing."""
    rng = np.random.default_rng(seed)
    med = materials.medium(medium)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.OutOfRangeWarning)
        n_med = med.n(np.array(wavelengths_nm))
        mats = {m: materials.get(m).n(np.array(wavelengths_nm)) for m in materials_list}
    if index_jitter == "band":
        jit = {m: materials.INDEX_BAND.get(m, materials.DEFAULT_INDEX_BAND) for m in materials_list}
    elif isinstance(index_jitter, dict):
        jit = {m: index_jitter.get(m, 0.0) for m in materials_list}
    else:
        jit = {m: float(index_jitter) for m in materials_list}
    X, D, MAT, NR, CV = [], [], [], [], []
    for name, n_p0 in mats.items():
        grid = (np.geomspace(*d_range_um, n_sizes) if sizes == "log"
                else np.exp(rng.uniform(*np.log(d_range_um), n_sizes)))
        for d in grid:
            cv = rng.uniform(*cv_range)
            n_p = n_p0 + (rng.uniform(-jit[name], jit[name]) if jit[name] else 0.0)
            if k_range is not None:
                n_p = n_p + 1j * np.exp(rng.uniform(*np.log(k_range)))
            feats = [forward.to_features(forward.angular_profile(d, n_p[k], n_med[k], lam, angles_deg, cv=cv))
                     for k, lam in enumerate(wavelengths_nm)]
            X.append(np.concatenate(feats)); D.append(d); MAT.append(name)
            NR.append(n_p.real); CV.append(cv)
    return Library(np.array(X), np.array(D), np.array(MAT), np.array(NR),
                   tuple(wavelengths_nm), np.asarray(angles_deg), np.array(CV))


@dataclass
class IndexLibrary:
    X: np.ndarray            # (N, L*A) features
    diameter_um: np.ndarray  # (N,)
    n_real: np.ndarray       # (N, L)
    cauchy: np.ndarray       # (N, 2) A, B with n = A + B / lam_um**2
    wavelengths_nm: tuple
    angles_deg: np.ndarray


# Default Cauchy box: two-term fits of the five bundled polymers (PS, PMMA, PET, PVC, PC;
# Zhang et al. 2020) at 405/450/520/650 nm give A = 1.479-1.559 and B = 0.0046-0.0124 um^2,
# each within 1.1e-3 of the data. The box adds a margin on both sides and covers the
# nominal PE/PP bands (materials.INDEX_BAND).
CAUCHY_A = (1.45, 1.585)   # widened to cover the PE/PP bands and +/-0.01 offsets
CAUCHY_B = (0.003, 0.014)


def generate_cauchy(n_samples=4000, d_range_um=(0.1, 100.0), A_range=CAUCHY_A, B_range=CAUCHY_B,
                    wavelengths_nm=DEFAULT_WAVELENGTHS, angles_deg=forward.DEFAULT_ANGLES,
                    medium="water", cv_range=(0.01, 0.05), k_imag=0.0, seed=0):
    """Random spheres with a continuous two-term Cauchy index, for n(lambda) regression."""
    rng = np.random.default_rng(seed)
    lam = np.asarray(wavelengths_nm, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.OutOfRangeWarning)
        n_med = materials.medium(medium).n(lam)
    d = np.exp(rng.uniform(*np.log(d_range_um), n_samples))   # log-uniform
    A = rng.uniform(*A_range, n_samples); B = rng.uniform(*B_range, n_samples)
    cv = rng.uniform(*cv_range, n_samples)
    nr = A[:, None] + B[:, None] / (lam / 1000.0) ** 2
    X = np.empty((n_samples, len(lam) * len(angles_deg)))
    for i in range(n_samples):
        X[i] = np.concatenate([forward.to_features(forward.angular_profile(
            d[i], nr[i, j] + 1j * k_imag, n_med[j], lam[j], angles_deg, cv=cv[i])) for j in range(len(lam))])
    return IndexLibrary(X, d, nr, np.c_[A, B], tuple(wavelengths_nm), np.asarray(angles_deg))


def select_wavelengths(lib: Library, keep_nm):
    """Feature columns for a subset of wavelengths (for leave-one-wavelength-out tests)."""
    na = len(lib.angles_deg)
    idx = [lib.wavelengths_nm.index(w) for w in keep_nm]
    cols = np.concatenate([np.arange(i * na, (i + 1) * na) for i in idx])
    return lib.X[:, cols]


def save(lib: Library, path):
    """Write a sphere library to a compressed .npz file."""
    np.savez_compressed(path, X=lib.X, diameter_um=lib.diameter_um, material=lib.material, n_real=lib.n_real,
                        wavelengths_nm=np.array(lib.wavelengths_nm), angles_deg=lib.angles_deg, cv=lib.cv)


def load(path) -> Library:
    """Read a library written by save()."""
    z = np.load(path, allow_pickle=False)
    return Library(z["X"], z["diameter_um"], z["material"], z["n_real"], tuple(z["wavelengths_nm"].tolist()),
                   z["angles_deg"], z["cv"])
