"""Precomputed spheroid libraries (random-orientation T-matrix).

Reads the merged libraries of the shapebias_sim record
(doi:10.5281/zenodo.24417949): randomly oriented polymer spheroids in water,
computed with the Mishchenko & Travis T-matrix codes. Format per file
results/library_<MAT>.npz (P particles, L wavelengths, A angles):

  d_um [P] volume-equivalent diameter, k [P] shape index, eps [P] aspect ratio
  (eps = 2**(k/6), > 1 oblate, < 1 prolate), domain [P],
  lam0_um [L], theta_deg [A], Z11/Z12/Z22 [P, L, A] in um^2, csca/cext [P, L].

No Fortran is needed to read them. New shapes, sizes or angle grids require
building the T-matrix codes from that record (not-for-profit research use, see
its license). The library must cover the angles used for training, from 0 deg.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SpheroidLibrary:
    d_um: np.ndarray
    k: np.ndarray
    eps: np.ndarray
    domain: np.ndarray
    material: np.ndarray
    wavelengths_nm: tuple
    angles_deg: np.ndarray
    Z11: np.ndarray
    Z22: np.ndarray

    def subset(self, mask):
        return SpheroidLibrary(self.d_um[mask], self.k[mask], self.eps[mask], self.domain[mask],
                               self.material[mask], self.wavelengths_nm, self.angles_deg,
                               self.Z11[mask], self.Z22[mask])


def load(results_dir, materials=("PS", "PMMA", "PET", "PC")):
    """Read library_<material>.npz spheroid T-matrix libraries (shapebias_sim merge output)."""
    parts = []
    for m in materials:
        f = Path(results_dir) / f"library_{m}.npz"
        if f.exists():                      # load whatever materials the folder holds
            parts.append((m, np.load(f, allow_pickle=False)))
    if not parts:
        raise FileNotFoundError(f"no library_<material>.npz files in {results_dir}")
    first = parts[0][1]
    cat = lambda key: np.concatenate([z[key] for _, z in parts])
    return SpheroidLibrary(
        cat("d_um"), cat("k"), cat("eps"), cat("domain"),
        np.concatenate([np.full(len(z["d_um"]), m) for m, z in parts]),
        tuple(float(v) * 1000 for v in first["lam0_um"]), first["theta_deg"].copy(),
        cat("Z11"), cat("Z22"))


def polarimetric_indicator(z11, z22):
    """Mean |Z22/Z11 - 1| over angles and wavelengths; zero for spheres."""
    return np.abs(z22 / z11 - 1.0).mean(axis=(-1, -2))


def polydisperse(lib: SpheroidLibrary, material, k, d_center, cv):
    """Number-weighted Gaussian size average of the library entries of one material and shape.

    Sums the per-particle Z11 [um^2] of neighboring library sizes with Gaussian weights
    (the library is a uniform 0.02 um grid). Returns [L, A], or None if +/- 3 sigma is not
    covered by the library for this (material, k).
    """
    m = (lib.material == material) & (lib.k == k)
    d = lib.d_um[m]
    sig = cv * d_center
    if d.size == 0 or d_center - 3 * sig < d.min() - 1e-9 or d_center + 3 * sig > d.max() + 1e-9:
        return None
    w = np.exp(-0.5 * ((d - d_center) / sig) ** 2)
    sel = w > 1e-6
    if sel.sum() < 5:          # too few grid points across the distribution
        return None
    w = w[sel] / w[sel].sum()
    return np.tensordot(w, lib.Z11[m][sel], axes=1)


@dataclass
class ShapeLibrary:
    """Chebyshev / cylinder T-matrix library (random orientation, equal-volume diameter).
    shape: id per particle (T4a ... C125, see config_shapes.yaml of the generator)."""
    d_um: np.ndarray
    shape: np.ndarray
    np_order: np.ndarray
    eps: np.ndarray
    material: np.ndarray
    wavelengths_nm: tuple
    angles_deg: np.ndarray
    Z11: np.ndarray
    Z22: np.ndarray


def load_shapes(results_dir, materials=("PS", "PMMA", "PET", "PC", "PVC")) -> ShapeLibrary:
    """Read library_shapes_<material>.npz files (merge_shapes.py of the generator)."""
    import os
    parts = []
    for m in materials:
        f = os.path.join(results_dir, f"library_shapes_{m}.npz")
        if os.path.exists(f):
            parts.append((m, np.load(f, allow_pickle=False)))
    if not parts:
        raise FileNotFoundError(f"no library_shapes_*.npz in {results_dir}")
    z0 = parts[0][1]
    cat = lambda k: np.concatenate([z[k] for _, z in parts])
    return ShapeLibrary(cat("d_um"), cat("shape").astype(str), cat("np"), cat("eps"),
                        np.concatenate([np.full(len(z["d_um"]), m) for m, z in parts]),
                        tuple(np.round(z0["lam0_um"] * 1000, 6)), z0["theta_deg"], cat("Z11"), cat("Z22"))


def polydisperse_shape(lib: ShapeLibrary, material, shape, d_center, cv, min_points=5):
    """Gaussian number-weighted size average for one material and shape (as polydisperse())."""
    m = (lib.material == material) & (lib.shape == shape)
    d = lib.d_um[m]; sig = cv * d_center
    if d.size == 0 or d_center - 3 * sig < d.min() - 1e-9 or d_center + 3 * sig > d.max() + 1e-9:
        return None
    w = np.exp(-0.5 * ((d - d_center) / sig) ** 2); sel = w > 1e-6
    if sel.sum() < min_points:
        return None
    w = w[sel] / w[sel].sum()
    return np.tensordot(w, lib.Z11[m][sel], axes=1)
