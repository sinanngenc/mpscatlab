"""Forward model: angular scattering profiles of homogeneous spheres (Lorenz-Mie).

Mie series from miepython. Angles are scattering angles in the host medium.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np

# miepython's numba backend is ~35x faster here; it is chosen at import time.
if importlib.util.find_spec("numba") is not None:
    os.environ.setdefault("MIEPYTHON_USE_JIT", "1")
import miepython  # noqa: E402

JIT = bool(getattr(miepython, "USE_JIT", False))

# Angle grids (degrees, scattering angle in the host medium).
DEFAULT_ANGLES = np.linspace(0.0, 180.0, 4501)  # full range, 0.04 deg: >= 4 points per ring up to d = 100 um at 405 nm in water


def ring_spacing_deg(d_um, wavelength_nm, n_medium):
    """Approximate angular period of the Mie interference rings, lambda_med / d (radians -> degrees)."""
    return np.degrees((wavelength_nm / 1000.0 / float(np.real(n_medium))) / d_um)


def recommended_step_deg(d_max_um, wavelength_min_nm, n_medium, points_per_ring=4):
    """Largest angular step that still samples the finest rings with points_per_ring points."""
    return ring_spacing_deg(d_max_um, wavelength_min_nm, n_medium) / points_per_ring


def check_sampling(angles_deg, d_max_um, wavelength_min_nm, n_medium, points_per_ring=4):
    """Warn if the angle grid is too coarse for the largest particle (ring aliasing)."""
    step = float(np.max(np.diff(np.asarray(angles_deg, float))))
    need = recommended_step_deg(d_max_um, wavelength_min_nm, n_medium, points_per_ring)
    if step > need:
        import warnings
        warnings.warn(f"angle step {step:.3f} deg > {need:.3f} deg needed for d = {d_max_um} um at "
                      f"{wavelength_min_nm} nm: interference rings will alias", stacklevel=2)
        return False
    return True


def _single(d_um, m_rel, n_med, lam_nm, mu):
    """Scattered intensity per particle, proportional to dC_sca/dOmega (um^2/sr)."""
    x = np.pi * d_um * n_med / (lam_nm / 1000.0)
    i = miepython.i_unpolarized(m_rel, x, mu, norm="qsca")   # integrates to Q_sca over 4 pi
    return i * np.pi * (d_um / 2.0) ** 2


def angular_profile(d_um, n_particle, n_medium, wavelength_nm, angles_deg=DEFAULT_ANGLES,
                    cv=0.0, n_quad=9):
    """Number-weighted unpolarized intensity for spheres of mean diameter d_um.

    cv: coefficient of variation of a Gaussian size distribution (0 = monodisperse).
    Returns an array with the shape of angles_deg, in um^2/sr per particle.
    """
    mu = np.cos(np.radians(np.asarray(angles_deg, float)))
    n_med = float(np.real(n_medium))
    m_rel = complex(n_particle) / n_med
    if cv <= 0:
        return _single(d_um, m_rel, n_med, wavelength_nm, mu)
    z, w = np.polynomial.hermite_e.hermegauss(n_quad)      # probabilists' Gauss-Hermite
    w = w / w.sum()
    out = np.zeros_like(mu)
    for zi, wi in zip(z, w):
        d = d_um * (1.0 + cv * zi)
        if d > 0:
            out += wi * _single(d, m_rel, n_med, wavelength_nm, mu)
    return out


def coated_profile(d_core_um, shell_um, n_core, n_shell, n_medium, wavelength_nm, angles_deg=DEFAULT_ANGLES,
                   cv=0.0, n_quad=9):
    """Core-shell sphere (e.g. biofilm or weathered surface layer), same units and size
    distribution as angular_profile (cv applies to the core diameter, shell thickness fixed).
    Uses the MIT-licensed core-shell solution in mpscatlab.coated (Bohren & Huffman 1983, eq. 8.2),
    validated against scattnlay (Pena & Pal, Comput. Phys. Commun. 180, 2348 (2009)) in the tests.
    """
    from . import coated
    mu = np.cos(np.radians(np.asarray(angles_deg, float)))
    n_med = float(np.real(n_medium)); lam = wavelength_nm / 1000.0 / n_med; k = 2 * np.pi / lam
    mc, ms = complex(n_core) / n_med, complex(n_shell) / n_med

    def one(dc):
        a, b = coated.coefficients(np.pi * dc / lam, np.pi * (dc + 2 * shell_um) / lam, mc, ms)
        S1, S2 = coated.amplitudes(a, b, mu)
        return (np.abs(S1) ** 2 + np.abs(S2) ** 2) / (2 * k * k)
    if cv <= 0:
        return one(d_core_um)
    z, w = np.polynomial.hermite_e.hermegauss(n_quad); w = w / w.sum()
    return sum(wi * one(d_core_um * (1 + cv * zi)) for zi, wi in zip(z, w) if d_core_um * (1 + cv * zi) > 0)


def mixture_profile(profiles, number_fractions):
    """Incoherent (single-scattering) sum of component profiles."""
    p = np.asarray(profiles, float)
    f = np.asarray(number_fractions, float)
    return (f[:, None] * p).sum(axis=0)


def to_features(profile):
    """Scale-free descriptor: log10 of the profile divided by its mean.

    Absolute intensity is not used, so the descriptor matches a camera
    measurement with unknown gain.
    """
    p = np.asarray(profile, float)
    return np.log10(p / p.mean(axis=-1, keepdims=True))


def optical_depth(d_um, n_particle, n_medium, wavelength_nm, number_per_ml, path_mm):
    """Single-scattering check: extinction optical depth tau = C_ext * N * L of a monodisperse
    suspension (d in um, N in particles per mL, path L in mm). The engine's forward model and
    inversion assume single scattering; tau < 0.1 is a common working criterion. For a
    polydisperse sample, sum tau over the size classes. Returns tau."""
    m = complex(n_particle) / complex(n_medium).real
    qext = float(np.real(miepython.efficiencies(m, d_um, wavelength_nm / 1000.0 / complex(n_medium).real)[0]))
    c_ext_um2 = qext * np.pi * d_um ** 2 / 4
    return c_ext_um2 * 1e-8 * number_per_ml * (path_mm / 10.0)   # um^2 -> cm^2, N per cm^3, L in cm


def single_scattering_check(d_um, n_particle, n_medium, wavelength_nm, number_per_ml, path_mm, limit=0.1):
    """(ok, tau): warns with SingleScatteringWarning when tau exceeds `limit`."""
    import warnings
    tau = optical_depth(d_um, n_particle, n_medium, wavelength_nm, number_per_ml, path_mm)
    if tau > limit:
        warnings.warn(f"optical depth {tau:.3g} > {limit}: multiple scattering not negligible; dilute the sample or "
                      "shorten the path", SingleScatteringWarning, stacklevel=2)
    return tau <= limit, tau


class SingleScatteringWarning(UserWarning):
    """Sample too concentrated for the single-scattering model."""
