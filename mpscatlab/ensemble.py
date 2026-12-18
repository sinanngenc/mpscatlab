"""Ensemble (suspension) measurements: size distribution and composition by regularized NNLS.

In the single-scattering limit the measured profile of a dilute suspension is the incoherent sum
of its particles,

    I_lambda(theta) = c * sum_j N_j K_lambda,j(theta),

with K the per-particle profile of basis j = (material, diameter) and N_j >= 0 the number of
particles in that basis cell. c is an unknown overall scale (concentration x detector gain); the
relative power of the wavelengths is assumed calibrated. N is retrieved by non-negative least
squares with relative-error weights (multiplicative noise) and a second-difference smoothness
penalty along log d for each material; the penalty weight is chosen by the discrepancy principle
for a stated noise level. This is the classical laser-diffraction inversion (ISO 13320), extended
to several materials and wavelengths. Binary or K-component mixtures with known components are
the special case of a kernel built from those components (see `fit_components`).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from . import forward, materials


def _bin(P, factor):
    if factor <= 1:
        return P
    a = (P.shape[-1] // factor) * factor
    return P[..., :a].reshape(*P.shape[:-1], -1, factor).mean(-1)


@dataclass
class Kernel:
    materials: tuple
    d_um: np.ndarray                 # [M] diameter grid (log-spaced)
    wavelengths_nm: tuple
    K: np.ndarray                    # [n_mat, M, L * A_pixels] per-particle profiles (um^2/sr)

    @property
    def n_basis(self):
        return self.K.shape[0] * self.K.shape[1]


def fine_profiles(material, d_um, wavelengths_nm=(405.0, 450.0, 520.0, 650.0), angles_deg=forward.DEFAULT_ANGLES,
                  medium="water", bin_factor=5, index_offset=0.0):
    """Monodisperse per-particle profiles [len(d), L * pixels] (building block for kernels and
    for simulated ensemble measurements)."""
    lam = np.asarray(wavelengths_nm, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.OutOfRangeWarning)
        nm = materials.medium(medium).n(lam); n = materials.get(material).n(lam) + index_offset
        return np.array([np.concatenate([_bin(forward.angular_profile(x, n[j], nm[j], lam[j], angles_deg), bin_factor)
                                         for j in range(len(lam))]) for x in d_um])


def build_kernel(materials_list=("PS",), d_range_um=(0.1, 100.0), n_sizes=120, wavelengths_nm=(405.0, 450.0, 520.0, 650.0),
                 angles_deg=forward.DEFAULT_ANGLES, medium="water", fine_step=0.004, bin_factor=5, index_offset=None):
    """Kernel on a log-spaced grid of n_sizes cells. Each cell is the Gaussian (in ln d, width =
    grid step) average of monodisperse profiles on a fine grid of relative step fine_step:
    at 100 um the Mie ripple period in d is below 1 um, so coarse quadrature would alias it."""
    d = np.geomspace(*d_range_um, n_sizes); step = np.log(d[1] / d[0])
    lo, hi = np.log(d_range_um[0]) - 3 * step, np.log(d_range_um[1]) + 3 * step
    df = np.exp(np.arange(lo, hi, fine_step))
    out = []
    for m in materials_list:
        Fp = fine_profiles(m, df, wavelengths_nm, angles_deg, medium, bin_factor, (index_offset or {}).get(m, 0.0))
        Wt = np.exp(-0.5 * ((np.log(df)[None, :] - np.log(d)[:, None]) / step) ** 2)
        out.append((Wt / Wt.sum(1, keepdims=True)) @ Fp)
    return Kernel(tuple(materials_list), d, tuple(np.asarray(wavelengths_nm, float)), np.array(out))


@dataclass
class Distribution:
    d_um: np.ndarray
    number: dict                     # material -> relative number per grid cell (sums to 1 over all)
    alpha: float
    residual_rms: float
    noise: float = 0.02

    @property
    def flagged(self):
        """Model mismatch: the best fit leaves a residual well above the stated noise (wrong
        material/index, medium, shape or multiple scattering). Threshold 1.5 x noise."""
        return self.residual_rms > 1.5 * self.noise

    def total(self):
        return sum(self.number.values())

    def fractions(self):
        """Number fraction per material."""
        return {m: float(v.sum()) for m, v in self.number.items()}

    def stats(self, weight="number"):
        """Median and geometric standard deviation of the (total) distribution; weight 'number' or 'volume'."""
        w = self.total() * (self.d_um ** 3 if weight == "volume" else 1.0)
        w = w / w.sum(); ld = np.log(self.d_um); c = np.cumsum(w)
        med = float(np.exp(np.interp(0.5, c, ld)))
        mu = (w * ld).sum(); sg = float(np.exp(np.sqrt((w * (ld - mu) ** 2).sum())))
        return med, sg


def invert(profile, kernel: Kernel, noise=0.02, alphas=np.logspace(-3, 1, 17), bin_factor=1, rel_err=None,
           free_scale=False, n_iter=8):
    """Size distribution (and composition over kernel.materials) from one measured profile.

    The unknowns are volume coefficients v_j (kernel per unit particle volume), regularized by
    second differences along log d within each material; number = v / (pi d^3 / 6).
    profile: [L, A_pixels] (already on the kernel's pixel grid) or [L, A] with bin_factor.
    noise: relative noise per pixel (weights and discrepancy principle: the smoothest solution whose
    residual is within 1.2 times the noise level, or within 1.2 times the smallest attainable residual
    when model error dominates, as with measured data), or
    rel_err: relative error per point, same shape as profile (e.g. from a measured data set).
    free_scale: one unknown scale factor per wavelength (data normalized separately at each
    wavelength, e.g. F11(theta) / F11(30 deg)); scales and distribution are found alternately.
    """
    y0 = _bin(np.asarray(profile, float), bin_factor)
    L = y0.shape[0]
    rel = (np.full(y0.shape, float(noise)) if rel_err is None else _bin(np.asarray(rel_err, float), bin_factor))
    nm, M = kernel.K.shape[:2]
    vol = np.tile(np.pi * kernel.d_um ** 3 / 6, nm)
    A = kernel.K.reshape(-1, kernel.K.shape[-1]).T / vol[None, :]      # per unit volume
    D2 = np.zeros((nm * (M - 2), nm * M))
    for i in range(nm):
        for j in range(M - 2):
            D2[i * (M - 2) + j, i * M + j:i * M + j + 3] = (1, -2, 1)
    scale = np.ones(L)

    def solve(yv):
        w = 1.0 / np.maximum(yv * rel.ravel(), 1e-300)              # whitened: residual 1 per point = 1 sigma
        Aw, yw = A * w[:, None], yv * w
        col = np.linalg.norm(Aw, axis=0); col[col == 0] = 1.0
        As = Aw / col
        Dv = D2 / col[None, :] * np.exp(np.mean(np.log(col)))
        target = np.sqrt(len(yw))
        best, r_min = None, None
        for a in alphas:                   # discrepancy principle: largest alpha with chi^2 <= tau^2 n (tau = 1.2);
            u, _ = nnls(np.vstack([As, a * Dv * np.linalg.norm(yw) / np.sqrt(len(yw))]),   # with measured data the bound is
                        np.r_[yw, np.zeros(len(Dv))], maxiter=50 * As.shape[1])            # raised to the smallest attainable
            r = np.linalg.norm(As @ u - yw)                                                # residual (model error)
            r_min = r if r_min is None else r_min
            if best is None or r <= 1.2 * max(target, r_min):
                best = (a, u / col, r)
            else:
                break
        return best

    for _ in range(n_iter if free_scale else 1):
        yv = (y0 * scale[:, None]).ravel()
        a, v, r = solve(yv)
        if not free_scale:
            break
        model = (A @ v).reshape(L, -1); w2 = 1.0 / np.maximum(y0 * rel, 1e-300) ** 2
        scale = np.sum(w2 * model * y0, 1) / np.sum(w2 * y0 * y0, 1)     # least squares scale per wavelength
        scale /= np.exp(np.mean(np.log(scale)))
    N = v / vol
    N = (N / N.sum() if N.sum() > 0 else N).reshape(nm, M)
    rms = float(r / np.sqrt(y0.size))                 # in units of the stated errors (1 = consistent)
    return Distribution(kernel.d_um, {m: N[i] for i, m in enumerate(kernel.materials)}, float(a),
                        rms * (float(noise) if rel_err is None else 1.0), float(noise) if rel_err is None else 1.0)


def fit_components(profile, component_profiles, noise=0.02):
    """Number fractions of K known components (e.g. a binary mixture of two certified bead
    populations) by weighted NNLS; component_profiles: [K, L, A] per-particle profiles on the
    same grid as profile. Returns fractions summing to 1 and the relative residual RMS."""
    y = np.asarray(profile, float).ravel(); C = np.asarray(component_profiles, float).reshape(len(component_profiles), -1).T
    w = 1.0 / np.maximum(y, 1e-300)
    x, r = nnls(C * w[:, None], y * w)
    return x / x.sum(), float(r / np.sqrt(len(y)))
