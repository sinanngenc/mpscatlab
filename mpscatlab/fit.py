"""Classical inversion by least-squares Mie fitting.

Two stages, as in library-search laser-diffraction software:
1. coarse: nearest entry of a monodisperse lookup table per candidate material
   (log-spaced diameters), compared in the same scale-free feature space as the ML models;
2. refine: bounded least squares on (log d, CV) for the best candidate materials,
   with the full polydisperse forward model.

The reduced chi-square of the final fit is a classical model-mismatch indicator.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import forward, materials


def bin_profile(Z, factor):
    """Average consecutive angle samples (detector pixel integration). Z [..., A] -> [..., A // factor]."""
    if factor <= 1:
        return Z
    a = (Z.shape[-1] // factor) * factor
    return Z[..., :a].reshape(*Z.shape[:-1], a // factor, factor).mean(-1)


def features(Z, factor=1):
    """[N, L, A] profiles -> [N, L * A'] log-normalized features after binning."""
    Zb = bin_profile(np.asarray(Z, float), factor)
    return forward.to_features(Zb).reshape(len(Zb), -1)


@dataclass
class FitResult:
    diameter_um: np.ndarray
    cv: np.ndarray
    material: np.ndarray
    chi2: np.ndarray          # mean squared feature residual
    seconds: np.ndarray       # wall time per inversion


class MieFitter:
    """Classical Mie fit: global search over the local minima of a monodisperse library residual for
    every material, then Nelder-Mead refinement of log d and CV; chi-square threshold by calibrate()."""
    def __init__(self, materials_list, wavelengths_nm, angles_deg, medium="water", bin_factor=1,
                 d_range_um=(0.1, 100.0), n_table=2500, n_candidates=4, n_quad=9, cv_starts=(0.015, 0.035), maxfev=60):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", materials.OutOfRangeWarning)
            self.lams = np.asarray(wavelengths_nm, float)
            self.n_med = materials.get(medium).n(self.lams)
            self.n_p = {m: materials.get(m).n(self.lams) for m in materials_list}
        self.th, self.bf, self.nq = np.asarray(angles_deg, float), bin_factor, n_quad
        self.lo, self.hi = d_range_um
        self.k = n_candidates
        self.cv_starts, self.maxfev = cv_starts, maxfev
        self.grid = np.geomspace(self.lo, self.hi, n_table)
        self.table = {m: features(np.array([[forward.angular_profile(d, n[j], self.n_med[j], l, self.th)
                                             for j, l in enumerate(self.lams)] for d in self.grid]), self.bf)
                      for m, n in self.n_p.items()}
        self.chi2_threshold = None

    def _model(self, mat, logd, cv):
        n = self.n_p[mat]
        Z = np.array([[forward.angular_profile(np.exp(logd), n[j], self.n_med[j], l, self.th, cv=cv, n_quad=self.nq)
                       for j, l in enumerate(self.lams)]])
        return features(Z, self.bf)[0]

    def _refine(self, x, mat, d0):
        """Nelder-Mead on (log d, CV): derivative-free, robust to the narrow ring-shaped basins."""
        lo, hi = np.log(self.lo), np.log(self.hi)

        def obj(p):
            u, c = p
            if not (lo <= u <= hi) or not (0.0 <= c <= 0.15):
                return 1e3
            return float(np.mean((self._model(mat, u, c) - x) ** 2))

        best = None
        for c0 in self.cv_starts:
            u0 = np.log(d0)
            sim = np.array([[u0, c0], [u0 + 0.004, c0], [u0, c0 + 0.008]])
            r = minimize(obj, [u0, c0], method="Nelder-Mead",
                         options=dict(initial_simplex=sim, maxfev=self.maxfev, xatol=1e-5, fatol=1e-9))
            cand = (float(np.exp(r.x[0])), float(r.x[1]), float(r.fun))
            if best is None or cand[2] < best[2]:
                best = cand
        return best

    def fit(self, X, starts=None):
        """X: [N, F] features. starts: optional list of [(material, d0), ...] per sample (hybrid mode)."""
        out = [], [], [], [], []
        for i, x in enumerate(np.asarray(X, float)):
            t = time.time()
            if starts is None:
                # global search: every local minimum of the library residual along d, for every
                # material; refine the n_candidates lowest (ring-shaped residuals have many basins)
                cands = []
                for m, T in self.table.items():
                    r = np.mean((T - x) ** 2, axis=1)
                    loc = np.where((r <= np.r_[np.inf, r[:-1]]) & (r <= np.r_[r[1:], np.inf]))[0]
                    cands += [(r[j], m, self.grid[j]) for j in loc]
                cands = [(m, d) for _, m, d in sorted(cands)[: self.k]]
            else:
                cands = starts[i]
            best = min((self._refine(x, m, d) + (m,) for m, d in cands), key=lambda r: r[2])
            for lst, v in zip(out, (best[0], best[1], best[3], best[2], time.time() - t)):
                lst.append(v)
        return FitResult(*(np.array(v) for v in out))

    def calibrate(self, X_spheres, false_flag_rate=0.05):
        """chi-square threshold from fits to known spheres (same false-flag rule as the kNN flag)."""
        self.chi2_threshold = float(np.quantile(self.fit(X_spheres).chi2, 1 - false_flag_rate))
        return self.chi2_threshold


def hybrid(inverter, fitter: "MieFitter", X_ml, X_fit=None, d_refine_max_um=1.0):
    """Recommended policy: ML for every particle, classical fit where the ML material call is
    weakest (predicted d < d_refine_max_um, default 1 um). In the 500-particle benchmark this
    raises material accuracy from 87 % to 96 % at about 20 s per refined particle.
    X_ml: features for the inverter; X_fit: features for the fitter (default X_ml).
    Returns the inverter Prediction with diameter_um and material replaced where refined, and
    the boolean mask of refined particles."""
    p = inverter.predict(X_ml)
    sel = np.where(p.diameter_um < d_refine_max_um)[0]
    if sel.size:
        Xf = np.asarray(X_ml if X_fit is None else X_fit, float)[sel]
        r = fitter.fit(Xf)
        p.diameter_um = p.diameter_um.copy(); p.material = p.material.astype(object).copy()
        p.diameter_um[sel] = r.diameter_um; p.material[sel] = r.material
    mask = np.zeros(len(p.diameter_um), bool); mask[sel] = True
    return p, mask
