"""End-to-end single-particle pipeline with the defaults used for every result in the paper.

Defaults (the "final configuration"): 7 polymers (PC, PE, PET, PMMA, PP, PS, PVC) with
per-particle index offsets from materials.INDEX_BAND, water at 20 C, 405/450/520/650 nm,
0-180 deg simulated at 0.04 deg and integrated into 0.2 deg detector pixels, 2 % independent
noise per pixel in training, 300 log-spaced training sizes and 100 log-uniform calibration sizes
per polymer over 0.1-100 um, Gaussian CV 1-5 %, Inverter with PCA 100 (k = 10, 5 % false-flag
rate, 90 % conformal intervals and prediction sets).

    model = pipeline.train()                       # about 15 min on two cores; save it once
    model.save("model.pkl")
    model = pipeline.Model.load("model.pkl")
    result = model.predict(angles_deg, I)          # I: [L, A] or [N, L, A] measured intensities
"""
from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import forward, inverse, materials

DEFAULT_MATERIALS = ("PC", "PE", "PET", "PMMA", "PP", "PS", "PVC")
DEFAULT_WAVELENGTHS = (405.0, 450.0, 520.0, 650.0)


def pixel_integrate(Z, bin_factor):
    """Average bin_factor consecutive angle samples: detector pixels. Z [..., A] -> [..., A // bin_factor]."""
    Z = np.asarray(Z, float)
    if bin_factor <= 1:
        return Z
    a = (Z.shape[-1] // bin_factor) * bin_factor
    return Z[..., :a].reshape(*Z.shape[:-1], -1, bin_factor).mean(-1)


def pixel_angles(angles_deg, bin_factor):
    """Centers of the detector pixels formed by pixel_integrate."""
    return pixel_integrate(np.asarray(angles_deg, float), bin_factor)


def features(P, noise=0.0, rng=None):
    """Pixel intensities [N, L, A] -> features [N, L * A] (log10(I / mean I) per wavelength),
    after independent multiplicative noise per pixel (training and benchmarks)."""
    P = np.asarray(P, float)
    if noise > 0:
        P = inverse.add_noise(P, noise, rng if rng is not None else np.random.default_rng())
    return forward.to_features(P).reshape(len(P), -1)


def detector_features(P, rng, angles_deg, hdr=(1.0, 16.0, 256.0), offset_range_deg=0.0, background_range=0.0, **kw):
    """Detector-aware training features: camera model (inverse.detector) on pixel intensities with a
    random angle offset U(-offset_range, offset_range) and stray-light background U(0, background_range)
    per profile (the nuisance ranges of the user's instrument)."""
    n = len(P)
    off = rng.uniform(-offset_range_deg, offset_range_deg, n) if offset_range_deg else 0.0
    bg = rng.uniform(0, background_range, n) if background_range else 0.0
    return forward.to_features(inverse.detector(P, rng, angles_deg=angles_deg, hdr=hdr, angle_offset_deg=off,
                                                background=bg, **kw)).reshape(n, -1)


def simulate(materials_list, d_um, cv, index_offset, wavelengths_nm=DEFAULT_WAVELENGTHS, angles_deg=forward.DEFAULT_ANGLES,
             medium="water", k_abs=None):
    """Raw intensity profiles [N, L, A] for spheres: material, diameter, CV, constant index offset (and
    optional absorption index) per particle."""
    lam = np.asarray(wavelengths_nm, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.OutOfRangeWarning)
        nm = materials.medium(medium).n(lam)
        n0 = {m: materials.get(m).n(lam) for m in set(materials_list)}
    out = np.empty((len(d_um), len(lam), len(angles_deg)))
    for i, (m, d, c, dn) in enumerate(zip(materials_list, d_um, cv, index_offset)):
        n = n0[m] + dn + (1j * k_abs[i] if k_abs is not None else 0)
        for j in range(len(lam)):
            out[i, j] = forward.angular_profile(d, n[j], nm[j], lam[j], angles_deg, cv=c)
    return out


def draw(materials_list, n_per, d_range_um, rng, log_grid, index_band=True, cv_range=(0.01, 0.05), k_range=None):
    """Particle parameters: per polymer, n_per sizes (log grid or log-uniform), CV, index offset, k."""
    M, D, C, DN, K = [], [], [], [], []
    for m in materials_list:
        d = np.geomspace(*d_range_um, n_per) if log_grid else np.exp(rng.uniform(*np.log(d_range_um), n_per))
        b = materials.INDEX_BAND.get(m, materials.DEFAULT_INDEX_BAND) if index_band else 0.0
        M += [m] * n_per; D.append(d); C.append(rng.uniform(*cv_range, n_per)); DN.append(rng.uniform(-b, b, n_per))
        K.append(np.exp(rng.uniform(*np.log(k_range), n_per)) if k_range else np.zeros(n_per))
    return np.array(M), np.concatenate(D), np.concatenate(C), np.concatenate(DN), (np.concatenate(K) if k_range else None)


@dataclass
class Model:
    inverter: inverse.Inverter
    materials: tuple
    wavelengths_nm: tuple
    medium: str
    angles_deg: np.ndarray          # simulation grid
    bin_factor: int
    noise: float
    info: dict = field(default_factory=dict)

    @property
    def pixel_angles_deg(self):
        return pixel_angles(self.angles_deg, self.bin_factor)

    def to_pixels(self, angles_deg, I):
        """Measured intensities [.., L, A'] on any angle grid -> the model's pixel grid.
        Data already on the pixel grid pass through; otherwise log-intensity is interpolated
        (the measured range must cover the model's pixel range)."""
        I = np.asarray(I, float); th = np.asarray(angles_deg, float); tp = self.pixel_angles_deg
        if I.ndim == 2:
            I = I[None]
        if I.shape[1] != len(self.wavelengths_nm):
            raise ValueError(f"expected {len(self.wavelengths_nm)} wavelength channels, got {I.shape[1]}")
        if th.size == tp.size and np.allclose(th, tp, atol=1e-6):
            return I
        if th.size == self.angles_deg.size and np.allclose(th, self.angles_deg, atol=1e-6):
            return pixel_integrate(I, self.bin_factor)
        if th.min() > tp.min() + 1e-6 or th.max() < tp.max() - 1e-6:
            raise ValueError(f"measured angles {th.min():g}-{th.max():g} deg do not cover the model's "
                             f"{tp.min():g}-{tp.max():g} deg; train a model on the measured window")
        o = np.argsort(th)
        return np.exp(np.array([[np.interp(tp, th[o], np.log(np.clip(I[i, j, o], 1e-300, None)))
                                 for j in range(I.shape[1])] for i in range(len(I))]))

    def predict(self, angles_deg, I):
        """Prediction (diameter, polymer, index group, mismatch flag, 90 % interval) plus
        conformal prediction sets for polymer and index group."""
        X = features(self.to_pixels(angles_deg, I))
        p = self.inverter.predict(X)
        p.polymer_set, p.group_set = self.inverter.prediction_sets(X)
        return p

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)


def train(materials_list=DEFAULT_MATERIALS, medium="water", wavelengths_nm=DEFAULT_WAVELENGTHS, theta_max_deg=180.0,
          step_deg=0.04, pixel_deg=0.2, noise=0.02, d_range_um=(0.1, 100.0), n_train=300, n_cal=100, n_submicron=200,
          index_band=True, k_range=None, n_components=100, seed=0, progress=None, detector=None):
    """Build training and calibration libraries and fit the inverter (final configuration by default).
    n_submicron: extra log-uniform training sizes per polymer between d_min and 1 um (where the polymer
    signal is weakest; skipped when d_min >= 1 um).
    k_range: e.g. (1e-6, 3e-4) for absorption-aware training. progress: optional callable(fraction).
    detector: None (multiplicative noise per pixel) or keyword arguments of detector_features, e.g.
    dict(hdr=(1, 16, 256), offset_range_deg=0.25, background_range=1e-3) for detector-aware training."""
    rng = np.random.default_rng(seed)
    th = np.round(np.arange(0.0, theta_max_deg + step_deg / 2, step_deg), 10)
    b = max(1, int(round(pixel_deg / step_deg)))
    n_sub = n_submicron if d_range_um[0] < 1.0 else 0
    sets = []; total = (n_train + n_sub + n_cal) * len(materials_list); done = 0
    for part, (log_grid, n) in enumerate(((True, n_train), (False, n_cal))):
        m, d, c, dn, k = draw(materials_list, n, d_range_um, rng, log_grid, index_band, k_range=k_range)
        if part == 0 and n_sub:
            extra = draw(materials_list, n_sub, (d_range_um[0], min(1.0, d_range_um[1])), rng, False, index_band, k_range=k_range)
            m, d, c, dn = (np.concatenate([a, b]) for a, b in zip((m, d, c, dn), extra[:4]))
            k = None if k is None else np.concatenate([k, extra[4]])
        P = np.empty((len(d), len(wavelengths_nm), len(th) // b))
        for i in range(len(d)):      # one particle at a time keeps memory at the pixel grid
            P[i] = pixel_integrate(simulate([m[i]], d[i:i + 1], c[i:i + 1], dn[i:i + 1], wavelengths_nm, th, medium,
                                            None if k is None else k[i:i + 1])[0], b)
            done += 1
            if progress:
                progress(done / total)
        X = features(P, noise, rng) if detector is None else detector_features(P, rng, pixel_angles(th, b), **detector)
        sets.append((X, d, m))
    (Xtr, Dtr, Mtr), (Xca, Dca, Mca) = sets
    inv = inverse.Inverter(n_components=n_components, seed=seed).fit(Xtr, Dtr, Mtr, Xca, Dca, Mca)
    return Model(inv, tuple(materials_list), tuple(wavelengths_nm), str(medium), th, b, noise,
                 {"d_range_um": d_range_um, "n_train": n_train, "n_submicron": n_sub, "n_cal": n_cal, "index_band": index_band,
                  "k_range": k_range, "pixel_deg": step_deg * b, "seed": seed, "detector": detector})
