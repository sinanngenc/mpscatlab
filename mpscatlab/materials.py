"""Refractive index library.

Data files are copied unchanged from the refractiveindex.info database
(https://github.com/polyanskiy/refractiveindex.info-database, CC0 1.0).
Each Material keeps the reference text of its source file.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import yaml


class OutOfRangeWarning(UserWarning):
    """Wavelength outside the range covered by the source data."""


def _formula2(coeffs, lam_um):
    # refractiveindex.info "formula 2": n^2 - 1 = C0 + sum B_i * lam^2 / (lam^2 - C_i)
    c = np.asarray(coeffs, float)
    n2 = 1.0 + c[0]
    for b, ci in zip(c[1::2], c[2::2]):
        n2 = n2 + b * lam_um**2 / (lam_um**2 - ci)
    return np.sqrt(n2)


@dataclass
class Material:
    name: str
    source: str
    reference: str
    lam_min_um: float
    lam_max_um: float
    _eval: object = field(repr=False)

    def n(self, wavelength_nm):
        """Complex refractive index n + ik at wavelength(s) in nanometers."""
        lam = np.atleast_1d(np.asarray(wavelength_nm, float)) / 1000.0
        if np.any(lam < self.lam_min_um - 1e-9) or np.any(lam > self.lam_max_um + 1e-9):
            warnings.warn(
                f"{self.name} ({self.source}): {wavelength_nm} nm outside "
                f"{self.lam_min_um*1000:.0f}-{self.lam_max_um*1000:.0f} nm data range",
                OutOfRangeWarning, stacklevel=2)
        out = self._eval(lam)
        return out[0] if np.ndim(wavelength_nm) == 0 else out


def _from_yaml(name: str, filename: str) -> Material:
    text = resources.files("mpscatlab.data.ri").joinpath(filename).read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    block = doc["DATA"][0]
    ref = doc.get("REFERENCES", "").strip()
    if block["type"] == "tabulated nk":
        arr = np.array([[float(v) for v in ln.split()] for ln in block["data"].strip().splitlines()])
        lam, nr, ni = arr[:, 0], arr[:, 1], arr[:, 2]
        ev = lambda x: np.interp(x, lam, nr) + 1j * np.interp(x, lam, ni)
        lo, hi = lam.min(), lam.max()
    elif block["type"] == "tabulated n":
        arr = np.array([[float(v) for v in ln.split()] for ln in block["data"].strip().splitlines()])
        lam, nr = arr[:, 0], arr[:, 1]
        ev = lambda x: np.interp(x, lam, nr) + 0j
        lo, hi = lam.min(), lam.max()
    elif block["type"] == "formula 6":
        # refractiveindex.info "formula 6" (gases): n - 1 = C0 + sum B_i / (C_i - lam^-2)
        coeffs = [float(v) for v in str(block["coefficients"]).split()]
        lo, hi = (float(v) for v in str(block["wavelength_range"]).split())

        def ev(x, c=np.asarray(coeffs)):
            n1 = c[0] + sum(b / (ci - x ** -2.0) for b, ci in zip(c[1::2], c[2::2]))
            return 1.0 + n1 + 0j
    elif block["type"] == "formula 2":
        coeffs = [float(v) for v in str(block["coefficients"]).split()]
        lo, hi = (float(v) for v in str(block["wavelength_range"]).split())
        ev = lambda x: _formula2(coeffs, x) + 0j
    else:
        raise ValueError(f"unsupported data type {block['type']} in {filename}")
    return Material(name, filename.rsplit(".", 1)[0], ref, lo, hi, ev)


def constant(name: str, n: complex, note: str = "user-supplied constant") -> Material:
    """Non-dispersive material, e.g. a user-supplied value."""
    return Material(name, "constant", note, 0.0, np.inf, lambda x: np.full(np.shape(x), complex(n)))


def cauchy(name: str, A: float, B: float, k: float = 0.0, note: str = "user-supplied Cauchy") -> Material:
    """User material n = A + B / lam_um**2 (+ i k)."""
    return Material(name, "cauchy", f"{note}: n = {A} + {B}/lam^2 (lam in um), k = {k}", 0.0, np.inf,
                    lambda x: A + B / x ** 2 + 1j * k)


def seawater(salinity_psu: float = 35.0, temperature_c: float = 20.0) -> Material:
    """Water / seawater index from Quan & Fry, Appl. Opt. 34, 3477 (1995): ten-parameter fit of the
    Austin & Halikas (1976) data, 400-700 nm, atmospheric pressure. salinity 0 gives pure water."""
    S, T = float(salinity_psu), float(temperature_c)
    a = (1.31405, 1.779e-4, -1.05e-6, 1.6e-8, -2.02e-6, 15.868, 0.01155, -0.00423, -4382.0, 1.1455e6)

    def n(lam_um):
        L = np.asarray(lam_um, float) * 1000.0
        return (a[0] + (a[1] + a[2] * T + a[3] * T * T) * S + a[4] * T * T + (a[5] + a[6] * S + a[7] * T) / L
                + a[8] / L ** 2 + a[9] / L ** 3) + 0j
    return Material(f"seawater S={S:g} T={T:g}C", "Quan-Fry", "Quan & Fry 1995", 0.4, 0.7, n)


def medium(m) -> Material:
    """A medium given by name (MEDIA), by 'seawater' / 'seawater:S,T', or as a Material object."""
    if isinstance(m, Material):
        return m
    if isinstance(m, str) and m.startswith("seawater"):
        args = [float(v) for v in m.split(":", 1)[1].split(",")] if ":" in m else []
        return seawater(*args)
    return get(m)


_REGISTRY = {
    "PS": "PS_Zhang2020.yml",
    "PMMA": "PMMA_Zhang2020_Mitsubishi.yml",
    "PET": "PET_Zhang2020.yml",
    "PVC": "PVC_Zhang2020.yml",
    "PC": "PC_Zhang2020.yml",
    "PS_Sultanova": "PS_Sultanova2009.yml",
    "water": "H2O_Daimon2007.yml",
    "air": "air_Ciddor1996.yml",
}

# Polyolefins: no open, peer-reviewed visible dispersion data were found (refractiveindex.info
# holds infrared data only for PE and nothing for PP). Their index also depends on density,
# crystallinity and tacticity. They are defined by a nominal index with an uncertainty band and
# an assumed aliphatic dispersion (Cauchy B from PMMA, Zhang 2020); libraries draw each particle's
# index from the band (INDEX_BAND).
#   Sources (single wavelength, no dispersion):
#   [B] Raymond & Ronca, ch. 6 in Brydson's Plastics Materials, 8th ed. (M. Gilbert, ed.),
#       Butterworth-Heinemann/Elsevier 2017, p. 115: PP 1.49, LDPE 1.51, HDPE 1.54 at 546 nm.
#   [M] Galiatsatos, ch. 50 in Physical Properties of Polymers Handbook, 2nd ed. (J. E. Mark, ed.),
#       Springer 2007, Table 50.1 (Na D line): PP 1.512 (25 C) and 1.502 (density 0.9075, 20 C),
#       atactic PP 1.454 (p. 831); PE density 0.914: 1.5191, other LDPE/MDPE grades 1.517-1.521;
#       some HDPE entries (1.49, 1.645) contradict the density trend of [B] and each other (p. 829).
#   PE band 1.51-1.54 follows [B] and covers the LDPE values of [M]. PP band 1.488-1.512 covers
#   commercial (isotactic) PP in [B] and [M]; atactic PP (1.454, amorphous, not a commodity
#   plastic) is outside the band.
_B_ALIPHATIC = 0.0046          # um^2, two-term Cauchy fit of PMMA (Zhang 2020) at 405-650 nm
_POLYOLEFINS = {"PE": (1.525, 0.015), "PP": (1.500, 0.012)}   # nD, half-width of the band

MEDIA = ("water", "air", "seawater")
LOW_CONFIDENCE: dict[str, str] = {
    "PE": "nominal nD 1.525 +/- 0.015 (LDPE-HDPE, Brydson 2017), assumed aliphatic dispersion; no visible dispersion data",
    "PP": "nominal nD 1.500 +/- 0.012 (commercial isotactic PP), assumed aliphatic dispersion; no visible dispersion data",
}
# Index uncertainty used when building training libraries: each particle gets a constant offset
# drawn uniformly from +/- this half-width. Measured polymers: +/- 0.01 (sample-to-sample spread).
INDEX_BAND: dict[str, float] = {"PE": 0.015, "PP": 0.012}
DEFAULT_INDEX_BAND = 0.01

# Index groups: polymers whose visible indices overlap once the index bands are applied
# (benchmark 10 confusion matrix). Angular scattering resolves the group, not the polymer
# inside a group; a polymer-specific method (Raman, FTIR) is needed for that.
INDEX_GROUPS = {"high (aromatic)": ("PS", "PC", "PET"), "mid": ("PE", "PVC"), "low": ("PMMA", "PP")}


def group_of(name: str) -> str:
    """Index group of a polymer (INDEX_GROUPS); 'other' if not listed."""
    for g, members in INDEX_GROUPS.items():
        if name in members:
            return g
    return "other"


def get(name: str) -> Material:
    """Material by name (polymers, PE/PP index-band materials, water, air)."""
    if name in _POLYOLEFINS:
        nD, band = _POLYOLEFINS[name]
        A = nD - _B_ALIPHATIC / 0.5893 ** 2
        return cauchy(name, A, _B_ALIPHATIC, note=f"nominal {name}, nD {nD} +/- {band}, assumed aliphatic dispersion")
    try:
        return _from_yaml(name, _REGISTRY[name])
    except KeyError:
        raise KeyError(f"unknown material {name!r}; available: {available()}") from None


def available() -> list[str]:
    """Names of all registered materials and media."""
    return sorted(list(_REGISTRY) + list(_POLYOLEFINS))


def particles() -> list[str]:
    """Bundled particle materials (media and duplicate sources excluded)."""
    return [m for m in available() if m not in MEDIA and m != "PS_Sultanova"]
