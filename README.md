# MPScatLab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25381892.svg)](https://doi.org/10.5281/zenodo.25381892)

Open-source Python engine for the forward simulation and machine-learning inversion of multi-wavelength
angular light scattering by microplastic particles: Mie (homogeneous and coated spheres, size
distributions), precomputed T-matrix libraries for non-spherical particles, size / polymer / index-group
inversion with a calibrated model-mismatch flag, a shape diagnostic, split-conformal size intervals and
polymer sets, material-free n(lambda) retrieval, ensemble size distributions, and a classical Mie fit
for comparison. Version 0.14.1.

## Install

    pip install .            # core (numpy, scipy, scikit-learn, miepython, PyYAML)
    pip install ".[fast]"    # + numba (miepython JIT, about 35x faster Mie series)
    pip install ".[gui]"     # + PyQt5 / matplotlib interface

## Use

    mpscatlab simulate --diameter 5 --material PS --cv 0.02 --out ps5.csv
    mpscatlab train --out model.pkl          # default configuration of the paper (about 15 min on 2 cores)
    mpscatlab invert --model model.pkl --profile ps5.csv
    mpscatlab tau --diameter 10 --concentration 1e4 --path 10   # single-scattering check
    mpscatlab gui

Profiles are CSV files `angle_deg, I_405nm, I_450nm, I_520nm, I_650nm`, on any angle grid that covers
the model's range (always starting at 0 deg); they are resampled to the model's detector pixels.

```python
from mpscatlab import pipeline
model = pipeline.train()                        # defaults below; model.save("model.pkl")
p = model.predict(angles_deg, I)                # I: [L, A] or [N, L, A]
p.diameter_um, p.d_low, p.d_high                # estimate and 90 % conformal interval
p.material, p.polymer_set, p.index_group, p.group_set
p.mismatch_score, p.flagged, p.at_size_edge     # flag: profile unlike any training sphere
```

Default configuration (`pipeline.train()`, used for every result of the paper): 7 polymers with
per-particle index offsets drawn from their index bands; water at 20 C; 405, 450, 520, 650 nm;
0-180 deg simulated at 0.04 deg and integrated into 0.2 deg detector pixels; 2 % independent noise per
pixel; 300 log-spaced training sizes over 0.1-100 um plus 200 random sizes in 0.1-1 um, and 100 random
calibration sizes over 0.1-100 um per polymer,
Gaussian CV 1-5 %; ExtraTrees size regressor and random-forest polymer classifier on 100 PCA
components; kNN mismatch flag at a 5 % false-flag rate (finite-sample conformal threshold, local in
predicted size); temperature-calibrated polymer probabilities; 90 % Mondrian conformal intervals and sets.

## Scope
| Item | Range | Basis |
| --- | --- | --- |
| Particle size | 0.1-100 um (default library); forward model has no hard limit | 0.1 um: lower bound used for microplastics and for laser diffraction (ISO 13320). Sizes outside the library are flagged (size-edge flag). |
| Particle shape | spheres (Mie); coated spheres (`coated.py`); spheroids, Chebyshev particles and short cylinders from precomputed random-orientation T-matrix libraries | non-spherical particles are detected by the mismatch flag and the shape diagnostic; inversion assumes spheres |
| Angles | 0-180 deg or 0-90 deg (any maximum and step) | always starts at 0 deg |
| Wavelengths | 405, 450, 520, 650 nm by default (any value in the forward model) | data ranges in the materials table |
| Media | water (Daimon 2007, 20 C), air (Ciddor 1996), seawater or water at any salinity and temperature (Quan & Fry 1995), any user Material | |
| Measurement | single particles (flow cell) and dilute suspensions (`ensemble.py`) | single scattering only: check with `forward.single_scattering_check` / `mpscatlab tau` |
| Polymers | PS, PMMA, PET, PC, PVC (measured dispersion, +/-0.01 index band); PE 1.525 +/- 0.015 and PP 1.500 +/- 0.012 (nD bands from Brydson 2017 and Mark 2007, assumed aliphatic dispersion) | polymers resolved up to their index group: high {PS, PC, PET}, mid {PE, PVC}, low {PMMA, PP} |

## Modules
- `materials.py`: refractive indices (refractiveindex.info database files, CC0), index bands and groups, media, user constant or Cauchy materials.
- `forward.py`: Mie angular profiles (miepython), Gaussian polydispersity, coated spheres, mixtures, scale-free features, angular sampling checks, optical depth.
- `coated.py`: core-shell Mie coefficients and amplitudes (Bohren & Huffman 1983, eq. 8.2), validated against scattnlay.
- `library.py`: sphere libraries (index bands, optional absorption) and continuous Cauchy-index libraries.
- `pipeline.py`: the end-to-end single-particle pipeline (simulation, pixel integration, noise, training, prediction, save/load).
- `inverse.py`: `Inverter`, `ShapeDiagnostic`, `IndexRegressor` (material-free n(lambda) with conformal intervals), `detector` (camera model: shot and read noise, ADC, saturation, background, angle offset, HDR), `add_noise`.
- `fit.py`: classical Mie fit (global search over all local minima, Nelder-Mead on log d and CV, chi-square mismatch threshold) and the hybrid policy.
- `ensemble.py`: dilute suspensions: size distribution (and composition) by regularized NNLS over a fine-grid Mie kernel (discrepancy principle, residual flag); known-component fractions.
- `spheroid.py`: readers for the T-matrix libraries and polydisperse averaging.
- `cli.py`, `gui.py`: command line and PyQt5 interface (forward model, inversion, ensemble, materials).
- `bench/`: reproduction of every number of the paper (`bench/README.md`); `tests/`: unit tests; `docs/API.md`: API reference.

## Refractive index sources (as listed in the database files)
| Key | Reference | Range |
| --- | --- | --- |
| PS, PMMA (Mitsubishi sample), PET, PVC, PC | X. Zhang, J. Qiu, X. Li, J. Zhao, L. Liu, Appl. Opt. 59, 2337-2344 (2020), doi:10.1364/AO.383831 | 0.4-2 um |
| PS_Sultanova | N. Sultanova, S. Kasarova, I. Nikolov, Acta Phys. Pol. A 116, 585-587 (2009) | 0.4368-1.052 um |
| water | M. Daimon, A. Masumura, Appl. Opt. 46, 3811-3820 (2007), doi:10.1364/AO.46.003811 | 0.182-1.129 um |
| air | P. E. Ciddor, Appl. Opt. 35, 1566-1573 (1996), doi:10.1364/AO.35.001566 | 0.23-1.69 um |
| seawater | X. Quan, E. S. Fry, Appl. Opt. 34, 3477-3480 (1995) | 0.4-0.7 um |
| PE, PP | nD only: Raymond & Ronca in Brydson's Plastics Materials, 8th ed. (2017), p. 115; Galiatsatos in Physical Properties of Polymers Handbook, 2nd ed. (2007), Table 50.1 | dispersion assumed (Cauchy B of PMMA) |

## Test run (CPC program archive)
    python testrun/run_testrun.py

About 1.5 min on one core: trains a small model, inverts the particles of `testrun/input_particles.csv`,
retrieves the size distribution of measured water droplets (Granada-Amsterdam Light Scattering
Database), applies the mismatch flag to a T-matrix subset, and compares everything with
`testrun/expected_output/`. Details: `testrun/README.md`. User manual: `docs/USER_MANUAL.md`.

## Tests
    pip install ".[test]"
    pytest --cov=mpscatlab
    ./ci_local.sh        # the CI matrix on Linux with uv: Python 3.10-3.14, with and without numba, GUI

Continuous integration (`.github/workflows/ci.yml`): Linux, Windows and macOS, Python 3.10-3.13 with
numba; Python 3.12 and 3.14 without numba; GUI (offscreen) and the scattnlay cross-check; >= 80 % line
coverage.

## Third-party terms
MPScatLab is MIT-licensed and contains no third-party code. Optional test reference: scattnlay
(GPL-3.0), used only to cross-check `coated.py` and never imported by the package. The T-matrix
libraries (data, CC BY 4.0, doi:10.5281/zenodo.24417949) were computed with the Mishchenko & Travis
codes (NASA GISS), whose terms allow not-for-profit research use with acknowledgement and citation;
the package only reads the libraries. An MIT-licensed redistribution of the same codes, for which the
non-profit restriction was dropped with M. I. Mishchenko's permission, is part of pytmatrix
(J. Leinonen) and can regenerate them.

## Citation
If you use MPScatLab, please cite the software archive: S. Genc, MPScatLab: angular light scattering engine
for microplastic characterization, version 0.14.1, Zenodo (2026), doi:10.5281/zenodo.25381892
(see also `CITATION.cff`).
