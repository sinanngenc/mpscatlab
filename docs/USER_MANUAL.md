# MPScatLab user manual (version 0.14)

MPScatLab infers size, polymer type, refractive-index group and refractive index of microplastic
particles (0.1-100 um) from multi-wavelength angular light-scattering profiles, with calibrated
uncertainty and a model-mismatch flag. This manual covers installation, data formats, the three
interfaces (Python, command line, GUI) and the typical workflows. The function-level reference is
`docs/API.md`.

## 1. Installation

Python 3.10-3.14.

    pip install .              # core: numpy, scipy, scikit-learn, miepython, PyYAML
    pip install ".[fast]"      # + numba: about 40x faster Mie series (recommended)
    pip install ".[gui]"       # + PyQt5 and matplotlib for the graphical interface
    pip install ".[test]"      # + pytest, pytest-cov

Check the installation with the test run (about 1.5 min):

    python testrun/run_testrun.py

## 2. Concepts

| Term | Meaning |
| --- | --- |
| Profile | Scattered intensity I(theta) at L wavelengths, one row per angle |
| Model | Trained inverter for one instrument configuration: wavelengths, angular window, pixel size, medium, polymer list |
| Index band | Range of refractive-index offsets drawn per simulated particle (default +/-0.01; PE +/-0.015, PP +/-0.012) |
| Index group | Polymers whose bands overlap: high {PS, PC, PET}, mid {PE, PVC}, low {PMMA, PP} |
| Interval | Split-conformal 90 % interval of the diameter |
| Polymer set / group set | Conformal prediction sets that contain the true class with 90 % probability |
| Mismatch flag | Raised when the profile lies far from every training sphere (5 % false-flag rate on in-model data) or at the edge of the trained size range |

Profiles are compared by shape only (log of intensity divided by its angular mean, per wavelength),
so absolute calibration of the detector is not required. Relative calibration across angles is.

## 3. Data formats

Profile CSV (command line and GUI):

    angle_deg, I_405nm, I_450nm, I_520nm, I_650nm
    0.00, 1.23e3, 1.10e3, 9.80e2, 8.20e2
    ...

One column per wavelength of the model, in the same order. Any angle grid is accepted if it covers
the model window (which always starts at 0 deg); the data are resampled to the model's detector
pixels. Profiles on the model's own pixel grid pass through unchanged.

Python: `I` as an array `[L, A]` (one particle) or `[N, L, A]` (N particles) with an angle vector `[A]`.

## 4. Command line

    mpscatlab simulate --diameter 5 --material PS --cv 0.02 --out ps5.csv
    mpscatlab train --out model.pkl                        # default configuration (about 13 min, one core)
    mpscatlab train --out model90.pkl --theta-max 90       # instrument measuring 0-90 deg
    mpscatlab train --out sea.pkl --medium seawater:35,15  # seawater, salinity 35, 15 C
    mpscatlab train --out det.pkl --detector 0.25 1e-3     # detector-aware (angle offset, background)
    mpscatlab train --out abs.pkl --k-range 1e-6 3e-4      # absorption-aware
    mpscatlab invert --model model.pkl --profile ps5.csv
    mpscatlab tau --diameter 10 --material PS --concentration 1e4 --path 10
    mpscatlab gui

`mpscatlab <command> --help` lists all options (wavelengths, step, pixel, noise, size range, number
of library sizes, polymers, seed).

## 5. Python API

```python
from mpscatlab import pipeline
model = pipeline.train(("PC", "PE", "PET", "PMMA", "PP", "PS", "PVC"),
                       medium="water", wavelengths_nm=(405, 450, 520, 650), theta_max_deg=180)
model.save("model.pkl")
model = pipeline.Model.load("model.pkl")

p = model.predict(angles_deg, I)
p.diameter_um, p.d_low, p.d_high           # estimate and 90 % interval
p.material, p.material_prob                # polymer and calibrated probabilities
p.polymer_set, p.index_group, p.group_set  # conformal sets and index group
p.mismatch_score, p.flagged, p.at_size_edge
```

Ensemble size distribution of a dilute suspension:

```python
from mpscatlab import ensemble as E
K = E.build_kernel(("PS",), d_range_um=(0.2, 50), n_sizes=60, wavelengths_nm=lam, angles_deg=th, medium="water")
r = E.invert(Y, K, rel_err=Er / Y, free_scale=True)   # Y: [L, A] measured, Er: errors
r.stats("volume"), r.residual_rms, r.fractions()
```

Single-scattering check before measuring a suspension:

```python
from mpscatlab import forward as F, materials as M
ok, tau = F.single_scattering_check(10.0, M.get("PS").n(520), M.get("water").n(520), 520, 1e4, 10)
```

User materials: `materials.cauchy("PLA", A=1.44, B=0.005)`, or a refractiveindex.info YAML file.

## 6. Graphical interface

`mpscatlab gui` opens four tabs:

- Forward: profile of a sphere or coated sphere for chosen material, size, spread and medium.
- Inverse: select polymers and medium, train (with progress bar) or load a model, open a profile CSV,
  read diameter, interval, polymer, sets and flags; save the model.
- Ensemble: size distribution of a suspension from a measured profile.
- Materials: indices of bundled and user materials.

## 7. Reading the output

- A narrow interval and a single-element group set: a confident answer.
- A polymer set with two or more members inside one group: the polymers cannot be separated by
  scattering within their index bands; report the group, or add an orthogonal measurement.
- `flagged = True`: the profile is unlike any training sphere. Typical causes are non-spherical shape,
  coatings or biofilm, an index outside the bands, a wrong medium, multiple scattering, or a detector
  problem. Treat the size and polymer as unreliable.
- `at_size_edge = True`: the particle is at or beyond the trained size range; retrain with a wider range.

## 8. Matching a model to an instrument

Train with the instrument's wavelengths, angular window, pixel size and medium. If the instrument
has angle offsets or background, use `--detector`; for weakly absorbing particles, use `--k-range`.
Each model is trained once and reused.

## 9. Non-spherical particles

T-matrix libraries of spheroids, Chebyshev particles and cylinders (doi:10.5281/zenodo.24417949,
CC BY 4.0) are read with `spheroid.load` and `spheroid.load_shapes`; `spheroid.polydisperse` averages
them over a size spread. They are used to test the mismatch flag and to train the shape diagnostic.
A subset for the test run is in `testrun/input_tmatrix_subset/`.

## 10. Reproducing the paper

    bash bench/make_data.sh       # simulated data sets
    python bench/run_all.py       # all studies, writes bench/results/final/SUMMARY.md
    python paper_tools/make_figures.py figures/

T-matrix studies need the Zenodo libraries in `tlib/spheroids` and `tlib/shapes` (or set
`MPSCATLAB_DATA`). See `bench/README.md`.

## 11. Citation and license

MIT license. Please cite the accompanying Computer Physics Communications paper (see `CITATION.cff`).
When using the water-droplet data in `testrun/input_water_droplets/`, cite Munoz et al., JQSRT 111
(2010) 187-196; Munoz et al., JQSRT 113 (2012) 565-574; and Munoz et al., JQSRT 331 (2025) 109252.
