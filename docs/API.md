# MPScatLab API reference

Generated from docstrings by docs/make_api.py.

## mpscatlab.materials

Refractive index library.

Data files are copied unchanged from the refractiveindex.info database
(https://github.com/polyanskiy/refractiveindex.info-database, CC0 1.0).
Each Material keeps the reference text of its source file.

### `Material(name: 'str', source: 'str', reference: 'str', lam_min_um: 'float', lam_max_um: 'float', _eval: 'object') -> None`

Material(name: 'str', source: 'str', reference: 'str', lam_min_um: 'float', lam_max_um: 'float', _eval: 'object')

- `Material.n(self, wavelength_nm)`: Complex refractive index n + ik at wavelength(s) in nanometers.

### `OutOfRangeWarning(...)`

Wavelength outside the range covered by the source data.


### `available() -> 'list[str]'`

Names of all registered materials and media.

### `cauchy(name: 'str', A: 'float', B: 'float', k: 'float' = 0.0, note: 'str' = 'user-supplied Cauchy') -> 'Material'`

User material n = A + B / lam_um**2 (+ i k).

### `constant(name: 'str', n: 'complex', note: 'str' = 'user-supplied constant') -> 'Material'`

Non-dispersive material, e.g. a user-supplied value.

### `get(name: 'str') -> 'Material'`

Material by name (polymers, PE/PP index-band materials, water, air).

### `group_of(name: 'str') -> 'str'`

Index group of a polymer (INDEX_GROUPS); 'other' if not listed.

### `medium(m) -> 'Material'`

A medium given by name (MEDIA), by 'seawater' / 'seawater:S,T', or as a Material object.

### `particles() -> 'list[str]'`

Bundled particle materials (media and duplicate sources excluded).

### `seawater(salinity_psu: 'float' = 35.0, temperature_c: 'float' = 20.0) -> 'Material'`

Water / seawater index from Quan & Fry, Appl. Opt. 34, 3477 (1995): ten-parameter fit of the
Austin & Halikas (1976) data, 400-700 nm, atmospheric pressure. salinity 0 gives pure water.

## mpscatlab.forward

Forward model: angular scattering profiles of homogeneous spheres (Lorenz-Mie).

Mie series from miepython. Angles are scattering angles in the host medium.

### `SingleScatteringWarning(...)`

Sample too concentrated for the single-scattering model.


### `angular_profile(d_um, n_particle, n_medium, wavelength_nm, angles_deg=array([0.0000e+00, 4.0000e-02, 8.0000e-02, ..., 1.7992e+02, 1.7996e+02,        1.8000e+02], shape=(4501,)), cv=0.0, n_quad=9)`

Number-weighted unpolarized intensity for spheres of mean diameter d_um.

cv: coefficient of variation of a Gaussian size distribution (0 = monodisperse).
Returns an array with the shape of angles_deg, in um^2/sr per particle.

### `check_sampling(angles_deg, d_max_um, wavelength_min_nm, n_medium, points_per_ring=4)`

Warn if the angle grid is too coarse for the largest particle (ring aliasing).

### `coated_profile(d_core_um, shell_um, n_core, n_shell, n_medium, wavelength_nm, angles_deg=array([0.0000e+00, 4.0000e-02, 8.0000e-02, ..., 1.7992e+02, 1.7996e+02,        1.8000e+02], shape=(4501,)), cv=0.0, n_quad=9)`

Core-shell sphere (e.g. biofilm or weathered surface layer), same units and size
distribution as angular_profile (cv applies to the core diameter, shell thickness fixed).
Uses the MIT-licensed core-shell solution in mpscatlab.coated (Bohren & Huffman 1983, eq. 8.2),
validated against scattnlay (Pena & Pal, Comput. Phys. Commun. 180, 2348 (2009)) in the tests.

### `mixture_profile(profiles, number_fractions)`

Incoherent (single-scattering) sum of component profiles.

### `optical_depth(d_um, n_particle, n_medium, wavelength_nm, number_per_ml, path_mm)`

Single-scattering check: extinction optical depth tau = C_ext * N * L of a monodisperse
suspension (d in um, N in particles per mL, path L in mm). The engine's forward model and
inversion assume single scattering; tau < 0.1 is a common working criterion. For a
polydisperse sample, sum tau over the size classes. Returns tau.

### `recommended_step_deg(d_max_um, wavelength_min_nm, n_medium, points_per_ring=4)`

Largest angular step that still samples the finest rings with points_per_ring points.

### `ring_spacing_deg(d_um, wavelength_nm, n_medium)`

Approximate angular period of the Mie interference rings, lambda_med / d (radians -> degrees).

### `single_scattering_check(d_um, n_particle, n_medium, wavelength_nm, number_per_ml, path_mm, limit=0.1)`

(ok, tau): warns with SingleScatteringWarning when tau exceeds `limit`.

### `to_features(profile)`

Scale-free descriptor: log10 of the profile divided by its mean.

Absolute intensity is not used, so the descriptor matches a camera
measurement with unknown gain.

## mpscatlab.coated

Scattering by a coated (core-shell) sphere, MIT-licensed implementation.

Aden-Kerker solution in the form of Bohren & Huffman, Absorption and Scattering of Light by Small
Particles (Wiley, 1983), section 8.1, eq. (8.2): Mie coefficients a_n, b_n from Riccati-Bessel
functions psi_n(rho) = rho j_n(rho), chi_n(rho) = -rho y_n(rho), xi_n = psi_n - i chi_n, evaluated
with scipy.special for real or complex arguments. Intended for weakly absorbing shells and cores
(|Im m| x << 1 across the particle), the regime of hydrated organic films on polymer particles;
validated against scattnlay (Pena & Pal, Comput. Phys. Commun. 180, 2348 (2009)) in the tests.

### `amplitudes(a, b, mu)`

S1, S2 at mu = cos(theta) from the coefficients (angular functions by recurrence).

### `coefficients(x_core, x_outer, m_core, m_shell)`

Mie coefficients a_n, b_n (n = 1..N) of a coated sphere; m relative to the medium.

### `efficiencies(x_core, x_outer, m_core, m_shell)`

(Q_ext, Q_sca) referred to the outer cross section.

## mpscatlab.library

Training-library generation from the forward model.

### `IndexLibrary(X: 'np.ndarray', diameter_um: 'np.ndarray', n_real: 'np.ndarray', cauchy: 'np.ndarray', wavelengths_nm: 'tuple', angles_deg: 'np.ndarray') -> None`

IndexLibrary(X: 'np.ndarray', diameter_um: 'np.ndarray', n_real: 'np.ndarray', cauchy: 'np.ndarray', wavelengths_nm: 'tuple', angles_deg: 'np.ndarray')


### `Library(X: 'np.ndarray', diameter_um: 'np.ndarray', material: 'np.ndarray', n_real: 'np.ndarray', wavelengths_nm: 'tuple', angles_deg: 'np.ndarray', cv: 'np.ndarray') -> None`

Library(X: 'np.ndarray', diameter_um: 'np.ndarray', material: 'np.ndarray', n_real: 'np.ndarray', wavelengths_nm: 'tuple', angles_deg: 'np.ndarray', cv: 'np.ndarray')


### `generate(materials_list=('PS', 'PMMA', 'PET', 'PVC', 'PC'), d_range_um=(0.1, 100.0), n_sizes=300, wavelengths_nm=(405.0, 450.0, 520.0, 650.0), angles_deg=array([0.0000e+00, 4.0000e-02, 8.0000e-02, ..., 1.7992e+02, 1.7996e+02,        1.8000e+02], shape=(4501,)), medium='water', cv_range=(0.01, 0.05), seed=0, index_jitter=0.0, sizes='log', k_range=None)`

Sphere library: sizes x materials, random CV per sample, all wavelengths stacked.

index_jitter: half-width of a constant index offset drawn per sample (float for all
materials, dict per material, or "band" for materials.INDEX_BAND with the default 0.01).
sizes: "log" (log-spaced grid) or "random" (log-uniform draws).
k_range: e.g. (1e-6, 3e-4) draws an absorption index log-uniformly per sample (absorption-aware
training for weathered or lightly pigmented particles; benchmark 18). None: non-absorbing.

### `generate_cauchy(n_samples=4000, d_range_um=(0.1, 100.0), A_range=(1.45, 1.585), B_range=(0.003, 0.014), wavelengths_nm=(405.0, 450.0, 520.0, 650.0), angles_deg=array([0.0000e+00, 4.0000e-02, 8.0000e-02, ..., 1.7992e+02, 1.7996e+02,        1.8000e+02], shape=(4501,)), medium='water', cv_range=(0.01, 0.05), k_imag=0.0, seed=0)`

Random spheres with a continuous two-term Cauchy index, for n(lambda) regression.

### `load(path) -> 'Library'`

Read a library written by save().

### `save(lib: 'Library', path)`

Write a sphere library to a compressed .npz file.

### `select_wavelengths(lib: 'Library', keep_nm)`

Feature columns for a subset of wavelengths (for leave-one-wavelength-out tests).

## mpscatlab.pipeline

End-to-end single-particle pipeline with the defaults used for every result in the paper.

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

### `Model(inverter: 'inverse.Inverter', materials: 'tuple', wavelengths_nm: 'tuple', medium: 'str', angles_deg: 'np.ndarray', bin_factor: 'int', noise: 'float', info: 'dict' = <factory>) -> None`

Model(inverter: 'inverse.Inverter', materials: 'tuple', wavelengths_nm: 'tuple', medium: 'str', angles_deg: 'np.ndarray', bin_factor: 'int', noise: 'float', info: 'dict' = <factory>)

- `Model.load(path)`: 
- `Model.predict(self, angles_deg, I)`: Prediction (diameter, polymer, index group, mismatch flag, 90 % interval) plus
- `Model.save(self, path)`: 
- `Model.to_pixels(self, angles_deg, I)`: Measured intensities [.., L, A'] on any angle grid -> the model's pixel grid.

### `detector_features(P, rng, angles_deg, hdr=(1.0, 16.0, 256.0), offset_range_deg=0.0, background_range=0.0, **kw)`

Detector-aware training features: camera model (inverse.detector) on pixel intensities with a
random angle offset U(-offset_range, offset_range) and stray-light background U(0, background_range)
per profile (the nuisance ranges of the user's instrument).

### `draw(materials_list, n_per, d_range_um, rng, log_grid, index_band=True, cv_range=(0.01, 0.05), k_range=None)`

Particle parameters: per polymer, n_per sizes (log grid or log-uniform), CV, index offset, k.

### `features(P, noise=0.0, rng=None)`

Pixel intensities [N, L, A] -> features [N, L * A] (log10(I / mean I) per wavelength),
after independent multiplicative noise per pixel (training and benchmarks).

### `pixel_angles(angles_deg, bin_factor)`

Centers of the detector pixels formed by pixel_integrate.

### `pixel_integrate(Z, bin_factor)`

Average bin_factor consecutive angle samples: detector pixels. Z [..., A] -> [..., A // bin_factor].

### `simulate(materials_list, d_um, cv, index_offset, wavelengths_nm=(405.0, 450.0, 520.0, 650.0), angles_deg=array([0.0000e+00, 4.0000e-02, 8.0000e-02, ..., 1.7992e+02, 1.7996e+02,        1.8000e+02], shape=(4501,)), medium='water', k_abs=None)`

Raw intensity profiles [N, L, A] for spheres: material, diameter, CV, constant index offset (and
optional absorption index) per particle.

### `train(materials_list=('PC', 'PE', 'PET', 'PMMA', 'PP', 'PS', 'PVC'), medium='water', wavelengths_nm=(405.0, 450.0, 520.0, 650.0), theta_max_deg=180.0, step_deg=0.04, pixel_deg=0.2, noise=0.02, d_range_um=(0.1, 100.0), n_train=300, n_cal=100, n_submicron=200, index_band=True, k_range=None, n_components=100, seed=0, progress=None, detector=None)`

Build training and calibration libraries and fit the inverter (final configuration by default).
n_submicron: extra log-uniform training sizes per polymer between d_min and 1 um (where the polymer
signal is weakest; skipped when d_min >= 1 um).
k_range: e.g. (1e-6, 3e-4) for absorption-aware training. progress: optional callable(fraction).
detector: None (multiplicative noise per pixel) or keyword arguments of detector_features, e.g.
dict(hdr=(1, 16, 256), offset_range_deg=0.25, background_range=1e-3) for detector-aware training.

## mpscatlab.inverse

Machine-learning inversion with a shape / library-mismatch flag.

Size: ExtraTrees on log(d). Material: RandomForest. Flag: mean distance to the
10 nearest training profiles in standardized feature space, thresholded at the
95th percentile of a held-out calibration split (5 % false-flag rate on data
like the training set). This is the kNN-distance detector of the shapebias_sim
analysis (doi:10.5281/zenodo.24417949).

### `IndexRegressor(seed=0, n_components=100)`

Joint regression of diameter and n(lambda) at every library wavelength.

Trained on a continuous-index library (library.generate_cauchy), so it does
not assume a material list. Optional standardization + PCA embedding as in Inverter.
Split-conformal intervals for d and for n at each wavelength, per quarter-decade of
predicted size (index precision depends strongly on size).

- `IndexRegressor.fit(self, X, diameter_um, n_real, X_cal=None, d_cal=None, n_cal=None, alpha=0.1)`: 
- `IndexRegressor.intervals(self, X)`: (d, d_low, d_high, n, n_halfwidth[N, L]) with size-dependent conformal half-widths.
- `IndexRegressor.predict(self, X)`: 

### `Inverter(k_neighbors=10, false_flag_rate=0.05, calib_fraction=0.2, n_components=100, edge_margin=0.03, seed=0, regressor=None, classifier=None)`

Per-particle inversion of angular profiles: diameter (ExtraTrees on log d), polymer
(random forest), calibrated kNN mismatch score and flag, size-edge flag, Mondrian split-conformal
size intervals and conformal polymer / index-group sets (prediction_sets).

- `Inverter.fit(self, X, diameter_um, material, X_cal=None, d_cal=None, mat_cal=None, alpha=0.1)`: X_cal etc.: an independent calibration set (recommended). Without it a random
- `Inverter.predict(self, X)`: 
- `Inverter.prediction_sets(self, X)`: Conformal sets of polymers and of index groups (lists per particle).
- `Inverter.proba(self, Z)`: Temperature-calibrated class probabilities for embedded features Z.

### `MondrianConformal(alpha=0.1, min_count=30)`

Split-conformal intervals for log quantities, calibrated separately per size bin.

Interval: exp(log y_hat -/+ q_g), q_g = finite-sample (1 - alpha) quantile of |log y - log y_hat|
over calibration samples whose PREDICTED size falls in bin g (quarter decade; falls back to
all samples when a bin has fewer than min_count).

- `MondrianConformal.fit(self, d_pred, resid_abs)`: 
- `MondrianConformal.half_width(self, d_pred)`: 

### `Prediction(diameter_um: 'np.ndarray', material: 'np.ndarray', material_prob: 'np.ndarray', mismatch_score: 'np.ndarray', flagged: 'np.ndarray', at_size_edge: 'np.ndarray', d_low: 'np.ndarray' = None, d_high: 'np.ndarray' = None) -> None`

Prediction(diameter_um: 'np.ndarray', material: 'np.ndarray', material_prob: 'np.ndarray', mismatch_score: 'np.ndarray', flagged: 'np.ndarray', at_size_edge: 'np.ndarray', d_low: 'np.ndarray' = None, d_high: 'np.ndarray' = None)


### `ShapeDiagnostic(inverter: 'Inverter', angles_deg, n_wavelengths, band_deg=10.0, seed=0)`

Second stage: is a flagged mismatch caused by non-spherical shape?

Features are the residual of a profile from the mean of its k nearest training spheres,
pooled into angular bands (mean residual and mean |residual| per band and wavelength), so
they do not depend on the material list. Train with spheroid profiles (positives) against
spheres and non-shape perturbations such as index shifts or broader size distributions
(negatives). Returns P(non-spherical).

- `ShapeDiagnostic.features(self, X)`: 
- `ShapeDiagnostic.fit(self, X_nonspherical, X_other)`: 
- `ShapeDiagnostic.predict_proba(self, X)`: 

### `add_noise(z, rel_sigma, rng)`

Multiplicative Gaussian noise, clipped positive (same model as shapebias_sim).

### `detector(Z, rng, full_well=30000.0, bits=16, read_noise=5.0, peak_fraction=0.9, background=0.0, angle_offset_deg=0.0, angles_deg=None, hdr=(1.0,))`

Camera-like measurement of profiles Z [..., A].

The base exposure puts the brightest pixel at peak_fraction of the full well (values > 1
saturate). Shot noise (Poisson, electrons), Gaussian read noise, a uniform stray-light
background (fraction of full well at the base exposure, scaling with exposure like the signal;
subtracted afterwards so only its shot noise remains; scalar or one value per profile),
ADC quantization to `bits`. angle_offset_deg: scalar or one value per profile (shifts the
angle grid). hdr: exposure factors relative to the base exposure; each pixel takes the
longest unsaturated exposure, divided by its factor (standard HDR merge). Returns
intensities in electrons of the base exposure, floored at 1/max(hdr) electron.

## mpscatlab.fit

Classical inversion by least-squares Mie fitting.

Two stages, as in library-search laser-diffraction software:
1. coarse: nearest entry of a monodisperse lookup table per candidate material
   (log-spaced diameters), compared in the same scale-free feature space as the ML models;
2. refine: bounded least squares on (log d, CV) for the best candidate materials,
   with the full polydisperse forward model.

The reduced chi-square of the final fit is a classical model-mismatch indicator.

### `FitResult(diameter_um: 'np.ndarray', cv: 'np.ndarray', material: 'np.ndarray', chi2: 'np.ndarray', seconds: 'np.ndarray') -> None`

FitResult(diameter_um: 'np.ndarray', cv: 'np.ndarray', material: 'np.ndarray', chi2: 'np.ndarray', seconds: 'np.ndarray')


### `MieFitter(materials_list, wavelengths_nm, angles_deg, medium='water', bin_factor=1, d_range_um=(0.1, 100.0), n_table=2500, n_candidates=4, n_quad=9, cv_starts=(0.015, 0.035), maxfev=60)`

Classical Mie fit: global search over the local minima of a monodisperse library residual for
every material, then Nelder-Mead refinement of log d and CV; chi-square threshold by calibrate().

- `MieFitter.calibrate(self, X_spheres, false_flag_rate=0.05)`: chi-square threshold from fits to known spheres (same false-flag rule as the kNN flag).
- `MieFitter.fit(self, X, starts=None)`: X: [N, F] features. starts: optional list of [(material, d0), ...] per sample (hybrid mode).

### `bin_profile(Z, factor)`

Average consecutive angle samples (detector pixel integration). Z [..., A] -> [..., A // factor].

### `features(Z, factor=1)`

[N, L, A] profiles -> [N, L * A'] log-normalized features after binning.

### `hybrid(inverter, fitter: "'MieFitter'", X_ml, X_fit=None, d_refine_max_um=1.0)`

Recommended policy: ML for every particle, classical fit where the ML material call is
weakest (predicted d < d_refine_max_um, default 1 um). In the 500-particle benchmark this
raises material accuracy from 87 % to 96 % at about 20 s per refined particle.
X_ml: features for the inverter; X_fit: features for the fitter (default X_ml).
Returns the inverter Prediction with diameter_um and material replaced where refined, and
the boolean mask of refined particles.

## mpscatlab.ensemble

Ensemble (suspension) measurements: size distribution and composition by regularized NNLS.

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

### `Distribution(d_um: 'np.ndarray', number: 'dict', alpha: 'float', residual_rms: 'float', noise: 'float' = 0.02) -> None`

Distribution(d_um: 'np.ndarray', number: 'dict', alpha: 'float', residual_rms: 'float', noise: 'float' = 0.02)

- `Distribution.fractions(self)`: Number fraction per material.
- `Distribution.stats(self, weight='number')`: Median and geometric standard deviation of the (total) distribution; weight 'number' or 'volume'.
- `Distribution.total(self)`: 

### `Kernel(materials: 'tuple', d_um: 'np.ndarray', wavelengths_nm: 'tuple', K: 'np.ndarray') -> None`

Kernel(materials: 'tuple', d_um: 'np.ndarray', wavelengths_nm: 'tuple', K: 'np.ndarray')


### `build_kernel(materials_list=('PS',), d_range_um=(0.1, 100.0), n_sizes=120, wavelengths_nm=(405.0, 450.0, 520.0, 650.0), angles_deg=array([0.0000e+00, 4.0000e-02, 8.0000e-02, ..., 1.7992e+02, 1.7996e+02,        1.8000e+02], shape=(4501,)), medium='water', fine_step=0.004, bin_factor=5, index_offset=None)`

Kernel on a log-spaced grid of n_sizes cells. Each cell is the Gaussian (in ln d, width =
grid step) average of monodisperse profiles on a fine grid of relative step fine_step:
at 100 um the Mie ripple period in d is below 1 um, so coarse quadrature would alias it.

### `fine_profiles(material, d_um, wavelengths_nm=(405.0, 450.0, 520.0, 650.0), angles_deg=array([0.0000e+00, 4.0000e-02, 8.0000e-02, ..., 1.7992e+02, 1.7996e+02,        1.8000e+02], shape=(4501,)), medium='water', bin_factor=5, index_offset=0.0)`

Monodisperse per-particle profiles [len(d), L * pixels] (building block for kernels and
for simulated ensemble measurements).

### `fit_components(profile, component_profiles, noise=0.02)`

Number fractions of K known components (e.g. a binary mixture of two certified bead
populations) by weighted NNLS; component_profiles: [K, L, A] per-particle profiles on the
same grid as profile. Returns fractions summing to 1 and the relative residual RMS.

### `invert(profile, kernel: 'Kernel', noise=0.02, alphas=DEFAULT_ANGLES, bin_factor=1)`

Size distribution (and composition over kernel.materials) from one measured profile.

The unknowns are volume coefficients v_j (kernel per unit particle volume), regularized by
second differences along log d within each material; number = v / (pi d^3 / 6).
profile: [L, A_pixels] (already on the kernel's pixel grid) or [L, A] with bin_factor.
noise: relative noise per pixel (weights and discrepancy principle).

## mpscatlab.spheroid

Precomputed spheroid libraries (random-orientation T-matrix).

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

### `ShapeLibrary(d_um: 'np.ndarray', shape: 'np.ndarray', np_order: 'np.ndarray', eps: 'np.ndarray', material: 'np.ndarray', wavelengths_nm: 'tuple', angles_deg: 'np.ndarray', Z11: 'np.ndarray', Z22: 'np.ndarray') -> None`

Chebyshev / cylinder T-matrix library (random orientation, equal-volume diameter).
shape: id per particle (T4a ... C125, see config_shapes.yaml of the generator).


### `SpheroidLibrary(d_um: 'np.ndarray', k: 'np.ndarray', eps: 'np.ndarray', domain: 'np.ndarray', material: 'np.ndarray', wavelengths_nm: 'tuple', angles_deg: 'np.ndarray', Z11: 'np.ndarray', Z22: 'np.ndarray') -> None`

SpheroidLibrary(d_um: 'np.ndarray', k: 'np.ndarray', eps: 'np.ndarray', domain: 'np.ndarray', material: 'np.ndarray', wavelengths_nm: 'tuple', angles_deg: 'np.ndarray', Z11: 'np.ndarray', Z22: 'np.ndarray')

- `SpheroidLibrary.subset(self, mask)`: 

### `load(results_dir, materials=('PS', 'PMMA', 'PET', 'PC'))`

Read library_<material>.npz spheroid T-matrix libraries (shapebias_sim merge output).

### `load_shapes(results_dir, materials=('PS', 'PMMA', 'PET', 'PC', 'PVC')) -> 'ShapeLibrary'`

Read library_shapes_<material>.npz files (merge_shapes.py of the generator).

### `polarimetric_indicator(z11, z22)`

Mean |Z22/Z11 - 1| over angles and wavelengths; zero for spheres.

### `polydisperse(lib: 'SpheroidLibrary', material, k, d_center, cv)`

Number-weighted Gaussian size average of the library entries of one material and shape.

Sums the per-particle Z11 [um^2] of neighboring library sizes with Gaussian weights
(the library is a uniform 0.02 um grid). Returns [L, A], or None if +/- 3 sigma is not
covered by the library for this (material, k).

### `polydisperse_shape(lib: 'ShapeLibrary', material, shape, d_center, cv, min_points=5)`

Gaussian number-weighted size average for one material and shape (as polydisperse()).

## mpscatlab.cli

Command-line interface: mpscatlab simulate | train | invert | tau | gui.

### `build_parser()`

Argument parser of the mpscatlab command.

### `cmd_gui(a)`

Start the PyQt5 interface.

### `cmd_invert(a)`

Invert measured CSV profiles (columns angle_deg, I_<lambda>nm ...) with a saved model.

### `cmd_simulate(a)`

Write a forward Mie profile to CSV.

### `cmd_tau(a)`

Single-scattering check: optical depth of a suspension.

### `cmd_train(a)`

Train and save a model (pipeline.train; final configuration by default).

### `main(argv=None)`

Entry point of the mpscatlab command.
