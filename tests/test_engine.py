"""Unit tests for materials, libraries, inversion, fitting, mixtures, spheroids and the CLI.

Small grids keep the whole suite under a minute on a laptop.
"""
import warnings

import numpy as np
import pytest

from mpscatlab import cli, fit, forward, inverse, library, materials, spheroid

TH = np.linspace(0, 180, 181)
LAMS = (450.0, 650.0)


# ---------------------------------------------------------------- materials
def test_material_registry_and_values():
    assert set(materials.particles()) >= {"PS", "PMMA", "PET", "PVC", "PC"}
    n_ps = materials.get("PS").n(589.0)
    assert 1.57 < n_ps.real < 1.60
    n_w = materials.get("water").n(589.0)
    assert abs(n_w.real - 1.333) < 0.002


def test_user_materials():
    c = materials.cauchy("u", 1.5, 0.01)
    assert np.isclose(c.n(1000.0).real, 1.51)
    k = materials.constant("k", 1.55 + 0.001j)
    assert np.isclose(k.n(500.0), 1.55 + 0.001j)


def test_out_of_range_warns():
    with pytest.warns(materials.OutOfRangeWarning):
        materials.get("PS").n(1e5)


# ---------------------------------------------------------------- forward
def test_sampling_helpers():
    s = forward.ring_spacing_deg(10.0, 500.0, 1.33)
    assert 0.5 < s < 5
    assert forward.recommended_step_deg(100.0, 405.0, 1.33) < forward.recommended_step_deg(10.0, 405.0, 1.33)
    assert forward.DEFAULT_ANGLES[0] == 0.0 and forward.DEFAULT_ANGLES[-1] == 180.0


def test_features_are_scale_free():
    z = forward.angular_profile(3.0, 1.59, 1.333, 520.0, TH)
    assert np.allclose(forward.to_features(z), forward.to_features(7.3 * z))


# ---------------------------------------------------------------- library + inverse
@pytest.fixture(scope="module")
def small_lib():
    return library.generate(materials_list=("PS", "PMMA"), d_range_um=(1.0, 10.0), n_sizes=80,
                            wavelengths_nm=LAMS, angles_deg=TH, seed=1)


def test_library_roundtrip(tmp_path, small_lib):
    p = tmp_path / "lib.npz"
    library.save(small_lib, p)
    b = library.load(p)
    assert np.allclose(b.X, small_lib.X) and list(b.material) == list(small_lib.material)
    assert b.wavelengths_nm == small_lib.wavelengths_nm


def test_select_wavelengths(small_lib):
    one = library.select_wavelengths(small_lib, [650.0])
    assert one.shape[1] == small_lib.X.shape[1] // 2


def test_inverter_recovers_size_and_flags_out_of_range(small_lib):
    rng = np.random.default_rng(0)
    X = np.concatenate([inverse.add_noise(small_lib.X * 0 + small_lib.X, 0.0, rng)] * 1)
    inv = inverse.Inverter(n_components=20).fit(X, small_lib.diameter_um, small_lib.material)
    test = library.generate(materials_list=("PS",), d_range_um=(2.0, 8.0), n_sizes=7,
                            wavelengths_nm=LAMS, angles_deg=TH, seed=5)
    p = inv.predict(test.X)
    err = np.abs(p.diameter_um / test.diameter_um - 1)
    assert np.median(err) < 0.05
    assert np.all(p.d_low <= p.diameter_um) and np.all(p.d_high >= p.diameter_um)
    out = library.generate(materials_list=("PS",), d_range_um=(30.0, 40.0), n_sizes=3,
                           wavelengths_nm=LAMS, angles_deg=TH, seed=6)
    assert inv.predict(out.X).flagged.all()


def test_noise_is_multiplicative_and_positive():
    z = np.ones((3, 50))
    y = inverse.add_noise(z, 0.5, np.random.default_rng(0))
    assert (y > 0).all() and not np.allclose(y, z)
    assert inverse.add_noise(z, 0.0, None) is z


def test_conformal_quantile():
    c = inverse.MondrianConformal(alpha=0.1, min_count=5).fit(np.full(100, 3.0), np.linspace(0, 1, 100))
    assert 0.85 < c.half_width(np.array([3.0]))[0] < 0.95


def test_index_regressor():
    il = library.generate_cauchy(n_samples=150, d_range_um=(1.0, 5.0), wavelengths_nm=LAMS, angles_deg=TH, seed=2)
    r = inverse.IndexRegressor().fit(il.X[:120], il.diameter_um[:120], il.n_real[:120],
                                     il.X[120:], il.diameter_um[120:], il.n_real[120:])
    d, n = r.predict(il.X[:5])
    assert d.shape == (5,) and n.shape == (5, len(LAMS)) and r.n_halfwidth.shape == (len(LAMS),)


# ---------------------------------------------------------------- classical fit
def test_mie_fitter_recovers_sphere():
    f = fit.MieFitter(["PS", "PMMA"], LAMS, TH, d_range_um=(1.0, 8.0), n_table=150, maxfev=40)
    z = np.array([[forward.angular_profile(4.2, materials.get("PS").n(l), materials.get("water").n(l), l, TH,
                                           cv=0.02) for l in LAMS]])
    r = f.fit(fit.features(z))
    assert abs(r.diameter_um[0] / 4.2 - 1) < 0.02 and r.material[0] == "PS"
    assert f.calibrate(fit.features(z)) >= 0


# ---------------------------------------------------------------- known-component mixtures
def test_fit_components_binary():
    from mpscatlab import ensemble
    th = np.linspace(0, 180, 361)
    A = ensemble.fine_profiles("PS", [3.0], LAMS, th, bin_factor=1)[0]
    B = ensemble.fine_profiles("PMMA", [5.0], LAMS, th, bin_factor=1)[0]
    for f in (0.0, 0.3, 0.8):
        frac, r = ensemble.fit_components(f * A + (1 - f) * B, np.array([A, B]))
        assert abs(frac[0] - f) < 1e-6 and r < 1e-8


# ---------------------------------------------------------------- spheroids
def _fake_spheroid_lib():
    d = np.round(np.arange(1.0, 3.0001, 0.02), 2)
    P = len(d)
    Z = np.stack([np.stack([forward.angular_profile(x, 1.59, 1.333, l, TH) for l in LAMS]) for x in d])
    return spheroid.SpheroidLibrary(d, np.zeros(P, int), np.ones(P), np.zeros(P, int), np.full(P, "PS"),
                                    LAMS, TH, Z, Z.copy())


def test_spheroid_polydisperse_matches_mie_for_spheres():
    lib = _fake_spheroid_lib()
    z = spheroid.polydisperse(lib, "PS", 0, 2.0, 0.03)
    ref = np.stack([forward.angular_profile(2.0, 1.59, 1.333, l, TH, cv=0.03) for l in LAMS])
    assert np.median(np.abs(z / ref - 1)) < 0.03
    assert spheroid.polydisperse(lib, "PS", 0, 1.02, 0.05) is None   # not covered at -3 sigma
    assert np.allclose(spheroid.polarimetric_indicator(lib.Z11[:2], lib.Z22[:2]), 0)
    assert len(lib.subset(lib.d_um < 2).d_um) < len(lib.d_um)


def test_spheroid_load(tmp_path):
    lib = _fake_spheroid_lib()
    np.savez(tmp_path / "library_PS.npz", d_um=lib.d_um, k=lib.k, eps=lib.eps, domain=lib.domain,
             lam0_um=np.array(LAMS) / 1000, theta_deg=TH, Z11=lib.Z11, Z22=lib.Z22)
    got = spheroid.load(tmp_path, ["PS"])
    assert got.Z11.shape == lib.Z11.shape and np.allclose(got.wavelengths_nm, LAMS)


# ---------------------------------------------------------------- CLI
def test_cli_end_to_end(tmp_path, capsys):
    prof = tmp_path / "p.csv"
    cli.main(["simulate", "--diameter", "4", "--material", "PS", "--cv", "0.02", "--theta-max", "180",
              "--step", "1", "--wavelengths", *map(str, LAMS), "--out", str(prof)])
    arr = np.loadtxt(prof, delimiter=",", skiprows=1)
    assert arr.shape == (181, 3) and arr[0, 0] == 0
    model = tmp_path / "m.pkl"
    cli.main(["train", "--materials", "PS", "PMMA", "--dmin", "1", "--dmax", "10", "--n-train", "60", "--n-cal", "40",
              "--theta-max", "180", "--step", "0.5", "--pixel", "1.0", "--wavelengths", *map(str, LAMS), "--quiet", "--out", str(model)])
    cli.main(["invert", "--model", str(model), "--profile", str(prof)])
    out = capsys.readouterr().out
    d = float([ln for ln in out.splitlines() if ln.startswith("diameter_um")][0].split(",")[1])
    assert abs(d / 4 - 1) < 0.1
    assert any(ln.startswith("polymer_set_90,") for ln in out.splitlines())
    cli.main(["tau", "--diameter", "10", "--concentration", "1e4", "--path", "10"])
    assert "single_scattering_ok,True" in capsys.readouterr().out
    cli.main(["simulate", "--diameter", "2", "--cauchy", "1.55", "0.005", "--step", "2", "--wavelengths", "520"])
    assert "angle_deg,I_520nm" in capsys.readouterr().out


def test_shape_diagnostic_runs(small_lib):
    inv = inverse.Inverter(n_components=10).fit(small_lib.X, small_lib.diameter_um, small_lib.material)
    rng = np.random.default_rng(1)
    pos = small_lib.X[:40] + 0.05 * np.sin(np.arange(small_lib.X.shape[1]))   # synthetic distortion
    diag = inverse.ShapeDiagnostic(inv, TH, len(LAMS)).fit(pos, small_lib.X[40:80] + 0.001 * rng.standard_normal((40, small_lib.X.shape[1])))
    p = diag.predict_proba(np.concatenate([pos[:5], small_lib.X[100:105]]))
    assert p[:5].mean() > p[5:].mean()


def test_detector_model():
    rng = np.random.default_rng(2)
    z = np.stack([forward.angular_profile(20.0, 1.59, 1.333, 520.0, TH)] * 2)
    single = inverse.detector(z, rng)
    hdr = inverse.detector(z, rng, hdr=(1, 16, 256))
    assert single.shape == z.shape and (single >= 1).all()
    tail = TH > 120          # dim pixels: HDR keeps far more signal than one exposure
    ref = z / z.max(-1, keepdims=True) * 0.9 * 30000
    e_s = np.median(np.abs(single[:, tail] / ref[:, tail] - 1))
    e_h = np.median(np.abs(hdr[:, tail] / ref[:, tail] - 1))
    assert e_h < e_s
    sat = inverse.detector(z, rng, peak_fraction=9.0)
    assert sat.max() <= 30000
    shifted = inverse.detector(z, rng, angle_offset_deg=[0.5, -0.5], angles_deg=TH)
    assert shifted.shape == z.shape


def test_hybrid_policy(small_lib):
    inv = inverse.Inverter(n_components=10).fit(small_lib.X, small_lib.diameter_um, small_lib.material)
    f = fit.MieFitter(["PS", "PMMA"], LAMS, TH, d_range_um=(1.0, 10.0), n_table=100, maxfev=20)
    p, m = fit.hybrid(inv, f, small_lib.X[:4], d_refine_max_um=3.0)
    assert m.shape == (4,) and len(p.material) == 4


def test_polyolefin_bands_and_groups():
    assert {"PE", "PP"} <= set(materials.particles())
    assert materials.INDEX_BAND["PP"] == 0.012 and "PE" in materials.LOW_CONFIDENCE
    n = materials.get("PE").n(589.3).real
    assert abs(n - 1.525) < 1e-6
    assert materials.group_of("PP") == materials.group_of("PMMA")
    assert materials.group_of("PS") != materials.group_of("PE")


def test_library_index_jitter():
    a = library.generate(materials_list=("PS",), d_range_um=(2.0, 3.0), n_sizes=5, wavelengths_nm=(520.0,),
                         angles_deg=TH, seed=1)
    b = library.generate(materials_list=("PS",), d_range_um=(2.0, 3.0), n_sizes=5, wavelengths_nm=(520.0,),
                         angles_deg=TH, seed=1, index_jitter="band")
    assert np.ptp(a.n_real[:, 0]) == 0 and 0 < np.ptp(b.n_real[:, 0]) <= 0.02
    c = library.generate(materials_list=("PS",), d_range_um=(2.0, 3.0), n_sizes=5, wavelengths_nm=(520.0,),
                         angles_deg=TH, seed=1, sizes="random")
    assert not np.allclose(np.sort(c.diameter_um), a.diameter_um)


def test_index_regressor_intervals():
    il = library.generate_cauchy(n_samples=160, d_range_um=(1.0, 5.0), wavelengths_nm=LAMS, angles_deg=TH, seed=4)
    r = inverse.IndexRegressor(n_components=20).fit(il.X[:120], il.diameter_um[:120], il.n_real[:120],
                                                    il.X[120:], il.diameter_um[120:], il.n_real[120:])
    d, lo, hi, n, nh = r.intervals(il.X[:3])
    assert (lo <= d).all() and (hi >= d).all() and nh.shape == (3, len(LAMS))


def test_inverter_custom_models(small_lib):
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    inv = inverse.Inverter(n_components=10, regressor=KNeighborsRegressor(3),
                           classifier=KNeighborsClassifier(3)).fit(small_lib.X, small_lib.diameter_um, small_lib.material)
    assert len(inv.predict(small_lib.X[:2]).diameter_um) == 2


def test_shape_library_load_and_polydisperse(tmp_path):
    d = np.round(np.arange(1.0, 3.0001, 0.025), 3)
    Z = np.stack([np.stack([forward.angular_profile(x, 1.59, 1.333, l, TH) for l in LAMS]) for x in d])
    np.savez(tmp_path / "library_shapes_PS.npz", d_um=d, shape=np.full(len(d), "T8a"), np=np.full(len(d), 8),
             eps=np.full(len(d), 0.02), lam0_um=np.array(LAMS) / 1000, theta_deg=TH, csca=np.ones((len(d), 2)),
             ddelt=np.full((len(d), 2), 1e-7), Z11=Z, Z12=0 * Z, Z22=Z)
    lib = spheroid.load_shapes(tmp_path, ["PS"])
    z = spheroid.polydisperse_shape(lib, "PS", "T8a", 2.0, 0.03)
    assert z.shape == (len(LAMS), len(TH))
    assert spheroid.polydisperse_shape(lib, "PS", "T8a", 1.02, 0.05) is None


def test_conformal_prediction_sets(small_lib):
    inv = inverse.Inverter(n_components=10).fit(small_lib.X, small_lib.diameter_um, small_lib.material)
    ms, gs = inv.prediction_sets(small_lib.X[:6])
    assert len(ms) == 6 and all(len(m) >= 1 for m in ms) and all(len(g) >= 1 for g in gs)
    assert set(ms[0]) <= set(inv.clf.classes_)


def test_ensemble_inversion_recovers_lognormal():
    from mpscatlab import ensemble
    th = np.linspace(0, 180, 91)
    K = ensemble.build_kernel(("PS",), d_range_um=(0.5, 10), n_sizes=30, wavelengths_nm=LAMS, angles_deg=th, bin_factor=1,
                              fine_step=0.01)
    d = np.exp(np.arange(np.log(0.4), np.log(12), 0.01)); w = np.exp(-0.5 * (np.log(d / 2.0) / np.log(1.4)) ** 2)
    y = ((w / w.sum()) @ ensemble.fine_profiles("PS", d, LAMS, th, bin_factor=1)).reshape(len(LAMS), -1)
    r = ensemble.invert(y, K, noise=0.005)
    med, sg = r.stats("number")
    assert abs(med / 2.0 - 1) < 0.15 and abs(sg / 1.4 - 1) < 0.15
    fr, _ = ensemble.fit_components(0.3 * K.K[0, 10] + 0.7 * K.K[0, 20], [K.K[0, 10], K.K[0, 20]])
    assert abs(fr[0] - 0.3) < 1e-6


def test_seawater_medium():
    n = materials.seawater(35, 15).n(np.array([520.0])).real[0]
    assert 1.341 < n < 1.344 and materials.medium("seawater:0,20").n(np.array([520.0])).real[0] < n


def test_library_absorption_range():
    a = library.generate(materials_list=("PS",), d_range_um=(2.0, 3.0), n_sizes=3, wavelengths_nm=(520.0,),
                         angles_deg=TH, seed=1, k_range=(1e-6, 3e-4))
    assert a.X.shape[0] == 3 and np.isfinite(a.X).all()


def test_optical_depth_and_warning():
    import warnings
    from mpscatlab import forward as F
    tau = F.optical_depth(10, 1.6 + 0j, 1.335, 520, 1e4, 10)
    assert 0.01 < tau < 0.02            # Q_ext ~ 2 for a large sphere: C_ext ~ 157 um^2
    assert abs(F.optical_depth(10, 1.6, 1.335, 520, 2e4, 10) / tau - 2) < 1e-9
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ok, t = F.single_scattering_check(10, 1.6, 1.335, 520, 1e6, 10)
    assert not ok and any(issubclass(x.category, F.SingleScatteringWarning) for x in w)


def test_pipeline_train_predict_roundtrip(tmp_path):
    from mpscatlab import pipeline
    m = pipeline.train(materials_list=("PS", "PMMA"), wavelengths_nm=LAMS, theta_max_deg=180, step_deg=0.5, pixel_deg=1.0,
                       d_range_um=(1, 10), n_train=60, n_cal=40, n_components=20)
    assert m.bin_factor == 2 and len(m.pixel_angles_deg) == 180
    lam = np.array(LAMS); w = materials.get("water").n(lam); n = materials.get("PS").n(lam)
    Z = np.array([forward.angular_profile(5.0, n[j], w[j], lam[j], m.angles_deg, cv=0.02) for j in range(len(lam))])
    p_sim = m.predict(m.angles_deg, Z)                                   # simulation grid -> pixels
    p_pix = m.predict(m.pixel_angles_deg, pipeline.pixel_integrate(Z, 2))  # already pixels
    assert np.isclose(p_sim.diameter_um[0], p_pix.diameter_um[0]) and abs(p_sim.diameter_um[0] / 5 - 1) < 0.1
    assert p_sim.d_low[0] <= p_sim.diameter_um[0] <= p_sim.d_high[0] and len(p_sim.polymer_set[0]) >= 1
    m.save(tmp_path / "m.pkl"); m2 = pipeline.Model.load(tmp_path / "m.pkl")
    assert np.isclose(m2.predict(m.angles_deg, Z).diameter_um[0], p_sim.diameter_um[0])
    with pytest.raises(ValueError):
        m.predict(np.linspace(10, 90, 50), Z[:, :50])                   # does not cover 0-180 deg
    md = pipeline.train(materials_list=("PS",), wavelengths_nm=LAMS, theta_max_deg=180, step_deg=0.5, pixel_deg=1.0,
                        d_range_um=(1, 10), n_train=40, n_cal=30, n_components=10,
                        detector=dict(offset_range_deg=0.2, background_range=1e-4))
    P = inverse.detector(pipeline.pixel_integrate(Z, 2)[None], np.random.default_rng(0), angles_deg=md.pixel_angles_deg, hdr=(1, 16, 256))
    assert abs(md.predict(md.pixel_angles_deg, P).diameter_um[0] / 5 - 1) < 0.15


def test_ensemble_free_scale_and_errors():
    from mpscatlab import ensemble
    th = np.linspace(3, 177, 59); lam = (488.0, 647.0)
    K = ensemble.build_kernel(("PS",), d_range_um=(0.5, 10), n_sizes=30, wavelengths_nm=lam, angles_deg=th, bin_factor=1,
                              fine_step=0.02)
    d = np.exp(np.arange(np.log(0.4), np.log(12), 0.01)); w = np.exp(-0.5 * (np.log(d / 2.0) / 0.3) ** 2)
    y = ((w / w.sum()) @ ensemble.fine_profiles("PS", d, lam, th, bin_factor=1)).reshape(2, -1)
    y_norm = y / np.array([np.interp(30, th, y[i]) for i in range(2)])[:, None]      # per-wavelength normalization
    r = ensemble.invert(y_norm, K, rel_err=np.full(y.shape, 0.01), free_scale=True)
    vol = lambda n, dd: np.sum(n * dd ** 3 * np.log(dd)) / np.sum(n * dd ** 3)
    assert abs(vol(r.total(), r.d_um) - vol(w, d)) < 0.1 and r.residual_rms < 3
