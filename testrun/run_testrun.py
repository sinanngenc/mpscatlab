"""MPScatLab test run (CPC program archive).

Runs in a few minutes on one CPU core and exercises the full workflow:
  1. trains a small inverter (PS, PMMA, PE; 1-20 um; four wavelengths; 0-180 deg) with conformal calibration,
  2. simulates 12 test particles listed in input_particles.csv (2 % noise per pixel) and inverts them,
  3. retrieves a size distribution from measured F11 of water droplets (Granada-Amsterdam Light
     Scattering Database; files in input_water_droplets/) with the ensemble module,
  4. reads a small subset of the T-matrix spheroid library (PS, 2.0-4.5 um, spheres k = 0 and oblate
     spheroids k = 3, aspect ratio 1.41; input_tmatrix_subset/) and applies the mismatch flag to
     polydisperse spheres and spheroids on the library's 0.5 deg grid.
Outputs are written to testrun/output/ and compared with testrun/expected_output/.

Usage:  python testrun/run_testrun.py           (writes output/ and compares)
        python testrun/run_testrun.py --update  (regenerates expected_output/)
"""
import csv, json, os, sys, time, warnings
import numpy as np
from mpscatlab import pipeline, ensemble as E, spheroid as S

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "expected_output" if "--update" in sys.argv else "output")
os.makedirs(OUT, exist_ok=True)


def step1_train():
    t = time.time()
    model = pipeline.train(("PE", "PMMA", "PS"), d_range_um=(1.0, 20.0), n_train=120, n_cal=60, n_submicron=0,
                           n_components=40, seed=0)
    model.save(os.path.join(OUT, "model.pkl"))
    return model, time.time() - t


def step2_invert(model):
    rows = list(csv.DictReader(open(os.path.join(HERE, "input_particles.csv"))))
    m = [r["polymer"] for r in rows]; d = np.array([float(r["diameter_um"]) for r in rows])
    cv = np.array([float(r["cv"]) for r in rows]); dn = np.array([float(r["index_offset"]) for r in rows])
    th = model.angles_deg
    P = pipeline.simulate(m, d, cv, dn, model.wavelengths_nm, th, model.medium)
    rng = np.random.default_rng(1)
    P = P * (1 + 0.02 * rng.standard_normal(P.shape))          # 2 % noise per simulated angle
    p = model.predict(th, P)
    out = []
    for i in range(len(rows)):
        out.append({"id": rows[i]["id"], "true_polymer": m[i], "true_diameter_um": d[i],
                    "diameter_um": round(float(p.diameter_um[i]), 4),
                    "interval90_low_um": round(float(p.d_low[i]), 4), "interval90_high_um": round(float(p.d_high[i]), 4),
                    "polymer": str(p.material[i]), "polymer_set": "|".join(map(str, p.polymer_set[i])),
                    "index_group": str(p.index_group[i]), "group_set": "|".join(map(str, p.group_set[i])),
                    "mismatch_flag": int(p.flagged[i])})
    with open(os.path.join(OUT, "output_predictions.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    return out


def step3_ensemble():
    L = (488, 520, 647); v = [np.loadtxt(os.path.join(HERE, "input_water_droplets", f"water_droplets_{l}nm.txt"), skiprows=2) for l in L]
    th = v[0][:, 0]; Y = np.array([a[:, 1] for a in v]); Er = np.array([a[:, 2] for a in v])
    K = E.build_kernel(("water",), d_range_um=(0.2, 20.0), n_sizes=60, wavelengths_nm=np.array(L, float), angles_deg=th,
                       medium="air", bin_factor=1, fine_step=0.004)
    r = E.invert(Y, K, rel_err=Er / Y, free_scale=True)
    d = K.d_um; n = r.total(); rr = d / 2; reff = float((n * rr ** 3).sum() / (n * rr ** 2).sum())
    res = {"effective_radius_um": round(reff, 3), "residual_rms_sigma": round(float(r.residual_rms), 3)}
    json.dump(res, open(os.path.join(OUT, "output_water_droplets.json"), "w"), indent=1)
    return res


def step4_tmatrix():
    m = pipeline.train(("PE", "PMMA", "PS"), d_range_um=(1.0, 20.0), step_deg=0.5, pixel_deg=0.5, n_train=120, n_cal=60,
                       n_submicron=0, n_components=40, seed=0)
    lib = S.load(os.path.join(HERE, "input_tmatrix_subset"), ("PS",)); rng = np.random.default_rng(3); res = {}
    for k, name in ((0, "spheres"), (3, "spheroids_k3")):
        Z, D = [], []
        for dc in np.linspace(2.4, 4.0, 20):
            z = S.polydisperse(lib, "PS", k, dc, 0.03)
            if z is not None:
                Z.append(z); D.append(dc)
        Z = np.array(Z) * (1 + 0.02 * rng.standard_normal((len(Z),) + Z[0].shape))
        p = m.predict(lib.angles_deg, Z)
        res[name] = {"n": len(D), "flagged_fraction": round(float(p.flagged.mean()), 3),
                     "median_size_error": round(float(np.median(np.abs(p.diameter_um / np.array(D) - 1))), 4)}
    json.dump(res, open(os.path.join(OUT, "output_tmatrix.json"), "w"), indent=1)
    return res


def compare():
    ok = True
    a = list(csv.DictReader(open(os.path.join(HERE, "output", "output_predictions.csv"))))
    b = list(csv.DictReader(open(os.path.join(HERE, "expected_output", "output_predictions.csv"))))
    for x, y in zip(a, b):
        for k in ("polymer", "index_group", "mismatch_flag"):
            ok &= x[k] == y[k]
        ok &= abs(float(x["diameter_um"]) / float(y["diameter_um"]) - 1) < 0.02
    p = json.load(open(os.path.join(HERE, "output", "output_water_droplets.json")))
    q = json.load(open(os.path.join(HERE, "expected_output", "output_water_droplets.json")))
    ok &= abs(p["effective_radius_um"] / q["effective_radius_um"] - 1) < 0.02
    p = json.load(open(os.path.join(HERE, "output", "output_tmatrix.json")))
    q = json.load(open(os.path.join(HERE, "expected_output", "output_tmatrix.json")))
    ok &= all(abs(p[k]["flagged_fraction"] - q[k]["flagged_fraction"]) <= 0.1 for k in q)
    return ok


if __name__ == "__main__":
    t0 = time.time()
    model, ttrain = step1_train(); print(f"step 1: model trained in {ttrain:.0f} s")
    out = step2_invert(model)
    for r in out:
        print(f"  {r['id']:>3} {r['true_polymer']:>4} {r['true_diameter_um']:6.2f} um -> {r['diameter_um']:7.3f} um "
              f"[{r['interval90_low_um']:.3f}, {r['interval90_high_um']:.3f}] {r['polymer']:>4} set={r['polymer_set']} "
              f"group={r['index_group']} flag={r['mismatch_flag']}")
    res = step3_ensemble(); print("step 3: water droplets:", res)
    print("step 4: T-matrix subset:", step4_tmatrix())
    print(f"total {time.time() - t0:.0f} s")
    if "--update" not in sys.argv:
        print("comparison with expected_output:", "PASSED" if compare() else "DIFFERENT (see output/)")
