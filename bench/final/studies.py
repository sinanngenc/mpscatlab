"""Studies of the final-configuration reproduction (bench/run_all.py). One function per study;
each writes results/final/<name>.json. Configuration and its stated deviations: bench.final.common.
"""
import os, subprocess, sys, time, warnings
import numpy as np
from mpscatlab import forward as F, fit as FT, inverse as I, materials as M, pipeline
from bench.common import DATA, LAMS, M7, feats_pixel
from bench.final.common import data, inverter, metrics, save, Timer, BIN, NOISE, PCA, OUT

warnings.simplefilter("ignore", M.OutOfRangeWarning)
L = np.array(LAMS)
FD = f"{DATA}/final"
DECADES = [(0.1, 1), (1, 10), (10, 100)]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def loadf(kind, mats=M7, key="Z"):
    Z, D, Mm, N, extra = [], [], [], [], {}
    for m in mats:
        z = np.load(f"{FD}/{kind}_{m}.npz")
        Z.append(z[key]); D.append(z["d"]); Mm += [m] * len(z["d"]); N.append(z["n"])
    return np.concatenate(Z), np.concatenate(D), np.array(Mm), np.concatenate(N)


def groups(mat):
    return np.array([M.group_of(m) for m in mat])


def ece(conf, correct, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            e += s.mean() * abs(conf[s].mean() - correct[s].mean())
    return float(e)


def pix_angles(cols=None, b=BIN):
    th = F.DEFAULT_ANGLES if cols is None else F.DEFAULT_ANGLES[cols]
    a = (len(th) // b) * b
    return th[:a].reshape(-1, b).mean(1)


def det_feats(Z, rng, **kw):
    """Detector model applied to 0.2 deg pixel intensities (pixel integration first)."""
    P = FT.bin_profile(np.asarray(Z, float), BIN)
    return F.to_features(I.detector(P, rng, angles_deg=pix_angles(), **kw)).reshape(len(Z), -1)


# ------------------------------------------------------------------ S1 headline
def s1_headline(variant=""):
    T = Timer("S1" + variant)
    Zte, Dte, Mte, _, _ = data("test"); G = groups(Mte); N = len(Dte)
    keys = ("err", "flag", "cov", "mat", "grp", "mset", "msz", "gset", "gsz", "score")
    per = {k: [] for k in keys}; times = []; conf = {"material": [], "group": []}; cm = np.zeros((7, 7), int)
    for s in range(5):
        rng = np.random.default_rng(1900 + s); t = time.time()
        inv = inverter(rng, variant, seed=s); tf = time.time() - t
        X = feats_pixel(Zte, rng); t = time.time(); p = inv.predict(X); tp = (time.time() - t) / N
        ms, gs = inv.prediction_sets(X); times.append((tf, tp))
        per["err"].append(np.abs(p.diameter_um / Dte - 1)); per["flag"].append(p.flagged.astype(float))
        per["cov"].append(((Dte >= p.d_low) & (Dte <= p.d_high)).astype(float)); per["mat"].append((p.material == Mte).astype(float))
        per["grp"].append((p.index_group == G).astype(float)); per["score"].append(p.mismatch_score)
        per["mset"].append(np.array([m in x for m, x in zip(Mte, ms)], float)); per["msz"].append(np.array([len(x) for x in ms], float))
        per["gset"].append(np.array([g in x for g, x in zip(G, gs)], float)); per["gsz"].append(np.array([len(x) for x in gs], float))
        Pg = p.material_prob @ inv._G
        conf["material"].append(ece(p.material_prob.max(1), p.material == Mte))
        conf["group"].append(ece(Pg.max(1), np.array(inv._groups)[Pg.argmax(1)] == G))
        for a, b in zip(Mte, p.material):
            cm[M7.index(a), M7.index(b)] += 1
        T(f"seed {s} med {np.median(per['err'][-1]):.4f} flag {per['flag'][-1].mean():.3f} cov {per['cov'][-1].mean():.3f}")
    A = {k: np.mean(v, 0) for k, v in per.items()}
    E = np.array(per["err"]); U = 1 - np.array(per["flag"]); C = np.array(per["cov"])
    brng = np.random.default_rng(0)

    def f(idx):
        e = E[:, idx]; u = U[:, idx] > 0; c = C[:, idx]
        return {"median_err": float(np.mean(np.median(e, 1))), "p90_err": float(np.mean(np.quantile(e, .9, axis=1))),
                "flag": float(A["flag"][idx].mean()), "coverage": float(A["cov"][idx].mean()),
                "coverage_unflagged": float(np.mean([c[i][u[i]].mean() for i in range(len(c))])),
                "polymer_acc": float(A["mat"][idx].mean()), "group_acc": float(A["grp"][idx].mean()),
                "polymer_set_cov": float(A["mset"][idx].mean()), "polymer_set_size": float(A["msz"][idx].mean()),
                "group_set_cov": float(A["gset"][idx].mean()), "group_set_size": float(A["gsz"][idx].mean())}

    def stat(sel):
        base = f(sel); boots = [f(brng.choice(sel, len(sel))) for _ in range(1000)]
        return {k: [v, float(np.quantile([b[k] for b in boots], .025)), float(np.quantile([b[k] for b in boots], .975))] for k, v in base.items()}

    res = {"seeds": 5, "fit_s": float(np.mean([t[0] for t in times])), "predict_ms": float(np.mean([t[1] for t in times]) * 1e3),
           "all": stat(np.arange(N))}
    for lo, hi in DECADES:
        res[f"{lo}-{hi}"] = stat(np.where((Dte >= lo) & (Dte < hi))[0])
    res["ece"] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in conf.items()}
    # conditional coverage: per polymer and per position of the particle's index in its band
    res["by_polymer"] = {m: {k: f(np.where(Mte == m)[0])[k] for k in ("median_err", "flag", "coverage", "coverage_unflagged",
                                                                       "group_acc", "polymer_set_cov", "group_set_cov")} for m in M7}
    dn = np.concatenate([np.load(f"{DATA}/band/test_{m}.npz")["dn"] for m in M7])   # test set is the same for both variants
    rel = np.abs(dn) / np.array([M.INDEX_BAND.get(m, M.DEFAULT_INDEX_BAND) for m in Mte])
    res["by_band_position"] = {f"{a}-{b}": f(np.where((rel >= a) & (rel < b))[0])["coverage"] for a, b in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01))}
    res["confusion"] = {"labels": M7, "counts_5seeds": cm.tolist()}
    # selective prediction: accept the particles with the lowest mismatch scores
    sel_curve = []
    for q in (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5):
        r = []
        for s in range(5):
            sc = per["score"][s]; keep = sc <= np.quantile(sc, q)
            r.append([keep.mean(), np.median(E[s][keep]), np.quantile(E[s][keep], .9), C[s][keep].mean(), per["mat"][s][keep].mean(),
                      per["grp"][s][keep].mean()])
        m = np.mean(r, 0)
        sel_curve.append(dict(zip(("retained", "median_err", "p90_err", "coverage", "polymer_acc", "group_acc"), map(float, m))))
    res["selective"] = sel_curve
    save("S1_headline" + variant, res)
    T("done")
    return res


# ------------------------------------------------------------------ S2 out of distribution
def s2_ood():
    T = Timer("S2"); rng = np.random.default_rng(2000)
    inv = inverter(rng)
    Zte, Dte, Mte, _, _ = data("test")
    res = {"nominal": metrics(inv.predict(feats_pixel(Zte, rng)), Dte, Mte)}
    for kind in ("bhmie", "lognormal", "lambda"):
        Z, D, Mm, _ = loadf(kind); res[kind] = metrics(inv.predict(feats_pixel(Z, rng)), D, Mm); T(f"{kind} {res[kind]['median_err']:.4f}")
    # index from a different source (two polymers with independent measurements)
    Z, D, Mm = [], [], []
    for m in ("PS", "PMMA"):
        z = np.load(f"{DATA}/index_{m}.npz"); Z.append(z["Z"]); D.append(z["d"]); Mm += [m] * len(z["d"])
    res["index_source"] = metrics(inv.predict(feats_pixel(np.concatenate(Z), rng)), np.concatenate(D), np.array(Mm))
    Z, D, Mm, _ = loadf("range"); p = inv.predict(feats_pixel(Z, rng))
    for nm, s in (("range_below_0.1", D < 0.1), ("range_above_100", D > 100)):
        res[nm] = {"flag": float(p.flagged[s].mean()), "size_edge": float(p.at_size_edge[s].mean()),
                   "mismatch_only": float((p.mismatch_score[s] > 1).mean()), "median_err": float(np.median(np.abs(p.diameter_um[s] / D[s] - 1)))}
    Z, D, Mm, N = loadf("offset"); p = inv.predict(feats_pixel(Z, rng)); dn = np.load(f"{FD}/offset_PC.npz")["dn"]
    dn = np.tile(dn, 7)
    res["index_offset_beyond_band"] = {str(v): metrics(_sub(p, dn == v), D[dn == v], Mm[dn == v], decades=False) for v in np.unique(dn)}
    for key, name in (("Z_w5", "water_5C"), ("Z_w30", "water_30C"), ("Z_sea", "seawater_S35_15C")):
        Z, D, Mm, _ = loadf("media", key=key); res[name] = metrics(inv.predict(feats_pixel(Z, rng)), D, Mm)
    T("base done")
    # remedies
    rem = {}
    tr = [np.concatenate(x) for x in zip(loadf("sea_train"), loadf("sea_sub"))]; ca = loadf("sea_cal")
    f = lambda Z: feats_pixel(Z, rng)
    inv_sea = I.Inverter(n_components=PCA).fit(f(tr[0]), tr[1], tr[2], f(ca[0]), ca[1], ca[2])
    Z, D, Mm, _ = loadf("media", key="Z_sea")
    rem["seawater_with_declared_medium"] = metrics(inv_sea.predict(f(Z)), D, Mm)
    rem["water_particles_into_seawater_model"] = metrics(inv_sea.predict(f(Zte)), Dte, Mte)
    tr = [np.concatenate(x) for x in zip(loadf("dist_train"), loadf("dist_sub"))]; ca = loadf("dist_cal")
    inv_d = I.Inverter(n_components=PCA).fit(f(tr[0]), tr[1], tr[2], f(ca[0]), ca[1], ca[2])
    for kind in ("lognormal",):
        Z, D, Mm, _ = loadf(kind); rem[f"{kind}_with_distribution_robust_library"] = metrics(inv_d.predict(f(Z)), D, Mm)
    rem["nominal_with_distribution_robust_library"] = metrics(inv_d.predict(f(Zte)), Dte, Mte)
    Z, D, Mm, _ = loadf("bhmie"); rem["bhmie_with_distribution_robust_library"] = metrics(inv_d.predict(f(Z)), D, Mm)
    res["remedies"] = rem
    save("S2_ood", res); T("done")
    return res


def _sub(p, m):
    import copy
    q = copy.copy(p)
    for k, v in vars(p).items():
        if isinstance(v, np.ndarray) and len(v) == len(m):
            setattr(q, k, v[m])
    return q


# ------------------------------------------------------------------ S3 angular window
def s3_angles():
    T = Timer("S3"); res = {}
    Zte, Dte, Mte, _, _ = data("test"); th = F.DEFAULT_ANGLES
    for tmax in (90, 180):
        for tmin in (0, 0.5, 1, 2, 5, 10):
            cols = np.where((th >= tmin - 1e-9) & (th <= tmax + 1e-9))[0]
            rng = np.random.default_rng(3000)
            inv = inverter(rng, cols=cols)
            r = metrics(inv.predict(feats_pixel(Zte, rng, cols=cols)), Dte, Mte); res[f"{tmin}-{tmax}"] = r
            T(f"{tmin}-{tmax} med {r['median_err']:.4f} grp {r['group_acc']:.3f}")
    save("S3_angles", res)
    return res


# ------------------------------------------------------------------ S4 noise and detector
def s4_detector():
    T = Timer("S4"); Zte, Dte, Mte, _, _ = data("test"); res = {"snr_matched": {}, "snr_default_model": {}, "camera": {}}
    rng = np.random.default_rng(4000); base = inverter(rng)
    for nz in (0.005, 0.01, 0.02, 0.05, 0.10):
        X = feats_pixel(Zte, rng, noise=nz)
        res["snr_default_model"][str(nz)] = metrics(base.predict(X), Dte, Mte)
        inv = base if nz == NOISE else inverter(rng, noise=nz)
        res["snr_matched"][str(nz)] = metrics(inv.predict(feats_pixel(Zte, rng, noise=nz)), Dte, Mte)
        T(f"noise {nz} matched {res['snr_matched'][str(nz)]['median_err']:.4f}")
    HDR = (1.0, 16.0, 256.0)
    conds = {"16bit_single": {"hdr": (1.0,)}, "hdr": {}, "hdr_12bit": {"bits": 12}, "hdr_saturated_x10": {"peak_fraction": 9.0},
             "hdr_background1e-4": {"background": 1e-4}, "hdr_background1e-3": {"background": 1e-3}, "hdr_background1e-2": {"background": 1e-2},
             "hdr_offset+0.1": {"angle_offset_deg": 0.1}, "hdr_offset-0.1": {"angle_offset_deg": -0.1},
             "hdr_offset+0.2": {"angle_offset_deg": 0.2}, "hdr_offset-0.2": {"angle_offset_deg": -0.2}}
    pa = pix_angles()
    models = {"default (2 % noise)": base,
              "detector-aware: HDR, offset +/-0.25 deg": inverter(rng, featfun=lambda Z: pipeline.detector_features(
                  FT.bin_profile(np.asarray(Z, float), BIN), rng, pa, hdr=HDR, offset_range_deg=0.25)),
              "detector-aware: HDR, offset +/-0.25 deg, background 0-1e-3": inverter(rng, featfun=lambda Z: pipeline.detector_features(
                  FT.bin_profile(np.asarray(Z, float), BIN), rng, pa, hdr=HDR, offset_range_deg=0.25, background_range=1e-3))}
    for mn, inv in models.items():
        res["camera"][mn] = {}
        for cn, kw in conds.items():
            res["camera"][mn][cn] = metrics(inv.predict(det_feats(Zte, rng, **{"hdr": HDR, **kw})), Dte, Mte, decades=False)
            T(f"{mn} {cn} {res['camera'][mn][cn]['median_err']:.4f} flag {res['camera'][mn][cn]['flag']:.3f}")
    save("S4_detector", res)
    return res


# ------------------------------------------------------------------ S5 ablation
def s5_ablation():
    from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor, RandomForestRegressor)
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    T = Timer("S5"); Zte, Dte, Mte, _, _ = data("test")
    REG = {"ExtraTrees (default)": None, "RandomForest": RandomForestRegressor(300, n_jobs=-1, random_state=0),
           "HistGB": HistGradientBoostingRegressor(max_iter=400, random_state=0), "kNN": KNeighborsRegressor(5, weights="distance"),
           "MLP": MLPRegressor(hidden_layer_sizes=(256, 128), max_iter=800, early_stopping=True, random_state=0),
           "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 13))}
    CLF = {"ExtraTrees": ExtraTreesClassifier(300, n_jobs=-1, random_state=0),
           "HistGB": HistGradientBoostingClassifier(max_iter=400, random_state=0), "kNN": KNeighborsClassifier(5, weights="distance"),
           "MLP": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=800, early_stopping=True, random_state=0),
           "Logistic": LogisticRegression(max_iter=3000, C=10)}
    runs = [("regressor", k, {"regressor": v} if v is not None else {}) for k, v in REG.items()]
    runs += [("classifier", k, {"classifier": v}) for k, v in CLF.items()]
    runs += [("pca", str(n), {"n_components": n}) for n in (10, 20, 40, 60, 200, None)]
    runs += [("k", str(k), {"k_neighbors": k}) for k in (5, 20, 40)]
    runs += [("copies", str(c), {"_copies": c}) for c in (3,)]
    res = []
    for group, name, kw in runs:
        out = []
        for s in range(2):
            rng = np.random.default_rng(5000 + s); kw2 = dict(kw); c = kw2.pop("_copies", 1)
            Ztr, Dtr, Mtr, _, _ = data("train"); Zca, Dca, Mca, _, _ = data("cal")
            Xtr = np.concatenate([feats_pixel(Ztr, rng) for _ in range(c)])
            t = time.time()
            inv = I.Inverter(**{"n_components": PCA, "seed": s, **kw2}).fit(Xtr, np.tile(Dtr, c), np.tile(Mtr, c), feats_pixel(Zca, rng), Dca, Mca)
            tf = time.time() - t; X = feats_pixel(Zte, rng); t = time.time(); p = inv.predict(X); tp = (time.time() - t) / len(X)
            r = metrics(p, Dte, Mte)
            out.append([r["median_err"], r["p90_err"], r["polymer_acc"], r["group_acc"], r["0.1-1"]["group_acc"], r["flag"], r["coverage"], tf, tp * 1e3])
        m = np.mean(out, 0)
        res.append(dict(group=group, name=name, **dict(zip(("median_err", "p90_err", "polymer_acc", "group_acc", "group_acc_submicron",
                                                              "flag", "coverage", "fit_s", "predict_ms"), map(float, m)))))
        T(f"{group} {name} med {m[0]:.4f} grp {m[3]:.3f} cov {m[6]:.3f}")
        save("S5_ablation", {"runs": res})
    return res


# ------------------------------------------------------------------ S6 pixels
def s6_pixels():
    T = Timer("S6"); Zte, Dte, Mte, _, _ = data("test"); res = {}
    for b in (1, 2, 5, 12):
        rng = np.random.default_rng(6000); inv = inverter(rng, bin_factor=b)
        res[f"{0.04*b:.2f}deg"] = metrics(inv.predict(feats_pixel(Zte, rng, bin_factor=b)), Dte, Mte); T(f"bin {b}")
    save("S6_pixels", res)
    return res


# ------------------------------------------------------------------ S7 absorption and coatings
def s7_absorb_coat():
    from bench.simdata import profiles
    T = Timer("S7"); Zte, Dte, Mte, Nte, CVte = data("test"); nw = M.get("water").n(L)
    sel = np.concatenate([np.where(Mte == m)[0][::2] for m in M7])
    rng = np.random.default_rng(7000)
    models = {"k=0 library": inverter(rng), "absorption-aware library (k<=3e-4)": inverter(rng, variant="_k3e-04")}
    sets = {"k=0": Zte[sel]}
    for k in (1e-4, 3e-4, 1e-3, 1e-2):
        sets[f"k={k:g}"] = np.stack([profiles(Dte[i:i + 1], CVte[i:i + 1], Nte[i] + 1j * k, nw)[0] for i in sel]); T(f"k {k}")
    small = np.concatenate([np.where((Mte == m) & (Dte <= 20))[0][:15] for m in M7])
    coat = {}
    for t in (0.05, 0.30):
        coat[t] = np.array([[F.coated_profile(Dte[i], t, Nte[i][j], 1.38, nw[j], L[j], F.DEFAULT_ANGLES, cv=CVte[i], n_quad=5)
                             for j in range(4)] for i in small]); T(f"shell {t}")
    res = {}
    for mn, inv in models.items():
        res[mn] = {n: metrics(inv.predict(feats_pixel(Z, rng)), Dte[sel], Mte[sel]) for n, Z in sets.items()}
        res[mn]["reference d<=20"] = metrics(inv.predict(feats_pixel(Zte[small], rng)), Dte[small], Mte[small], decades=False)
        for t, Z in coat.items():
            r = metrics(inv.predict(feats_pixel(Z, rng)), Dte[small], Mte[small], decades=False)
            p = inv.predict(feats_pixel(Z, rng)); r["median_err_vs_outer"] = float(np.median(np.abs(p.diameter_um / (Dte[small] + 2 * t) - 1)))
            res[mn][f"biofilm shell {int(t*1000)} nm"] = r
        T(mn)
    save("S7_absorb_coat", res)
    return res


# ------------------------------------------------------------------ S10 n(lambda) retrieval
def s10_index():
    T = Timer("S10"); rng = np.random.default_rng(10000)
    C = f"{DATA}/cauchy"
    tr = np.load(f"{C}/train.npz"); ca = np.load(f"{C}/cal.npz")
    reg = I.IndexRegressor(n_components=PCA).fit(feats_pixel(tr["Z"], rng), tr["d"], tr["n"], feats_pixel(ca["Z"], rng), ca["d"], ca["n"])
    Zte, Dte, Mte, Nte, _ = data("test")
    X = feats_pixel(Zte, rng); _, _, _, n, nh = reg.intervals(X); lo, hi = n - nh, n + nh
    n520 = Nte[:, 2]; e = np.abs(n[:, 2] - n520)
    res = {}
    for name, s in [("all", np.ones(len(Dte), bool))] + [(f"{a}-{b}", (Dte >= a) & (Dte < b)) for a, b in DECADES]:
        res[name] = {"n520_median_abs_err": float(np.median(e[s])), "n520_p90_abs_err": float(np.quantile(e[s], .9)),
                     "coverage": float(np.mean((n520[s] >= lo[s, 2]) & (n520[s] <= hi[s, 2])))}
    for m in M7:
        s = Mte == m; res[m] = {"n520_median_abs_err": float(np.median(e[s])), "coverage": float(np.mean((n520[s] >= lo[s, 2]) & (n520[s] <= hi[s, 2])))}
    save("S10_index", res); T("done")
    return res


# ------------------------------------------------------------------ S11 information limit and submicron densification
def s11_submicron():
    """Submicron densification: the default library (300 log-spaced + 200 extra sizes in 0.1-1 um per
    polymer) vs the same without the extra sizes, 3 seeds."""
    T = Timer("S11"); Zte, Dte, Mte, _, _ = data("test"); res = {}
    for s in range(3):
        rng = np.random.default_rng(11000 + s); X = None
        for name, sub in (("default (with submicron densification)", True), ("without densification", False)):
            inv = inverter(rng, seed=s, sub=sub)
            X = feats_pixel(Zte, rng) if X is None else X
            res.setdefault(name, []).append(metrics(inv.predict(X), Dte, Mte))
        T(f"seed {s}")
    out = {}
    for name, rs in res.items():
        out[name] = {"0.1-1 group_acc": float(np.mean([r["0.1-1"]["group_acc"] for r in rs])),
                     "0.1-1 median_err": float(np.mean([r["0.1-1"]["median_err"] for r in rs])),
                     "0.1-1 coverage": float(np.mean([r["0.1-1"]["coverage"] for r in rs])),
                     "all group_acc": float(np.mean([r["group_acc"] for r in rs])),
                     "all polymer_acc": float(np.mean([r["polymer_acc"] for r in rs])),
                     "all median_err": float(np.mean([r["median_err"] for r in rs])), "runs": rs}
    save("S11_submicron", out)
    return out


def run_script(module, *args, log=None):
    """Run a physics-only benchmark (no ML) as its own process."""
    env = dict(os.environ, MIEPYTHON_USE_JIT="1")
    with open(log or os.devnull, "w") as fh:
        subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)
