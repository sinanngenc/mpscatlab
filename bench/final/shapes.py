"""S9: non-spherical particles in the final configuration, on the T-matrix library grid.

Stated deviations from the headline configuration, both forced by the T-matrix libraries:
angles 0-180 deg at 0.5 deg (the library grid; 0.5 deg is also the pixel, so noise is 2 % per
sample), and 5 polymers (PC, PET, PMMA, PS, PVC: no PE/PP T-matrix libraries). Everything else is
final: sphere training/calibration with per-particle index offsets from materials.INDEX_BAND,
PCA 100, one noisy copy, k = 10, 5 % false-flag rate.

Parts: (a) polydisperse spheroids |k| = 1..6 (lib180): flag, AUROC, size error;
(b) Chebyshev T4/T6/T8 and short cylinders (libshapes): flag, AUROC, size error;
(c) flag strength vs particle size within the library (1.3-5.8 um) per shape;
(d) shape diagnostic: trained on spheroids only (unseen families), shape held out, material held out;
    negatives include non-shape perturbations (index shift 0.005-0.015, log-normal CV 6-10 %);
(e) classical chi2 flag on the spheroids for comparison (MieFitter, same grid and noise).
"""
import time, warnings
import numpy as np
from sklearn.metrics import roc_auc_score
from mpscatlab import fit as FT, forward as F, inverse as I, materials as M, spheroid as S
from bench.final.common import save, Timer, PCA

warnings.simplefilter("ignore", M.OutOfRangeWarning)
MATS = ["PC", "PET", "PMMA", "PS", "PVC"]


def run(chi2=True):
    T = Timer("S9")
    from bench.common import TMATRIX
    sph = S.load(f"{TMATRIX}/spheroids", MATS); shp = S.load_shapes(f"{TMATRIX}/shapes", MATS)
    th = sph.angles_deg; lams = np.array(sph.wavelengths_nm); w = M.get("water").n(lams)
    rng = np.random.default_rng(9000)
    feat = lambda Z: F.to_features(I.add_noise(np.asarray(Z, float), 0.02, rng)).reshape(len(Z), -1)

    def sim(ds, cvs, ns, dist="gauss"):
        out = []
        for d, c, n in zip(ds, cvs, ns):
            if dist == "gauss":
                out.append([F.angular_profile(d, n[j], w[j], lams[j], th, cv=c) for j in range(4)])
            else:
                s = np.sqrt(np.log(1 + c * c)); z, wt = np.polynomial.hermite_e.hermegauss(15); wt = wt / wt.sum()
                out.append([sum(wk * F.angular_profile(d * np.exp(s * zk - s * s / 2), n[j], w[j], lams[j], th) for zk, wk in zip(z, wt))
                            for j in range(4)])
        return np.array(out)

    def band_n(m, k):
        b = M.INDEX_BAND.get(m, M.DEFAULT_INDEX_BAND)
        return M.get(m).n(lams)[None] + rng.uniform(-b, b, k)[:, None]

    Ztr, Dtr, Mtr, Zca, Dca, Mca = [], [], [], [], [], []
    for m in MATS:
        d = np.geomspace(0.8, 7.0, 900); Ztr.append(sim(d, rng.uniform(.01, .05, len(d)), band_n(m, len(d)))); Dtr += list(d); Mtr += [m] * len(d)
        d = np.exp(rng.uniform(np.log(1.3), np.log(5.5), 150)); Zca.append(sim(d, rng.uniform(.01, .05, len(d)), band_n(m, len(d))))
        Dca += list(d); Mca += [m] * len(d)
    Ztr, Zca = np.concatenate(Ztr), np.concatenate(Zca); Dtr, Mtr, Dca, Mca = map(np.array, (Dtr, Mtr, Dca, Mca))
    T("spheres")
    SH = sorted(np.unique(shp.shape))

    def draw(poly, keys, n_per, dmax_of):
        Z, D, K, Mm = [], [], [], []
        for m in MATS:
            for k in keys:
                got = tries = 0
                while got < n_per and tries < 3000:
                    tries += 1
                    dc = np.exp(rng.uniform(np.log(1.3), np.log(dmax_of(k)))); z = poly(m, k, dc, rng.uniform(0.02, 0.05))
                    if z is not None:
                        Z.append(z); D.append(dc); K.append(k); Mm.append(m); got += 1
        return np.array(Z), np.array(D), np.array(K), np.array(Mm)

    Zs, Ds, Ks, Ms = draw(lambda m, k, d, c: S.polydisperse(sph, m, k, d, c), [k for k in range(-6, 7) if k], 25, lambda k: 5.8)
    dmax = {s: shp.d_um[shp.shape == s].max() - 0.25 for s in SH}
    Zn, Dn, Kn, Mn = draw(lambda m, k, d, c: S.polydisperse_shape(shp, m, k, d, c), SH, 40, lambda k: dmax[k])
    T(f"spheroids {Zs.shape} shapes {Zn.shape}")

    def perturbed(m, nn, kind):
        d = np.exp(rng.uniform(np.log(1.3), np.log(5.5), nn))
        if kind == "index":
            sh = rng.choice([-1, 1], nn) * rng.uniform(0.005, 0.015, nn)
            return sim(d, rng.uniform(.01, .05, nn), M.get(m).n(lams)[None] + sh[:, None])
        return sim(d, rng.uniform(.06, .10, nn), band_n(m, nn), "lognormal")

    NEG = {m: {k: perturbed(m, 60, k) for k in ("index", "lognormal")} for m in MATS}
    T("perturbations")
    inv = I.Inverter(n_components=PCA).fit(feat(Ztr), Dtr, Mtr, feat(Zca), Dca, Mca)
    Xca, Xs, Xn = feat(Zca), feat(Zs), feat(Zn); XN = {m: {k: feat(v) for k, v in NEG[m].items()} for m in MATS}
    pc, ps, pn = inv.predict(Xca), inv.predict(Xs), inv.predict(Xn)
    auroc = lambda a, b: float(roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b]))
    res = {"deviation": "0.5 deg library grid, 5 polymers (no PE/PP T-matrix libraries)", "spheres_flag": float(pc.flagged.mean()),
           "spheroids": {}, "shapes": {}, "size_dependence": {}, "nonshape_flag": {}}
    for ak in range(1, 7):
        q = np.abs(Ks) == ak; e = np.abs(ps.diameter_um[q] / Ds[q] - 1)
        res["spheroids"][ak] = {"flag": float(ps.flagged[q].mean()), "auroc": auroc(pc.mismatch_score, ps.mismatch_score[q]),
                                "median_size_err": float(np.median(e)),
                                "coverage": float(np.mean((Ds[q] >= ps.d_low[q]) & (Ds[q] <= ps.d_high[q])))}
    for s in SH:
        q = Kn == s; e = np.abs(pn.diameter_um[q] / Dn[q] - 1)
        res["shapes"][s] = {"flag": float(pn.flagged[q].mean()), "auroc": auroc(pc.mismatch_score, pn.mismatch_score[q]),
                            "median_size_err": float(np.median(e)),
                            "median_size_err_unflagged": float(np.median(e[~pn.flagged[q]])) if (~pn.flagged[q]).any() else None}
    for k in ("index", "lognormal"):
        res["nonshape_flag"][k] = float(np.mean(np.concatenate([inv.predict(XN[m][k]).flagged for m in MATS])))
    # (c) size dependence: thirds of the library size range
    edges = [1.3, 2.4, 3.6, 6.2]
    for name, sc, D, K in (("spheroid|k|=1", ps.mismatch_score, Ds, np.abs(Ks) == 1), ("spheroid|k|>=2", ps.mismatch_score, Ds, np.abs(Ks) >= 2),
                           *[(s, pn.mismatch_score, Dn, Kn == s) for s in SH]):
        r = {}
        for a, b in zip(edges[:-1], edges[1:]):
            q = K & (D >= a) & (D < b); qc = (Dca >= a) & (Dca < b)
            if q.sum() >= 5:
                r[f"{a}-{b}"] = {"n": int(q.sum()), "flag": float((sc[q] > 1).mean()), "median_score": float(np.median(sc[q])),
                                 "auroc": auroc(pc.mismatch_score[qc], sc[q])}
        res["size_dependence"][name] = r
    T("flags")
    # (d) shape diagnostic
    neg = lambda excl=None: np.concatenate([Xca[Mca != excl]] + [XN[m][k] for m in MATS if m != excl for k in XN[m]])
    dA = I.ShapeDiagnostic(inv, th, 4).fit(Xs, neg())
    res["diag_spheroid_trained"] = {s: float((dA.predict_proba(Xn[Kn == s]) > .5).mean()) for s in SH}
    res["diag_shape_held_out"] = {}
    for s in SH:
        dB = I.ShapeDiagnostic(inv, th, 4).fit(np.concatenate([Xs, Xn[Kn != s]]), neg())
        res["diag_shape_held_out"][s] = float((dB.predict_proba(Xn[Kn == s]) > .5).mean())
    res["diag_material_held_out"] = {}
    for m in MATS:
        dB = I.ShapeDiagnostic(inv, th, 4).fit(np.concatenate([Xs[Ms != m], Xn[Mn != m]]), neg(m))
        pos = np.concatenate([Xs[Ms == m], Xn[Mn == m]])
        res["diag_material_held_out"][m] = {"spheres": float((dB.predict_proba(Xca[Mca == m]) > .5).mean()),
                                            "nonspherical": float((dB.predict_proba(pos) > .5).mean()),
                                            "index_shift": float((dB.predict_proba(XN[m]["index"]) > .5).mean()),
                                            "lognormal": float((dB.predict_proba(XN[m]["lognormal"]) > .5).mean()),
                                            "auroc": auroc(dB.predict_proba(Xca[Mca == m]), dB.predict_proba(pos))}
    T("diagnostic")
    save("S9_shapes", res)
    if chi2:
        # (e) classical chi2 flag, 100 calibration spheres, 6 spheroids per |k| per polymer
        fitter = FT.MieFitter(MATS, lams, th, d_range_um=(0.8, 7.0), n_table=800, n_candidates=4, cv_starts=(0.03,), maxfev=60)
        ic = rng.choice(len(Xca), 100, replace=False); ch = fitter.fit(Xca[ic]).chi2; thr = float(np.quantile(ch, .95))
        sel = np.concatenate([np.where((np.abs(Ks) == ak) & (Ms == m))[0][:6] for ak in range(1, 7) for m in MATS])
        r = fitter.fit(Xs[sel]); ak = np.abs(Ks[sel])
        res["chi2"] = {"threshold": thr, "mean_s_per_fit": float(r.seconds.mean()),
                       **{int(a): {"flag": float((r.chi2[ak == a] > thr).mean()), "auroc": auroc(ch, r.chi2[ak == a]),
                                   "median_size_err": float(np.median(np.abs(r.diameter_um[ak == a] / Ds[sel][ak == a] - 1)))} for a in range(1, 7)}}
        res["knn_same_particles"] = {int(a): float(ps.flagged[sel][ak == a].mean()) for a in range(1, 7)}
        save("S9_shapes", res); T("chi2")
    return res


if __name__ == "__main__":
    run()
