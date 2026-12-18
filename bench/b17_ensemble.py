"""Benchmark 17: ensemble measurements - broad size distributions and mixtures (single scattering).

Kernel: 120 log cells 0.1-100 um built from monodisperse profiles on a 0.4 % grid. Measurements
are simulated on a different fine grid (offset by half a step) with exact log-normal weights,
0.2 deg pixels, 2 % noise per pixel. Volume-weighted statistics (as reported by laser
diffraction, ISO 13320): Dv50 and geometric standard deviation.
(a) PS log-normals: number median 0.5-20 um, sigma_g 1.2-2.0; also with a +0.005 index offset.
(b) Composition: PS + PMMA log-normal blend inverted with a two-material kernel.
(c) Known components (certified bead populations): number fraction by weighted NNLS, with
    +/-1 % batch size uncertainty of the components.
"""
import json, time, warnings
import numpy as np
from bench.common import DATA
from mpscatlab import ensemble as E, forward as F
warnings.simplefilter("ignore")
t0 = time.time(); rng = np.random.default_rng(1700); res = {"psd": [], "composition": [], "components": []}
step = 0.004; lo, hi = np.log(0.1) - 0.2, np.log(100) + 0.2
dm = np.exp(np.arange(lo + step / 2, hi, step))                     # measurement grid (offset)
FM = {m: E.fine_profiles(m, dm) for m in ("PS", "PMMA")}
FM["PS+0.005"] = E.fine_profiles("PS", dm, index_offset=0.005)
print("measurement grids", f"{time.time()-t0:.0f}s", flush=True)
K1 = E.build_kernel(("PS",)); K2 = E.build_kernel(("PS", "PMMA"))
print("kernels", f"{time.time()-t0:.0f}s", flush=True)


def lognormal_w(med, sg):
    w = np.exp(-0.5 * ((np.log(dm) - np.log(med)) / np.log(sg)) ** 2); return w / w.sum()


def measure(P):
    y = P.reshape(4, -1); return y * np.clip(1 + 0.02 * rng.standard_normal(y.shape), 0.05, None)


def dv50(med, sg):
    return med * np.exp(3 * np.log(sg) ** 2)


for key in ("PS", "PS+0.005"):
    for med in (0.5, 2.0, 5.0, 20.0):
        for sg in (1.2, 1.5, 2.0):
            if dv50(med, sg) * sg ** 2.5 > 100 or med / sg ** 2.5 < 0.1:
                continue
            out = []
            for rep in range(3):
                r = E.invert(measure(lognormal_w(med, sg) @ FM[key]), K1)
                v50, vsg = r.stats("volume"); out.append([v50 / dv50(med, sg) - 1, vsg / sg - 1, r.residual_rms])
            m = np.mean(out, 0)
            row = {"material": key, "median_um": med, "sigma_g": sg, "Dv50_rel_err": float(m[0]), "sigma_g_rel_err": float(m[1]),
                   "residual_rms": float(m[2]), "Dv50_rel_err_sd": float(np.std([o[0] for o in out]))}
            res["psd"].append(row); print(row, f"{time.time()-t0:.0f}s", flush=True)
            json.dump(res, open(f"{DATA}/b17.json", "w"), indent=1)

for fPS in (0.2, 0.5, 0.8):
    for (mA, sA), (mB, sB) in [((2.0, 1.3), (8.0, 1.3)), ((5.0, 1.5), (5.0, 1.5))]:
        P = fPS * lognormal_w(mA, sA) @ FM["PS"] + (1 - fPS) * lognormal_w(mB, sB) @ FM["PMMA"]
        r = E.invert(measure(P), K2); fr = r.fractions()
        row = {"PS": [mA, sA], "PMMA": [mB, sB], "true_number_fraction_PS": fPS, "est": fr["PS"], "abs_err": abs(fr["PS"] - fPS),
               "residual_rms": r.residual_rms}
        res["composition"].append(row); print(row, flush=True)
json.dump(res, open(f"{DATA}/b17.json", "w"), indent=1)

comps = {"PS 4.043/PS 7.989": [("PS", 4.043, 0.018), ("PS", 7.989, 0.012)], "PS 2/PMMA 10": [("PS", 2.0, 0.03), ("PMMA", 10.0, 0.03)]}
for name, cc in comps.items():
    errs = []
    for f in np.linspace(0.05, 0.95, 19):
        def prof(m, d, cv, jit=0.0):
            w = np.exp(-0.5 * ((dm - d * (1 + jit)) / (cv * d)) ** 2); w /= w.sum(); return w @ FM[m]
        true = [prof(m, d, cv, rng.normal(0, 0.01)) for m, d, cv in cc]
        y = measure(f * true[0] + (1 - f) * true[1])
        fr, _ = E.fit_components(y, [prof(m, d, cv).reshape(4, -1) for m, d, cv in cc])
        errs.append(abs(fr[0] - f))
    row = {"mixture": name, "fraction_MAE": float(np.mean(errs)), "fraction_max_err": float(np.max(errs))}
    res["components"].append(row); print(row, flush=True)
json.dump(res, open(f"{DATA}/b17.json", "w"), indent=1)
print(f"done {time.time()-t0:.0f}s")
