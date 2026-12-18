"""Identifiability over 0.1-100 um and three angular windows (simulation only)."""
import sys, time, warnings
import numpy as np
from mpscatlab import forward as F, materials as M, inverse as I

warnings.simplefilter("ignore", M.OutOfRangeWarning)
OUT = sys.argv[1] if len(sys.argv) > 1 else "scope_results.npz"
rng = np.random.default_rng(0)
lams = np.array([405.0, 450.0, 520.0, 650.0]); th = F.DEFAULT_ANGLES
w = M.get("water").n(lams); mats = M.particles()
F.check_sampling(th, 100.0, 405.0, w[0])

def sim(ds, cvs, mat):
    n = M.get(mat).n(lams)
    return np.array([[F.angular_profile(d, n[j], w[j], lams[j], th, cv=c) for j in range(4)]
                     for d, c in zip(ds, cvs)], dtype=np.float32)

t = time.time()
dtr = np.geomspace(0.1, 100, 300); Ztr, Dtr, Mtr = [], [], []
dte_all, Zte, Dte, Mte = [], [], [], []
for m in mats:
    Ztr.append(sim(dtr, rng.uniform(0.01, 0.05, len(dtr)), m)); Dtr += list(dtr); Mtr += [m] * len(dtr)
    dte = np.exp(rng.uniform(np.log(0.11), np.log(95), 100))
    Zte.append(sim(dte, rng.uniform(0.01, 0.05, len(dte)), m)); Dte += list(dte); Mte += [m] * len(dte)
    print(m, f"{time.time()-t:.0f} s", flush=True)
Ztr, Zte = np.concatenate(Ztr), np.concatenate(Zte)
Dtr, Dte, Mtr, Mte = map(np.array, (Dtr, Dte, Mtr, Mte))

windows = {"0-180": (0, 180), "0-90": (0, 90)}
bins = [(0.1, 1), (1, 10), (10, 100)]
res = {}
for name, (a, b) in windows.items():
    cols = (th >= a) & (th <= b)
    feat = lambda Z: F.to_features(I.add_noise(Z[:, :, cols].astype(float), 0.02, rng)).reshape(len(Z), -1)
    Xtr = np.concatenate([feat(Ztr) for _ in range(2)])
    inv = I.Inverter(n_components=60).fit(Xtr, np.tile(Dtr, 2), np.tile(Mtr, 2))
    p = inv.predict(feat(Zte))
    e = np.abs(p.diameter_um / Dte - 1)
    line = [name]
    for lo, hi in bins:
        s = (Dte >= lo) & (Dte < hi)
        line.append(f"{lo}-{hi} um: med|d err| {np.median(e[s]):.3f}, material acc {np.mean(p.material[s]==Mte[s]):.2f}, flagged {p.flagged[s].mean():.2f}")
        res[f"{name}|{lo}-{hi}"] = (np.median(e[s]), np.mean(p.material[s] == Mte[s]), p.flagged[s].mean())
    print(" | ".join(line), flush=True)
np.savez(OUT, keys=list(res), vals=np.array(list(res.values())))
