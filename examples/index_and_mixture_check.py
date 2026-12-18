"""n(lambda) regression and binary-mixture fraction, simulation only."""
import time, warnings
import numpy as np
from mpscatlab import library as L, inverse as I, mixture as X, forward as F, materials as M

warnings.simplefilter("ignore", M.OutOfRangeWarning)
rng = np.random.default_rng(1)
NOISE = 0.02

# 1) continuous-index library: train / independent test
t = time.time()
tr = L.generate_cauchy(4000, seed=0)
te = L.generate_cauchy(1000, seed=1)
print(f"index libraries: {time.time()-t:.0f} s")
noisy = lambda lib: np.vstack([F.to_features(np.exp(np.log(10) * x.reshape(len(lib.wavelengths_nm), -1))
                                             * np.clip(1 + NOISE * rng.standard_normal((len(lib.wavelengths_nm), len(lib.angles_deg))), 0.05, None)).ravel()
                              for x in lib.X])
reg = I.IndexRegressor().fit(noisy(tr), tr.diameter_um, tr.n_real)
d_hat, n_hat = reg.predict(noisy(te))
print("Cauchy test: median |d err| %.4f, MAE n per wavelength %s" %
      (np.median(abs(d_hat / te.diameter_um - 1)), np.round(np.mean(abs(n_hat - te.n_real), axis=0), 4)))

# real polymers (not in training as materials, only through the Cauchy box)
lam = np.array(tr.wavelengths_nm); w = M.get("water").n(lam)
for m in ("PS", "PMMA", "PET", "PVC", "PC"):
    n = M.get(m).n(lam)
    ds = rng.uniform(1, 10, 100)
    Xm = np.array([np.concatenate([F.to_features(F.angular_profile(d, n[j], w[j], lam[j], tr.angles_deg, cv=0.02)
                   * 1.0) for j in range(4)]) for d in ds])
    Xm = noisy(type("o", (), {"X": Xm, "wavelengths_nm": tr.wavelengths_nm, "angles_deg": tr.angles_deg})())
    dh, nh = reg.predict(Xm)
    print(f"{m:5s} true n {np.round(n.real,4)}  median est {np.round(np.median(nh,axis=0),4)}  median |d err| {np.median(abs(dh/ds-1)):.4f}")

# 2) binary mixture: PS 4.043 / 7.989 um (certificate diameters), number fraction of the 4 um component
A, B = X.Component("PS", 4.043, 0.018), X.Component("PS", 7.989, 0.012)
f_tr = np.repeat(np.linspace(0, 1, 21), 20)
f_te = rng.uniform(0, 1, 300)
add = lambda Xf: np.vstack([F.to_features(np.exp(np.log(10) * x.reshape(4, -1)) *
                            np.clip(1 + NOISE * rng.standard_normal((4, x.size // 4)), 0.05, None)).ravel() for x in Xf])
Xtr = add(X.simulate(A, B, f_tr, size_jitter=0.01, seed=2))
Xte = add(X.simulate(A, B, f_te, size_jitter=0.01, seed=3))
fr = X.FractionRegressor().fit(Xtr, f_tr)
print("mixture PS4/PS8: MAE number fraction %.4f" % np.mean(abs(fr.predict(Xte) - f_te)))
