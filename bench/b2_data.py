"""Benchmark 2 data: test sets that break the assumptions of the training library.

usage: python -m bench.b2_data <set>
  bhmie     spheres from an independent Mie implementation (scipy spherical Bessel functions)
  index     PS from Sultanova 2009, PMMA from Zhang 2020 Tomson sample (training: Zhang 2020 / Mitsubishi)
  lognormal log-normal size distribution, CV 5-10 % (training: Gaussian, CV 1-5 %)
  lambda    520 nm channel actually at 513.3 nm (others nominal)
  range     sizes outside the training range: 0.05-0.1 um and 100-150 um
"""
import os, sys, time, warnings
import numpy as np
from mpscatlab import forward as F, materials as M
from bench.common import MATS, LAMS, DATA
from bench.simdata import profiles

warnings.simplefilter("ignore", M.OutOfRangeWarning)
TH = F.DEFAULT_ANGLES


def bhmie_i(x, m, mu):
    """Independent Mie reference: Mie coefficients from scipy spherical Bessel functions
    (log-derivative D_n(mx) = j_{n-1}(mx)/j_n(mx) - n/(mx)), angular functions by recurrence.
    (A plain transcription of BHMIE loses accuracy for x > ~150, so it is not used here.)"""
    from scipy.special import spherical_jn, spherical_yn
    N = int(np.ceil(x + 4.05 * x ** (1 / 3) + 2)); n = np.arange(1, N + 1)
    jn, jn1 = spherical_jn(n, x), spherical_jn(n - 1, x)
    yn, yn1 = spherical_yn(n, x), spherical_yn(n - 1, x)
    psi, psi1 = x * jn, x * jn1
    xi, xi1 = x * (jn + 1j * yn), x * (jn1 + 1j * yn1)
    mx = m * x
    D = spherical_jn(n - 1, mx) / spherical_jn(n, mx) - n / mx
    a = ((D / m + n / x) * psi - psi1) / ((D / m + n / x) * xi - xi1)
    b = ((m * D + n / x) * psi - psi1) / ((m * D + n / x) * xi - xi1)
    S1 = np.zeros_like(mu, complex); S2 = np.zeros_like(mu, complex)
    p0, p1 = np.zeros_like(mu), np.ones_like(mu)
    for k in range(1, N + 1):
        tau = k * mu * p1 - (k + 1) * p0
        f = (2 * k + 1) / (k * (k + 1))
        S1 += f * (a[k - 1] * p1 + b[k - 1] * tau); S2 += f * (a[k - 1] * tau + b[k - 1] * p1)
        p0, p1 = p1, ((2 * k + 1) * mu * p1 - (k + 1) * p0) / k
    return (abs(S1) ** 2 + abs(S2) ** 2) / 2


def bhmie_profile(d, cv, n_p, n_med, lam):
    mu = np.cos(np.radians(TH)); z, w = np.polynomial.hermite_e.hermegauss(9); w = w / w.sum()
    out = np.zeros_like(mu)
    for zk, wk in zip(z, w):
        dk = d * (1 + cv * zk)
        x = np.pi * dk * n_med.real / (lam / 1000)
        out += wk * bhmie_i(x, n_p / n_med.real, mu) / (2 * np.pi * n_med.real / (lam / 1000)) ** 2
    return out


def main(kind):
    t = time.time(); rng = np.random.default_rng({"bhmie": 20, "index": 21, "lognormal": 22, "lambda": 23, "range": 24}[kind])
    w = M.get("water").n(LAMS); out = {}
    if kind == "index":
        import yaml
        doc = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref", "PMMA_Zhang2020_Tomson.yml")))
        arr = np.array([[float(v) for v in ln.split()] for ln in doc["DATA"][0]["data"].strip().splitlines()])
        pmma_t = lambda lam: np.interp(np.asarray(lam) / 1000, arr[:, 0], arr[:, 1]) + 1j * np.interp(np.asarray(lam) / 1000, arr[:, 0], arr[:, 2])
        idx = {"PS": M.get("PS_Sultanova").n(LAMS), "PMMA": pmma_t(LAMS)}
        for m, n in idx.items():
            d = np.exp(rng.uniform(np.log(0.11), np.log(95), 60)); cv = rng.uniform(0.01, 0.05, len(d))
            out[m] = (profiles(d, cv, n, w), d, cv)
    else:
        for m in MATS:
            n = M.get(m).n(LAMS)
            if kind == "range":
                d = np.r_[np.exp(rng.uniform(np.log(0.05), np.log(0.1), 10)), np.exp(rng.uniform(np.log(100), np.log(150), 10))]
            else:
                d = np.exp(rng.uniform(np.log(0.11), np.log(95), 40 if kind == "bhmie" else 60))
            if kind == "lognormal":
                cv = rng.uniform(0.05, 0.10, len(d)); Z = profiles(d, cv, n, w, dist="lognormal")
            elif kind == "lambda":
                cv = rng.uniform(0.01, 0.05, len(d)); lam_true = np.array([405.0, 450.0, 513.3, 650.0])
                Z = profiles(d, cv, M.get(m).n(lam_true), M.get("water").n(lam_true), lams=lam_true)
            elif kind == "bhmie":
                cv = rng.uniform(0.01, 0.05, len(d))
                Z = np.array([[bhmie_profile(d[i], cv[i], n[j], w[j], LAMS[j]) for j in range(4)] for i in range(len(d))], np.float32)
            else:
                cv = rng.uniform(0.01, 0.05, len(d)); Z = profiles(d, cv, n, w)
            out[m] = (Z, d, cv)
    for m, (Z, d, cv) in out.items():
        np.savez(f"{DATA}/{kind}_{m}.npz", Z=Z, d=d, cv=cv, mat=m)
    print(kind, {m: v[0].shape for m, v in out.items()}, f"{time.time()-t:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
