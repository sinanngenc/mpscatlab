"""Real-data demonstration: size distribution of water droplets in air from the measured F11(theta)
of the Granada-Amsterdam Light Scattering Database (488, 520, 647 nm; 3-177 deg; F11 normalized to
1 at 30 deg at each wavelength). Data: Munoz et al., JQSRT 111 (2010) 187-196, distributed under
the request of citing that paper and Munoz et al., JQSRT 331 (2025) 109252.

The engine's ensemble inversion (regularized NNLS, discrepancy principle on the published errors,
one free scale per wavelength) is run on the three wavelengths jointly. Reference: the Lorenz-Mie fit
of the data providers, log-normal in radius with geometric mean 0.8 um and width 1.5 (m = 1.33);
the width is a geometric standard deviation: with that reading their curves match the data
(chi^2 per point 7.5), with 1.5 as the standard deviation of ln r they do not (457).
Compared: effective radius and variance (Hansen & Travis 1974), the moments scattering constrains. Writes bench/results/final/R1_water_droplets.json and .npz.
"""
import json, os, time, warnings
import numpy as np
from mpscatlab import ensemble as E, forward as F

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "results", "final")
L = np.array([488.0, 520.0, 647.0])


def load():
    v = {l: np.loadtxt(os.path.join(HERE, f"water_droplets_{int(l)}nm.txt"), skiprows=2) for l in L}
    th = v[L[0]][:, 0]
    return th, np.array([v[l][:, 1] for l in L]), np.array([v[l][:, 2] for l in L])


def lognormal_f11(th, rg_um, sg, m=1.33):
    r = np.exp(np.log(rg_um) + np.log(sg) * np.linspace(-4, 4, 401)); w = np.exp(-0.5 * (np.log(r / rg_um) / np.log(sg)) ** 2)
    w /= w.sum(); out = []
    for l in L:
        f = w @ np.array([F.angular_profile(2 * ri, m, 1.0, l, th) for ri in r]); out.append(f / np.interp(30, th, f))
    return np.array(out)


def run():
    t0 = time.time(); th, Y, Er = load(); rel = Er / Y
    K = E.build_kernel(("water",), d_range_um=(0.2, 20.0), n_sizes=60, wavelengths_nm=L, angles_deg=th, medium="air",
                       bin_factor=1, fine_step=0.004)
    r = E.invert(Y, K, rel_err=rel, free_scale=True)
    n = r.total(); d = r.d_um
    Mfit = (K.K[0].T / (np.pi * d ** 3 / 6)) @ (n * np.pi * d ** 3 / 6)          # model F11 from the retrieval
    Mfit = Mfit.reshape(len(L), -1); Mfit /= np.array([np.interp(30, th, Mfit[i]) for i in range(len(L))])[:, None]
    ref = lognormal_f11(th, 0.8, 1.5)
    chi = lambda M: float(np.mean(((Y - M) / Er) ** 2))
    rr = d / 2; reff = float(np.sum(n * rr ** 3) / np.sum(n * rr ** 2)); sw = n * rr ** 2 / np.sum(n * rr ** 2)
    veff = float(np.sum(sw * (rr - reff) ** 2) / reff ** 2); vw = n * rr ** 3 / np.sum(n * rr ** 3)
    lsg = np.log(1.5)
    res = {"retrieved": {"effective_radius_um": reff, "effective_variance": veff,
                         "volume_median_radius_um": float(np.interp(0.5, np.cumsum(vw), rr)), "residual_rms_sigma": r.residual_rms,
                         "chi2_per_point_F11": chi(Mfit), "rms_log_dev_per_wavelength": np.sqrt(np.mean(np.log(Y / Mfit) ** 2, 1)).tolist()},
           "reference_providers_fit": {"radius_geometric_mean_um": 0.8, "geometric_sd": 1.5, "m": 1.33,
                                       "effective_radius_um": 0.8 * np.exp(2.5 * lsg ** 2), "effective_variance": np.exp(lsg ** 2) - 1,
                                       "volume_median_radius_um": 0.8 * np.exp(3 * lsg ** 2),
                                       "chi2_per_point_F11": chi(ref), "rms_log_dev_per_wavelength": np.sqrt(np.mean(np.log(Y / ref) ** 2, 1)).tolist()},
           "kernel": {"material": "water (Daimon 2007)", "medium": "air", "d_range_um": [0.2, 20.0], "cells": 60},
           "seconds": time.time() - t0}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "R1_water_droplets.json"), "w"), indent=1)
    np.savez(os.path.join(OUT, "R1_water_droplets.npz"), th=th, Y=Y, Er=Er, Mfit=Mfit, ref=ref, d=d, n=n)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    run()
