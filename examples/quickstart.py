"""Quickstart: single-particle inversion and an ensemble size distribution (a few minutes on two cores).

python examples/quickstart.py

The model here is a reduced version of the default (three polymers, 1-20 um) so that it trains
quickly; pipeline.train() without arguments builds the configuration used in the paper.
"""
import warnings

import numpy as np

from mpscatlab import ensemble, forward, inverse, materials, pipeline

warnings.simplefilter("ignore", materials.OutOfRangeWarning)
rng = np.random.default_rng(0)

# 1) model: 3 polymers with index bands, 1-20 um, 0-180 deg at 0.04 deg into 0.2 deg pixels, 2 % noise
model = pipeline.train(materials_list=("PS", "PMMA", "PE"), d_range_um=(1, 20), n_train=150, n_cal=60)

# 2) a "measured" particle: PMMA, 7.3 um, CV 2 %, index 0.004 above nominal, 16-bit camera with HDR
lam = np.array(pipeline.DEFAULT_WAVELENGTHS); w = materials.get("water").n(lam); n = materials.get("PMMA").n(lam) + 0.004
th = model.angles_deg
Z = np.array([forward.angular_profile(7.3, n[j], w[j], lam[j], th, cv=0.02) for j in range(len(lam))])
P = inverse.detector(pipeline.pixel_integrate(Z, model.bin_factor), rng, hdr=(1, 16, 256))
p = model.predict(model.pixel_angles_deg, P)
print(f"d = {p.diameter_um[0]:.2f} um (90 % interval {p.d_low[0]:.2f}-{p.d_high[0]:.2f}), polymer {p.material[0]}, "
      f"index group {p.index_group[0]}, sets {p.polymer_set[0]} / {p.group_set[0]}, "
      f"mismatch score {p.mismatch_score[0]:.2f} (flagged {p.flagged[0]})")

# 3) is the suspension dilute enough for single scattering? 1e4 particles/mL of 7 um, 10 mm path
print("optical depth %.3g, single scattering ok: %s" % forward.single_scattering_check(7.3, n[2], w[2], lam[2], 1e4, 10)[::-1])

# 4) ensemble: PS suspension with a log-normal distribution (number median 3 um, sigma_g 1.4)
K = ensemble.build_kernel(("PS",), d_range_um=(0.5, 30), n_sizes=60, angles_deg=th, bin_factor=model.bin_factor)
d = np.exp(np.arange(np.log(0.4), np.log(40), 0.004)); wts = np.exp(-0.5 * (np.log(d / 3.0) / np.log(1.4)) ** 2)
y = ((wts / wts.sum()) @ ensemble.fine_profiles("PS", d, angles_deg=th, bin_factor=model.bin_factor)).reshape(len(lam), -1)
y = inverse.add_noise(y, 0.02, rng)
r = ensemble.invert(y, K)
print("ensemble: number median %.2f um, sigma_g %.2f (true 3.00, 1.40); residual flag %s" % (*r.stats("number"), r.flagged))
