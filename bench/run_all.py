"""Reproduce every number of the paper in the final configuration (bench.final.common.CONFIG).

usage: python -m bench.run_all [study ...]        (default: all; results in bench/results/final/)
       python -m bench.run_all summary            (only rebuild bench/results/final/SUMMARY.md)

Prerequisites (data, generated once): bench.simdata_band for the 7 polymers (train/cal/test,
also with k range 1e-6 3e-4), bench.simdata_cauchy, bench.final.data all, bench.b2_data index.

Studies (all ML studies use the final configuration; deviations are stated per study):
  S1   headline, 5 seeds, bootstrap CIs, confusion matrix, ECE, selective prediction, timing
  S1k  same with the absorption-aware library (k log-uniform 1e-6-3e-4)
  S2   out-of-distribution tests and remedies (independent Mie code, other index source,
       log-normal CV 5-10 %, 513.3 nm, sizes outside 0.1-100 um, index beyond the band, medium)
  S3   angular window: theta_min 0, 0.5, 1, 2, 5, 10 deg x theta_max 90, 180 deg
  S4   noise level (0.5-10 %) and camera model (16/12 bit, HDR, saturation, background, offset)
  S5   ablation of model choices (2 seeds)
  S6   pixel size 0.04-0.48 deg
  S7   absorption (k up to 1e-2) and biofilm shells, k = 0 vs absorption-aware library
  S9   non-spherical particles (T-matrix library grid 0.5 deg, 5 polymers: library limits)
  S10  material-free n(lambda) retrieval
  S11  submicron densification; S11a Cramer-Rao bounds and separability (no ML)
  S12  ensemble inversion (no ML; bench.b17_ensemble)
  S13  classical Mie fit vs ML vs hybrid on identical features (70 particles; slow)
  S14  timing (run last, on an idle machine)
  R1   measured data: water droplets of the Granada-Amsterdam Light Scattering Database (ensemble inversion)
"""
import json, os, shutil, sys, time
from bench.final import studies as S
from bench.final.common import OUT

STUDIES = {"S1": lambda: S.s1_headline(""), "S1k": lambda: S.s1_headline("_k3e-04"), "S2": S.s2_ood, "S3": S.s3_angles,
           "S4": S.s4_detector, "S5": S.s5_ablation, "S6": S.s6_pixels, "S7": S.s7_absorb_coat, "S9": None, "S10": S.s10_index,
           "S11": S.s11_submicron, "S11a": None, "S12": None, "S13": None, "S14": None, "R1": None}


def run(name):
    if name == "S9":
        from bench.final import shapes; shapes.run()
    elif name == "S11a":
        from bench.final import crb; crb.run()
    elif name == "S12":
        S.run_script("bench.b17_ensemble", log=os.path.join(OUT, "S12_ensemble.log"))
        from bench.common import DATA
        shutil.copy(f"{DATA}/b17.json", os.path.join(OUT, "S12_ensemble.json"))
    elif name == "S13":
        from bench.final import classical; classical.run(int(os.environ.get("S13_WORKERS", 2)))
    elif name == "R1":
        from bench.realdata import water_droplets; water_droplets.run()
    elif name == "S14":
        from bench.final import speed; speed.run()
    else:
        STUDIES[name]()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or list(STUDIES)
    if names != ["summary"]:
        t0 = time.time()
        for n in names:
            t = time.time(); run(n); print(f"=== {n} {time.time()-t:.0f} s (total {time.time()-t0:.0f} s)", flush=True)
    from bench.final.summary import write
    write()
