# Benchmarks: reproduction of every number in the paper

All results are simulations. One runner, one configuration:

    bench/make_data.sh                 # data sets (once; output in $MPSCATLAB_DATA, default <repo>/benchdata)
    python -m bench.run_all            # all studies; JSON per study and SUMMARY.md in bench/results/final/
    python -m bench.run_all S2 S3      # selected studies
    python -m bench.final.classical 12 100   # classical fit at full scale (100 particles per polymer, 12 workers)

T-matrix libraries for the shape study: `$MPSCATLAB_TMATRIX/spheroids` and `.../shapes` (default
`<repo>/tlib`), from the Zenodo record doi:10.5281/zenodo.24417949.

Final configuration (`bench/final/common.py`, identical to `mpscatlab.pipeline.train()` defaults and to
the code path `pipeline.pixel_integrate` + `pipeline.features`): 7 polymers with per-particle index
offsets from their bands, water 20 C, 405/450/520/650 nm, 0-180 deg simulated at 0.04 deg, 0.2 deg
pixels, 2 % independent noise per pixel, PCA 100, k = 10, 5 % false-flag rate, alpha = 0.1.
Training 300 log-spaced sizes plus 200 log-uniform sizes in 0.1-1 um, calibration 100 and test 100
log-uniform sizes per polymer (0.1-100 um,
CV 1-5 %), generated independently.

| Study | Content | Deviation from the final configuration (reason) |
|---|---|---|
| S1 | headline: 5 seeds, bootstrap CIs, per decade, confusion matrix, ECE, selective prediction, timing | none |
| S1k | the same with the absorption-aware library (k 1e-6 to 3e-4) | training/calibration library |
| S2 | independent Mie code; other index source (PS Sultanova, PMMA Tomson); log-normal CV 5-10 %; 513.3 nm instead of 520 nm; sizes outside 0.1-100 um; index offsets beyond the band; water 5/30 C, seawater; remedies (declared medium, distribution-robust library) | test sets by design |
| S3 | angular window theta_min 0-10 deg x theta_max 90/180 deg | angular window (studied variable) |
| S4 | noise 0.5-10 % (matched and 2 % model); camera model (16/12 bit, HDR, saturation, background, offset), default and detector-aware models | noise model (studied variable) |
| S5 | ablation: regressor, classifier, PCA, k, noisy copies (2 seeds) | studied variable |
| S6 | pixel size 0.04-0.48 deg | studied variable |
| S7 | absorption k up to 1e-2, biofilm shell 50/300 nm; k = 0 vs absorption-aware library | test sets by design |
| S9 | spheroids, Chebyshev, cylinders: flag, size error, flag vs size, shape diagnostic, chi-square flag | 0.5 deg library grid and 5 polymers (T-matrix libraries; no PE/PP libraries) |
| S10 | material-free n(lambda) (Cauchy library, conformal intervals) | Cauchy training library (no material list by design) |
| S11 | default library vs the same without the 200 submicron sizes (3 seeds) | studied variable |
| S11a | Cramer-Rao bounds and separability of polymers and index groups | no ML |
| S12 | ensemble size distributions and mixtures (`bench/b17_ensemble.py`) | no ML; PS/PMMA kernels |
| S13 | classical Mie fit vs ML vs hybrid on identical features | 10 particles per polymer by default (fit cost); 100 on a workstation |
| S14 | timing | run last on an idle machine |

