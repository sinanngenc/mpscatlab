"""Command-line interface: mpscatlab simulate | train | invert | tau | gui."""
from __future__ import annotations

import argparse
import sys
import warnings

import numpy as np

from . import forward, library, materials

__all__ = ["main"]


def _angles(a):
    return np.linspace(0.0, a.theta_max, int(round(a.theta_max / a.step)) + 1)


def _write_csv(path, angles, cols, names):
    arr = np.column_stack([angles] + list(cols))
    header = "angle_deg," + ",".join(names)
    if path in (None, "-"):
        np.savetxt(sys.stdout, arr, delimiter=",", header=header, comments="", fmt="%.8g")
    else:
        np.savetxt(path, arr, delimiter=",", header=header, comments="", fmt="%.8g")


def cmd_simulate(a):
    """Write a forward Mie profile to CSV."""
    th = _angles(a)
    med = materials.medium(a.medium)
    mat = materials.get(a.material) if a.cauchy is None else materials.cauchy("user", *a.cauchy)
    lams = np.array(a.wavelengths, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.OutOfRangeWarning)
        n_p, n_m = mat.n(lams), med.n(lams)
    cols = [forward.angular_profile(a.diameter, n_p[i], n_m[i], lam, th, cv=a.cv) for i, lam in enumerate(lams)]
    _write_csv(a.out, th, cols, [f"I_{l:g}nm" for l in lams])


def cmd_train(a):
    """Train and save a model (pipeline.train; final configuration by default)."""
    from . import pipeline
    m = pipeline.train(materials_list=tuple(a.materials), medium=a.medium, wavelengths_nm=tuple(a.wavelengths),
                       theta_max_deg=a.theta_max, step_deg=a.step, pixel_deg=a.pixel, noise=a.noise,
                       d_range_um=(a.dmin, a.dmax), n_train=a.n_train, n_cal=a.n_cal, n_submicron=a.n_submicron, index_band=not a.no_band,
                       k_range=tuple(a.k_range) if a.k_range else None, seed=a.seed,
                       detector=(dict(offset_range_deg=a.detector[0], background_range=a.detector[1]) if a.detector else None),
                       progress=(lambda f: print(f"\r{100 * f:5.1f} %", end="", file=sys.stderr)) if not a.quiet else None)
    m.save(a.out)
    print(f"\nwrote {a.out}: {len(m.materials)} polymers, {len(m.pixel_angles_deg)} pixels x {len(m.wavelengths_nm)} wavelengths",
          file=sys.stderr)


def cmd_invert(a):
    """Invert measured CSV profiles (columns angle_deg, I_<lambda>nm ...) with a saved model."""
    from . import pipeline
    m = pipeline.Model.load(a.model)
    arr = np.loadtxt(a.profile, delimiter=",", skiprows=1, ndmin=2)
    th, I = arr[:, 0], arr[:, 1:].T
    if I.shape[0] != len(m.wavelengths_nm):
        sys.exit(f"profile has {I.shape[0]} wavelength columns, model has {len(m.wavelengths_nm)}")
    p = m.predict(th, I)
    print(f"diameter_um,{p.diameter_um[0]:.4g}")
    print(f"interval_90_um,{p.d_low[0]:.4g},{p.d_high[0]:.4g}")
    print(f"polymer,{p.material[0]},{p.material_prob[0].max():.3f}")
    print(f"polymer_set_90,{' '.join(p.polymer_set[0])}")
    print(f"index_group,{p.index_group[0]}")
    print(f"index_group_set_90,{' '.join(p.group_set[0])}")
    print(f"mismatch_score,{p.mismatch_score[0]:.3f}")
    print(f"at_size_edge,{bool(p.at_size_edge[0])}")
    print(f"flagged,{bool(p.flagged[0])}")


def cmd_tau(a):
    """Single-scattering check: optical depth of a suspension."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", materials.OutOfRangeWarning)
        n_p = materials.get(a.material).n(np.array([a.wavelength]))[0]
        n_m = materials.medium(a.medium).n(np.array([a.wavelength]))[0]
    ok, tau = forward.single_scattering_check(a.diameter, n_p, n_m, a.wavelength, a.concentration, a.path)
    print(f"optical_depth,{tau:.4g}")
    print(f"single_scattering_ok,{ok}")


def cmd_gui(a):
    """Start the PyQt5 interface."""
    from .gui import main as gui_main
    gui_main()


def build_parser():
    """Argument parser of the mpscatlab command."""
    p = argparse.ArgumentParser(prog="mpscatlab", description="Angular light scattering engine for microplastics.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def grid(s):
        s.add_argument("--theta-max", type=float, default=180.0, help="largest angle, deg (grid always starts at 0)")
        s.add_argument("--step", type=float, default=0.04, help="angle step, deg")
        s.add_argument("--wavelengths", type=float, nargs="+", default=list(library.DEFAULT_WAVELENGTHS))
        s.add_argument("--medium", default="water", help="water, air, seawater or seawater:S,T (Quan-Fry)")

    s = sub.add_parser("simulate", help="forward Mie profile to CSV")
    s.add_argument("--diameter", type=float, required=True, help="um")
    s.add_argument("--material", default="PS")
    s.add_argument("--cauchy", type=float, nargs=2, metavar=("A", "B"), help="user Cauchy n = A + B/lambda_um^2")
    s.add_argument("--cv", type=float, default=0.0, help="Gaussian size CV")
    s.add_argument("--out", default="-")
    grid(s); s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("train", help="train and save a model (defaults: final configuration of the paper)")
    s.add_argument("--materials", nargs="+", default=["PC", "PE", "PET", "PMMA", "PP", "PS", "PVC"])
    s.add_argument("--dmin", type=float, default=0.1); s.add_argument("--dmax", type=float, default=100.0)
    s.add_argument("--n-train", type=int, default=300, help="log-spaced training sizes per polymer")
    s.add_argument("--n-cal", type=int, default=100, help="random calibration sizes per polymer")
    s.add_argument("--n-submicron", type=int, default=200, help="extra training sizes per polymer in d_min-1 um")
    s.add_argument("--pixel", type=float, default=0.2, help="detector pixel, deg (multiple of --step)")
    s.add_argument("--noise", type=float, default=0.02, help="relative noise per pixel in training")
    s.add_argument("--no-band", action="store_true", help="nominal indices only (no index bands)")
    s.add_argument("--k-range", type=float, nargs=2, metavar=("KMIN", "KMAX"), help="absorption-aware training, e.g. 1e-6 3e-4")
    s.add_argument("--detector", type=float, nargs=2, metavar=("OFFSET_DEG", "BACKGROUND"),
                   help="detector-aware training (16-bit camera, HDR x1/16/256) with angle offsets U(-OFFSET, OFFSET) "
                        "and stray light U(0, BACKGROUND) of full well, e.g. 0.25 1e-3")
    s.add_argument("--seed", type=int, default=0); s.add_argument("--quiet", action="store_true")
    s.add_argument("--out", required=True)
    grid(s); s.set_defaults(func=cmd_train)

    s = sub.add_parser("invert", help="size, polymer, index group, intervals, sets and flags for a measured profile")
    s.add_argument("--model", required=True); s.add_argument("--profile", required=True)
    s.set_defaults(func=cmd_invert)

    s = sub.add_parser("tau", help="optical depth (single-scattering check) of a suspension")
    s.add_argument("--diameter", type=float, required=True, help="um"); s.add_argument("--material", default="PS")
    s.add_argument("--wavelength", type=float, default=520.0, help="nm"); s.add_argument("--medium", default="water")
    s.add_argument("--concentration", type=float, required=True, help="particles per mL")
    s.add_argument("--path", type=float, required=True, help="optical path, mm")
    s.set_defaults(func=cmd_tau)

    s = sub.add_parser("gui", help="start the graphical interface"); s.set_defaults(func=cmd_gui)
    return p


def main(argv=None):
    """Entry point of the mpscatlab command."""
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
