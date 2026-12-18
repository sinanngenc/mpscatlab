"""Figures of the CPC paper, from bench/results/final (run bench/run_all.py first). Output: PDF files."""
import json, os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

warnings.simplefilter("ignore")
R = "bench/results/final"; OUT = sys.argv[1] if len(sys.argv) > 1 else "paper_figs"
os.makedirs(OUT, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.4, "legend.frameon": False, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
J = lambda n: json.load(open(f"{R}/{n}.json"))
W1, W2 = 3.4, 7.0                                   # single / double column width, inch
lab = lambda ax, s: ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)


# ---------------------------------------------------------------- Fig. 1 architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(W2, 3.0)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 42)
    def box(x, y, w, h, title, body, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=col, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=6.3, color=INK2, linespacing=1.25)
    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=1, shrinkB=1))
    box(1, 23, 21, 17, "materials", "dispersive indices\nindex bands, groups\nwater, seawater, air\nuser materials", C[0])
    box(26, 23, 21, 17, "forward, coated", "Lorenz-Mie profiles\nsize distributions\ncore-shell spheres\noptical depth", C[0])
    box(26, 2, 21, 17, "spheroid", "T-matrix libraries:\nspheroids, Chebyshev,\ncylinders (random\norientation)", C[2])
    box(51, 23, 21, 17, "library, pipeline", "training/calibration sets\npixel integration\nnoise, camera model\nsave / load", C[1])
    box(76, 23, 23, 17, "inverse", "size, polymer, index group\nconformal interval and sets\nmismatch flag\nshape diagnostic, n(\u03bb)", C[6])
    box(51, 2, 21, 17, "ensemble, fit", "size distribution (NNLS)\nknown components\nclassical Mie fit\nhybrid policy", C[3])
    box(76, 2, 23, 17, "interfaces", "Python API\ncommand line\nGUI (PyQt5)\nbenchmarks: run_all", C[5])
    arrow(22.5, 31.5, 25.5, 31.5); arrow(47.5, 31.5, 50.5, 31.5); arrow(72.5, 31.5, 75.5, 31.5)
    arrow(36.5, 22.5, 36.5, 19.5); arrow(47.5, 10.5, 50.5, 10.5); arrow(72.5, 10.5, 75.5, 10.5)
    arrow(47.5, 25, 50.5, 17); arrow(87.5, 22.5, 87.5, 19.5)
    save(fig, "fig1_architecture.pdf")


# ---------------------------------------------------------------- Fig. 2 forward model and verification
def fig_forward():
    from mpscatlab import forward as F, materials as M, coated
    from bench.b2_data import bhmie_profile
    th = F.DEFAULT_ANGLES; lam = np.array([405., 450., 520., 650.]); w = M.get("water").n(lam); n = M.get("PS").n(lam)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4))
    ax = axs[0]
    for j, l in enumerate(lam):
        ax.semilogy(th, F.angular_profile(5.0, n[j], w[j], l, th, cv=0.02), color=C[j], lw=0.9, label=f"{l:.0f} nm")
    ax.set_xlabel("scattering angle (deg)"); ax.set_ylabel(r"intensity ($\mu$m$^2$ sr$^{-1}$)"); ax.set_xlim(0, 180)
    ax.legend(loc="upper right", ncol=2); lab(ax, "(a)")
    ax = axs[1]
    for k, d in enumerate((0.3, 3.0, 30.0)):
        a = F.angular_profile(d, n[2], w[2], 520., th, cv=0.02); b = bhmie_profile(d, 0.02, n[2], w[2], 520.)
        ax.semilogy(th, np.abs(a / b - 1) + 1e-17, color=C[k], lw=0.8, label=f"Mie vs independent code, {d:g} $\\mu$m")
    mu = np.cos(np.radians(th)); r = []
    try:
        from scattnlay import scattnlay
        xc, xo = 2 * np.pi * 5 * 1.335 / 0.52 / 2, 2 * np.pi * 5.3 * 1.335 / 0.52 / 2
        A, B = coated.coefficients(xc, xo, 1.59 / 1.335, 1.38 / 1.335); S1, S2 = coated.amplitudes(A, B, mu)
        q = scattnlay(np.array([xc, xo]), np.array([1.59 / 1.335, 1.38 / 1.335]), theta=np.radians(th))
        ax.semilogy(th, np.abs((abs(S1) ** 2 + abs(S2) ** 2) / (abs(q[-2]) ** 2 + abs(q[-1]) ** 2) - 1) + 1e-17, color=C[3], lw=0.8,
                    label="core-shell vs scattnlay, 10 $\\mu$m")
    except ImportError:
        pass
    ax.set_ylim(1e-16, 1e-2); ax.set_xlim(0, 180); ax.set_xlabel("scattering angle (deg)"); ax.set_ylabel("relative deviation")
    ax.legend(loc="upper left", fontsize=6.3); lab(ax, "(b)")
    fig.tight_layout(); save(fig, "fig2_forward_verification.pdf")


# ---------------------------------------------------------------- Fig. 3 single-particle performance
def fig_performance():
    z = np.load(f"{R}/F_seed0_predictions.npz", allow_pickle=True); d, dp, lo, hi = z["d"], z["dp"], z["lo"], z["hi"]
    s1 = J("S1_headline"); crb = J("S11a_crb")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
    ax = axs[0]; o = np.argsort(d)
    eb = np.geomspace(0.1, 100, 13); em = np.sqrt(eb[1:] * eb[:-1])
    hw = [np.median(100 * (hi / dp - 1)[(d >= a) & (d < b)]) for a, b in zip(eb[:-1], eb[1:])]
    ax.fill_between(em, -np.array(hw), hw, color=C[0], alpha=0.18, lw=0, label="median 90 % interval half-width")
    ax.scatter(d, 100 * (dp / d - 1), s=3, color=C[0], lw=0, label="estimate")
    ax.set_xscale("log"); ax.set_ylim(-14, 7); ax.set_yticks([-5, 0, 5]); ax.set_xlabel(r"true diameter ($\mu$m)"); ax.set_ylabel("size error (%)"); ax.legend(loc="lower center", fontsize=5.5, ncol=1, framealpha=0.95, markerscale=2, handlelength=1.2)
    lab(ax, "(a)")
    ax = axs[1]; edges = np.geomspace(0.1, 100, 7); mid = np.sqrt(edges[1:] * edges[:-1])
    acc = [np.mean(z["grp"][(d >= a) & (d < b)] == z["true_grp"][(d >= a) & (d < b)]) for a, b in zip(edges[:-1], edges[1:])]
    cov = [np.mean(((d >= lo) & (d <= hi))[(d >= a) & (d < b)]) for a, b in zip(edges[:-1], edges[1:])]
    ax.plot(mid, 100 * np.array(acc), "o-", color=C[6], ms=3, label="index group correct")
    ax.plot(mid, 100 * np.array(cov), "s-", color=C[0], ms=3, label="interval covers truth")
    ax.axhline(90, color=INK2, lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_ylim(55, 101)
    ax.set_xlabel(r"true diameter ($\mu$m)"); ax.set_ylabel("rate (%)"); ax.legend(loc="lower right", fontsize=6); lab(ax, "(b)")
    ax = axs[2]; gs = crb["group_separation"]; ds = np.array([float(k) for k in gs])
    for k, pair in enumerate(sorted(next(iter(gs.values())))):
        ax.semilogy(ds, [gs[str(x) if str(x) in gs else f"{x:g}"][pair] for x in ds], "o-", ms=3, color=C[k], label=pair.replace(" (aromatic)", ""))
    ax.axhline(3, color=INK2, lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_xlabel(r"diameter ($\mu$m)"); ax.set_ylabel(r"group separation ($\sigma$)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.27), fontsize=6); lab(ax, "(c)")
    fig.tight_layout(); save(fig, "fig3_performance.pdf")


# ---------------------------------------------------------------- Fig. 4 calibration of the uncertainty
def fig_calibration():
    s1 = J("S1_headline"); bp = s1["by_polymer"]; P = list(bp)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
    ax = axs[0]; x = np.arange(len(P)); wd = 0.26
    for k, (key, name) in enumerate((("coverage", "size interval"), ("polymer_set_cov", "polymer set"), ("group_set_cov", "index-group set"))):
        ax.bar(x + (k - 1) * wd, [100 * bp[p][key] for p in P], wd * 0.9, color=C[[0, 1, 6][k]], label=name)
    ax.axhline(90, color=INK, lw=0.8, ls=":"); ax.set_xticks(x); ax.set_xticklabels(P); ax.set_ylim(70, 102); ax.set_ylabel("coverage (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6); ax.grid(axis="x", visible=False); lab(ax, "(a)")
    ax = axs[1]; sel = s1["selective"]; ret = [100 * c["retained"] for c in sel]
    ax.plot(ret, [100 * c["median_err"] for c in sel], "o-", color=C[0], ms=3, label="median size error")
    ax.plot(ret, [100 * c["p90_err"] for c in sel], "s-", color=C[1], ms=3, label="90th percentile")
    ax.set_xlabel("particles retained (%)"); ax.set_ylabel("size error (%)"); ax.invert_xaxis(); ax.set_ylim(0, 1.8); ax.legend(loc="upper right")
    lab(ax, "(b)")
    fig.tight_layout(); save(fig, "fig4_calibration.pdf")


# ---------------------------------------------------------------- Fig. 5 robustness and angular window
def fig_robustness():
    s2 = J("S2_ood"); s3 = J("S3_angles")
    rows = [("nominal", s2["nominal"]), ("independent Mie code", s2["bhmie"]), ("other index source", s2["index_source"]),
            ("520 nm read as 513.3 nm", s2["lambda"]), ("log-normal, CV 5-10 %", s2["lognormal"]),
            ("→ distribution-robust library", s2["remedies"]["lognormal_with_distribution_robust_library"]),
            ("water 5 \u00b0C", s2["water_5C"]), ("water 30 \u00b0C", s2["water_30C"]), ("seawater, undeclared", s2["seawater_S35_15C"]),
            ("→ medium declared", s2["remedies"]["seawater_with_declared_medium"])]
    off = s2["index_offset_beyond_band"]
    rows += [(f"index {float(k):+.2f} beyond band", off[k]) for k in sorted(off, key=float)]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axs[0]; y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.2, [100 * r["coverage"] for _, r in rows], 0.38, color=C[0], label="interval coverage")
    ax.barh(y - 0.2, [100 * r["flag"] for _, r in rows], 0.38, color=C[1], label="flagged")
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows], fontsize=6.3); ax.axvline(90, color=INK, lw=0.8, ls=":")
    ax.set_xlim(0, 100); ax.set_xlabel("rate (%)"); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6); ax.grid(axis="y", visible=False); lab(ax, "(a)")
    ax = axs[1]; tmins = ["0", "0.5", "1", "2", "5", "10"]; tm = ["90", "180"]
    M_ = np.array([[100 * s3[f"{a}-{b}"]["10-100"]["median_err"] for a in tmins] for b in tm])
    im = ax.imshow(M_, cmap="Blues", aspect="auto", vmin=0, vmax=M_.max() * 1.1)
    for i in range(2):
        for j in range(len(tmins)):
            ax.text(j, i, f"{M_[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="white" if M_[i, j] > M_.max() * 0.6 else INK)
    ax.set_xticks(range(len(tmins))); ax.set_xticklabels(tmins); ax.set_yticks([0, 1]); ax.set_yticklabels([f"{b}\u00b0" for b in tm])
    ax.set_xlabel(r"$\theta_{\min}$ (deg)"); ax.set_ylabel(r"$\theta_{\max}$"); ax.grid(False)
    ax.set_title(r"median size error (%), 10-100 $\mu$m", fontsize=7); lab(ax, "(b)")
    fig.tight_layout(); save(fig, "fig5_robustness.pdf")


# ---------------------------------------------------------------- Fig. 6 non-spherical particles
def fig_shapes():
    s9 = J("S9_shapes"); sd = s9["size_dependence"]
    names = {"spheroid|k|=1": "spheroid, AR 1.12", "spheroid|k|>=2": "spheroids, AR \u2265 1.25", "T8a": "Chebyshev T8, \u03b5 0.02",
             "T6a": "Chebyshev T6, \u03b5 0.04", "T4a": "Chebyshev T4, \u03b5 0.05", "C100": "cylinder, L/D 1.0"}
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.9})
    ax = axs[0]
    for k, (key, nm) in enumerate(names.items()):
        if key not in sd:
            continue
        bins = list(sd[key]); x = [np.sqrt(float(b.split("-")[0]) * float(b.split("-")[1])) for b in bins]
        ax.plot(x, [100 * sd[key][b]["flag"] for b in bins], "o-", ms=3, color=C[k], label=nm)
    ax.set_xscale("log"); ax.set_xticks([2, 3, 4]); ax.set_xticklabels(["2", "3", "4"]); ax.set_ylim(-3, 103)
    ax.set_xlabel(r"equal-volume diameter ($\mu$m)"); ax.set_ylabel("flagged (%)")
    ax.legend(fontsize=5.6, loc="upper left", bbox_to_anchor=(1.0, 1.0)); lab(ax, "(a)")
    ax = axs[1]; sh = s9["shapes"]; sp = s9["spheroids"]
    items = [(f"spheroid |k|={k}", sp[str(k)]) for k in range(1, 7)] + [(k, v) for k, v in sh.items()]
    fl = [100 * v["flag"] for _, v in items]; er = [100 * v["median_size_err"] for _, v in items]
    ax.scatter(er, fl, s=14, color=C[0], lw=0)
    for (n, _), xx, yy in zip(items, er, fl):
        if yy < 90:
            ax.annotate(n.replace("spheroid ", "sph. "), (xx, yy), fontsize=5.5, color=INK2, xytext=(3, 3 if "k" in n else -7), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("median size error if treated as sphere (%)"); ax.set_ylabel("flagged (%)"); ax.set_ylim(-3, 103)
    lab(ax, "(b)")
    save(fig, "fig6_shapes.pdf")


# ---------------------------------------------------------------- Fig. 7 measured data
def fig_measured():
    z = np.load(f"{R}/R1_water_droplets.npz"); r1 = J("R1_water_droplets")
    th, Y, Er, Mf, ref, d, n = z["th"], z["Y"], z["Er"], z["Mfit"], z["ref"], z["d"], z["n"]
    L = [488, 520, 647]; fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    for k, l in enumerate(L):
        f = 3.0 ** (-k)
        ax.errorbar(th, Y[k] * f, yerr=Er[k] * f, fmt="o", ms=2.2, color=C[k], elinewidth=0.6, label=f"measured, {l} nm" + ("" if k == 0 else f" (\u00d7{f:.2g})"))
        ax.plot(th, Mf[k] * f, color=C[k], lw=1.0)
        ax.plot(th, ref[k] * f, color=INK2, lw=0.7, ls="--", label="providers' Lorenz-Mie fit" if k == 0 else None)
    ax.set_yscale("log"); ax.set_xlim(0, 180); ax.set_xlabel("scattering angle (deg)"); ax.set_ylabel(r"$F_{11}(\theta)/F_{11}(30^\circ)$")
    ax.legend(fontsize=5.8, loc="upper right"); lab(ax, "(a)")
    ax = axs[1]
    for k, l in enumerate(L):
        ax.plot(th, (Y[k] - Mf[k]) / Er[k], "o-", ms=2.0, lw=0.7, color=C[k], label=f"{l} nm")
    for k in range(3):
        ax.plot(th, (Y[k] - ref[k]) / Er[k], ls="--", lw=0.6, color=INK2, label="providers' fit" if k == 0 else None)
    ax.axhline(0, color=INK, lw=0.6); ax.set_xlim(0, 180); ax.set_ylim(-8, 8)
    ax.set_xlabel("scattering angle (deg)"); ax.set_ylabel(r"normalized residual ($\sigma$)")
    c1 = r1["retrieved"]["chi2_per_point_F11"]; c0 = r1["reference_providers_fit"]["chi2_per_point_F11"]
    ax.text(0.03, 0.97, f"$\\chi^2$/point: {c1:.2f} (this engine), {c0:.2f} (providers' fit)", transform=ax.transAxes, va="top", fontsize=6.0, color=INK)
    ax.legend(fontsize=5.8, loc="lower right", ncol=2); lab(ax, "(b)")
    fig.tight_layout(); save(fig, "fig7_measured_water_droplets.pdf")


if __name__ == "__main__":
    for f in (fig_architecture, fig_forward, fig_performance, fig_calibration, fig_robustness, fig_shapes, fig_measured):
        f()
