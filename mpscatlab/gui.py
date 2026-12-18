"""MPScatLab graphical user interface (PyQt5 + Matplotlib).

Run:  python -m mpscatlab.gui
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtCore import QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QScrollArea, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
                             QMessageBox, QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                             QTabWidget, QTextEdit, QVBoxLayout, QWidget)

from . import ensemble, forward, inverse, library, materials, pipeline, spheroid

warnings.simplefilter("ignore", materials.OutOfRangeWarning)
WAVELENGTHS = (405.0, 450.0, 520.0, 650.0)
COLORS = {405.0: "#6a3d9a", 450.0: "#1f78b4", 520.0: "#33a02c", 650.0: "#e31a1c"}


def spin(lo, hi, val, step, dec=3, suffix=""):
    s = QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setSingleStep(step); s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


# ------------------------------------------------------------- shared settings
class Settings(QGroupBox):
    """Medium, angular window and user material, shared by all tabs."""

    PRESETS = {"0-180 deg": (180.0, 0.04), "0-90 deg": (90.0, 0.04), "Custom": None}

    def __init__(self, state):
        super().__init__("Optical setup (all tabs)"); self.state = state
        self.medium = QComboBox(); self.medium.addItems(materials.MEDIA)
        self.preset = QComboBox(); self.preset.addItems(self.PRESETS)
        self.tmax = spin(1, 180, 180, 1, 2, " deg")
        self.step = spin(0.005, 5, 0.05, 0.01, 3, " deg")
        self.preset.currentTextChanged.connect(self.apply_preset)
        self.ua, self.ub, self.uk = spin(1.0, 3.0, 1.50, 0.01, 4), spin(0, 0.1, 0.005, 0.001, 5, " um^2"), spin(0, 1, 0, 1e-4, 5)
        lay = QVBoxLayout(self)

        def row(*pairs):
            # each label sits directly left of its field; pairs are separated by a wider gap
            h = QHBoxLayout()
            for i, (text, w) in enumerate(pairs):
                if i:
                    h.addSpacing(24)
                if text:
                    h.addWidget(QLabel(text)); h.addSpacing(4)
                h.addWidget(w)
            h.addStretch(1)
            lay.addLayout(h)

        row(("Medium", self.medium), ("Angles", self.preset), ("0 to", self.tmax), ("step", self.step))
        row(("User material  n = A + B/\u03bb\u00b2 + ik:   A", self.ua), ("B", self.ub), ("k", self.uk))
        self.apply_preset(self.preset.currentText())

    def apply_preset(self, name):
        p = self.PRESETS[name]
        custom = p is None
        for w in (self.tmax, self.step):
            w.setEnabled(custom)
        if p:
            self.tmax.setValue(p[0]); self.step.setValue(p[1])

    def angles(self):
        b, s = self.tmax.value(), self.step.value()
        return np.linspace(0.0, b, int(round(b / s)) + 1)

    def material(self, name):
        if name == "user":
            return materials.cauchy("user", self.ua.value(), self.ub.value(), self.uk.value())
        return materials.get(name)

    def n_medium(self, lams):
        return materials.medium(self.medium.currentText()).n(np.asarray(lams, float))


def particle_names():
    return materials.particles() + ["user"]


class Plot(QWidget):
    """Angular profiles: Cartesian (log intensity) or polar (log radius, beam along +x)."""

    def __init__(self):
        super().__init__()
        self.fig = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig); self.canvas.setMinimumSize(320, 320)
        self.canvas.mpl_connect("resize_event", lambda e: self.mode.currentText() == "Polar" and self.redraw())
        self.mode = QComboBox(); self.mode.addItems(["Cartesian", "Polar"])
        self.mirror = QCheckBox("Mirror (-theta)"); self.mirror.setChecked(True)
        self.mirror.setToolTip("Unpolarized scattering from spheres and randomly oriented particles is symmetric about the beam axis")
        self.decades = QSpinBox(); self.decades.setRange(1, 12); self.decades.setValue(4); self.decades.setSuffix(" decades")
        self.decades.setToolTip("Dynamic range of the polar radius: the center is max intensity x 10^-decades")
        for w in (self.mode, self.mirror, self.decades):
            (w.currentIndexChanged if isinstance(w, QComboBox) else
             w.stateChanged if isinstance(w, QCheckBox) else w.valueChanged).connect(self.redraw)
        tb = NavigationToolbar2QT(self.canvas, self); tb.setIconSize(QSize(18, 18))   # compact matplotlib toolbar
        bar = QHBoxLayout(); bar.addWidget(tb); bar.addStretch()
        bar.addWidget(QLabel("View")); bar.addWidget(self.mode); bar.addWidget(self.mirror); bar.addWidget(self.decades)
        lay = QVBoxLayout(self); lay.addLayout(bar); lay.addWidget(self.canvas)
        self.last = None
        self.redraw()

    def profiles(self, angles, curves, title):
        self.last = (np.asarray(angles, float), curves, title)
        self.redraw()

    def redraw(self, *_):
        polar = self.mode.currentText() == "Polar"
        self.mirror.setEnabled(polar); self.decades.setEnabled(polar)
        self.fig.clear()
        ax = self.fig.add_subplot(111, projection="polar" if polar else None)
        if self.last is None:
            self.canvas.draw_idle(); return
        th, curves, title = self.last
        if not polar:
            for label, lam, y in curves:
                ax.semilogy(th, y, "-", color=COLORS.get(lam, "k"), label=label, lw=1.1)
            ax.set_xlabel("Scattering angle (deg)"); ax.set_ylabel("Normalized intensity")
            ax.grid(alpha=0.3, which="both")
        else:
            dec = self.decades.value()
            top = max(np.max(y) for _, _, y in curves)
            for label, lam, y in curves:
                r = np.clip(np.log10(np.clip(y, 1e-300, None) / top), -dec, 0) + dec
                ax.plot(np.radians(th), r, "-", color=COLORS.get(lam, "k"), label=label, lw=1.0)
                if self.mirror.isChecked():
                    ax.plot(-np.radians(th), r, "-", color=COLORS.get(lam, "k"), lw=1.0)
            ax.set_theta_zero_location("E")            # forward direction (0 deg) to the right, beam along +x
            # angular window (pixel centres stop half a pixel short of it, e.g. 179.9 for a 0-180 deg window)
            tmax = min(180.0, float(np.ceil(th.max() - 1e-6)))
            ax.set_thetamin(-tmax if self.mirror.isChecked() else 0); ax.set_thetamax(tmax)
            ax.set_rlim(0, dec)
            ticks = list(range(0, dec + 1, max(1, dec // 4)))
            ax.set_rticks(ticks); ax.set_yticklabels([f"1e{t - dec}" if t < dec else "1" for t in ticks], fontsize=7)
            ax.set_rlabel_position(min(tmax, 180) * 0.5)
            step = 30 if tmax <= 90 else 45
            tk = np.arange(-tmax if self.mirror.isChecked() else 0, tmax + 1e-9, step)
            ax.set_xticks(np.radians(tk)); ax.set_xticklabels([f"{abs(t):g}\u00b0" for t in tk], fontsize=8)
            if tmax >= 179.9:   # incident beam enters from 180 deg toward the particle at the center
                ax.annotate("", xy=(np.pi, 0), xytext=(np.pi, dec * 0.98),
                            arrowprops=dict(arrowstyle="->", color="0.45", lw=0.9))
                ax.text(np.pi, dec * 0.62, "incident", fontsize=7, color="0.4", ha="center", va="bottom")
            ax.grid(alpha=0.35)
        ax.set_title(title, fontsize=10)
        if curves:
            if polar:
                w_in, h_in = self.fig.get_size_inches()   # free corner: below the circle when tall, beside the title when wide
                self.fig.legend(*ax.get_legend_handles_labels(), fontsize=8, frameon=False,
                                loc="lower left" if h_in > 1.15 * w_in else "upper left")
            else:
                ax.legend(fontsize=8)
        self.canvas.draw_idle()


class Worker(QThread):
    done = pyqtSignal(object); failed = pyqtSignal(str); progress = pyqtSignal(int)

    def __init__(self, fn):
        super().__init__(); self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception as e:  # shown to the user
            self.failed.emit(f"{type(e).__name__}: {e}")


def spheroid_profiles(state, mat, d, k, angles):
    """Nearest library entry, interpolated onto the requested angles (must lie inside the library grid)."""
    lib = state.get("spheroids")
    if lib is None:
        raise ValueError("Shape index k != 0 needs a T-matrix spheroid library. In the Materials tab, load the folder testrun/input_tmatrix_subset (PS, 2.0-4.5 um, k = 0 and 3) or the full library from doi:10.5281/zenodo.24417949.")
    if angles.min() < lib.angles_deg.min() - 1e-9 or angles.max() > lib.angles_deg.max() + 1e-9:
        raise ValueError(f"The loaded spheroid library covers {lib.angles_deg.min():g}-{lib.angles_deg.max():g} deg, "
                         f"not the selected 0-{angles.max():g} deg. A library computed from 0 deg is needed.")
    m = (lib.material == mat) & (lib.k == k)
    if not m.any():
        raise ValueError(f"No {mat} entries with k = {k} in the spheroid library.")
    i = np.where(m)[0][np.argmin(abs(lib.d_um[m] - d))]
    Z = np.array([np.exp(np.interp(angles, lib.angles_deg, np.log(lib.Z11[i, lib.wavelengths_nm.index(l)])))
                  for l in WAVELENGTHS])
    return Z, lib.d_um[i], lib.eps[i]


# ---------------------------------------------------------------- forward tab
class ForwardTab(QWidget):
    def __init__(self, state, settings):
        super().__init__(); self.state, self.s = state, settings
        self.mat = QComboBox(); self.mat.addItems(particle_names()); self.mat.setCurrentText("PS")
        self.d = spin(0.05, 1000, 4.0, 0.1, suffix=" um"); self.cv = spin(0, 0.3, 0.02, 0.005)
        self.k = QSpinBox(); self.k.setRange(-9, 9)
        self.k.setToolTip("Spheroid shape index k, aspect ratio 2^(k/6); k != 0 reads the spheroid library")
        self.lam = {lam: QCheckBox(f"{lam:.0f}") for lam in WAVELENGTHS}
        for c in self.lam.values():
            c.setChecked(True)
        run = QPushButton("Compute"); run.clicked.connect(self.compute)
        exp = QPushButton("Export CSV"); exp.clicked.connect(self.export)
        form = QFormLayout()
        form.addRow("Material", self.mat); form.addRow("Diameter (vol.-eq.)", self.d)
        form.addRow("Size CV", self.cv); form.addRow("Shape index k", self.k)
        wl = QGridLayout()
        for i, c in enumerate(self.lam.values()):
            wl.addWidget(c, i // 2, i % 2)
        form.addRow("Wavelengths (nm)", wl)
        self.info = QLabel(); self.info.setWordWrap(True)
        left = QVBoxLayout(); box = QGroupBox("Particle"); box.setLayout(form)
        left.addWidget(box); left.addWidget(run); left.addWidget(exp); left.addWidget(self.info); left.addStretch()
        self.plot = Plot()
        lay = QHBoxLayout(self); w = QWidget(); w.setLayout(left); w.setFixedWidth(380)
        lay.addWidget(w); lay.addWidget(self.plot)
        self.last = None
        # recompute automatically (debounced) whenever a particle or optical-setup input changes
        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(250)
        self.timer.timeout.connect(lambda: self.compute(auto=True))
        for w in (self.mat, self.s.medium, self.s.preset):
            w.currentIndexChanged.connect(self.timer.start)
        for w in (self.d, self.cv, self.k, self.s.tmax, self.s.step, self.s.ua, self.s.ub, self.s.uk):
            w.valueChanged.connect(self.timer.start)
        for c in self.lam.values():
            c.stateChanged.connect(self.timer.start)
        self.timer.start()

    def compute(self, auto=False):
        lams = [l for l, c in self.lam.items() if c.isChecked()]
        if not lams:
            self.plot.last = None; self.plot.redraw(); self.info.setText("Select at least one wavelength.")
            return
        name, d, k = self.mat.currentText(), self.d.value(), self.k.value()
        th = self.s.angles(); w = self.s.n_medium(lams); n = self.s.material(name).n(np.array(lams))
        note = ""
        if k == 0:
            ok = forward.check_sampling(th, d * (1 + 3 * self.cv.value()), min(lams), w[0])
            data = {l: forward.angular_profile(d, n[j], w[j], l, th, cv=self.cv.value()) for j, l in enumerate(lams)}
            src = "Lorenz-Mie"
            if not ok:
                note = (f"\nWarning: step too coarse for d = {d} um, rings alias. Needed "
                        f"<= {forward.recommended_step_deg(d, min(lams), w[0]):.3f} deg.")
        else:
            try:
                Z, dn, eps = spheroid_profiles(self.state, name, d, k, th)
            except ValueError as e:
                if auto:   # no pop-up while the user is still editing inputs
                    self.info.setText(str(e))
                else:
                    QMessageBox.information(self, "Spheroid library", str(e))
                return
            data = {l: Z[WAVELENGTHS.index(l)] for l in lams}
            src = f"T-matrix library, nearest d = {dn:.2f} um, AR = {eps:.2f}"
            note = "\nSize CV not applied to library entries."
        self.last = (th, data)
        self.plot.profiles(th, [(f"{l:.0f} nm", l, data[l] / data[l].mean()) for l in lams],
                           f"{name} in {self.s.medium.currentText()}, d = {d:g} um, k = {k}\n{src}")
        rows = ", ".join(f"{l:.0f} nm: {v.real:.4f}" for l, v in zip(lams, n))
        conf = materials.LOW_CONFIDENCE.get(name)
        self.info.setText(f"n({name}) = {rows}\nn(medium) at {lams[0]:.0f} nm = {w[0].real:.6f}."
                          + (f"\nLow-confidence index: {conf}." if conf else "") + note)

    def export(self):
        if self.last is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export profile", "profile.csv", "CSV (*.csv)")
        if path:
            save_csv(path, *self.last)


def save_csv(path, angles, data):
    lams = sorted(data)
    arr = np.column_stack([angles] + [data[l] for l in lams])
    np.savetxt(path, arr, delimiter=",", header="angle_deg," + ",".join(f"I_{l:.0f}nm" for l in lams), comments="")


def load_csv(path):
    with open(path) as f:
        header = f.readline().strip().split(",")
    arr = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    lams = [float(h.split("_")[1].replace("nm", "")) for h in header[1:]]
    return arr[:, 0], {l: arr[:, i + 1] for i, l in enumerate(lams)}


# ---------------------------------------------------------------- inverse tab
class InverseTab(QWidget):
    """Single-particle inversion with the pipeline of the paper (pipeline.train / Model.predict)."""

    def __init__(self, state, settings):
        super().__init__(); self.state, self.s = state, settings
        self.mats = {m: QCheckBox(m) for m in materials.particles()}
        for m in pipeline.DEFAULT_MATERIALS:
            if m in self.mats:
                self.mats[m].setChecked(True)
        self.dmin = spin(0.05, 1000, 0.1, 0.1, suffix=" um"); self.dmax = spin(0.05, 1000, 100.0, 1, suffix=" um")
        self.ntrain = QSpinBox(); self.ntrain.setRange(20, 20000); self.ntrain.setValue(300)
        self.ncal = QSpinBox(); self.ncal.setRange(20, 20000); self.ncal.setValue(100)
        self.nsub = QSpinBox(); self.nsub.setRange(0, 20000); self.nsub.setValue(200)
        self.pixel = spin(0.01, 5, 0.2, 0.04, 3, " deg")
        self.noise = spin(0, 0.2, 0.02, 0.005)
        self.band = QCheckBox("Index bands (materials.INDEX_BAND)"); self.band.setChecked(True)
        self.absorb = QCheckBox("Absorption-aware (k 1e-6 to 3e-4)")
        self.ncauchy = QSpinBox(); self.ncauchy.setRange(0, 50000); self.ncauchy.setValue(3000)
        self.ncauchy.setToolTip("Samples for the material-free n(lambda) model; 0 skips it")
        self.train_btn = QPushButton("Build library and train"); self.train_btn.clicked.connect(self.train)
        save = QPushButton("Save model"); save.clicked.connect(self.save_model)
        loadm = QPushButton("Load model"); loadm.clicked.connect(self.load_model)
        self.bar = QProgressBar(); self.bar.setRange(0, 100); self.bar.setValue(0)
        form = QFormLayout()
        mrow = QGridLayout()
        for i, c in enumerate(self.mats.values()):
            mrow.addWidget(c, i // 4, i % 4)
        form.addRow(QLabel("Polymers")); form.addRow(mrow); form.addRow("d min", self.dmin); form.addRow("d max", self.dmax)
        form.addRow("Training sizes / polymer", self.ntrain); form.addRow("Calibration sizes / polymer", self.ncal)
        form.addRow("Extra sizes below 1 um / polymer", self.nsub)
        form.addRow("Detector pixel", self.pixel); form.addRow("Noise per pixel", self.noise)
        form.addRow(self.band); form.addRow(self.absorb); form.addRow("n(lambda) samples", self.ncauchy)
        tb = QGroupBox("Training library (spheres, Mie; defaults = paper)"); tb.setLayout(form)
        brow = QHBoxLayout(); brow.addWidget(save); brow.addWidget(loadm)

        self.tmat = QComboBox(); self.tmat.addItems(particle_names()); self.td = spin(0.05, 1000, 3.0, 0.1, suffix=" um")
        self.tk = QSpinBox(); self.tk.setRange(-9, 9)
        sim = QPushButton("Simulate test particle"); sim.clicked.connect(self.simulate)
        load = QPushButton("Load measured profile (CSV)"); load.clicked.connect(self.load)
        f2 = QFormLayout(); f2.addRow("Material", self.tmat); f2.addRow("Diameter", self.td); f2.addRow("Shape index k", self.tk)
        ib = QGroupBox("Input profile"); v = QVBoxLayout(ib); v.addLayout(f2); v.addWidget(sim); v.addWidget(load)

        self.out = QTextEdit(); self.out.setReadOnly(True); self.out.setMinimumHeight(180)
        left = QVBoxLayout(); left.addWidget(tb); left.addWidget(self.train_btn); left.addLayout(brow); left.addWidget(self.bar)
        left.addWidget(ib); left.addWidget(QLabel("Result")); left.addWidget(self.out, 1)
        w = QWidget(); w.setLayout(left); w.setFixedWidth(460)
        self.plot = Plot(); lay = QHBoxLayout(self); lay.addWidget(w); lay.addWidget(self.plot)
        self.model = None

    def train(self):
        mats = tuple(m for m, c in self.mats.items() if c.isChecked())
        if not mats:
            return
        th = self.s.angles(); medium = self.s.medium.currentText(); step = float(th[1] - th[0])
        lam = np.array(WAVELENGTHS); w = self.s.n_medium(lam); dmax = self.dmax.value()
        if not forward.check_sampling(th, dmax, lam.min(), w[0]):
            need = forward.recommended_step_deg(dmax, lam.min(), w[0])
            if QMessageBox.question(self, "Angle step", f"The angle step aliases the rings of the largest particles "
                                    f"(needs <= {need:.3f} deg for d = {dmax} um). Train anyway?") != QMessageBox.Yes:
                return
        kw = dict(materials_list=mats, medium=medium, wavelengths_nm=WAVELENGTHS, theta_max_deg=float(th.max()), step_deg=step,
                  pixel_deg=self.pixel.value(), noise=self.noise.value(), d_range_um=(self.dmin.value(), dmax),
                  n_train=self.ntrain.value(), n_cal=self.ncal.value(), n_submicron=self.nsub.value(), index_band=self.band.isChecked(),
                  k_range=(1e-6, 3e-4) if self.absorb.isChecked() else None)
        ncau = self.ncauchy.value()

        def job():
            m = pipeline.train(**kw, progress=lambda f: self.worker.progress.emit(int(90 * f)))
            m.info["index_model"] = None
            if ncau:
                rng = np.random.default_rng(1)
                nc = max(ncau // 5, 50)
                cl = library.generate_cauchy(ncau + nc, d_range_um=kw["d_range_um"], angles_deg=m.angles_deg, medium=medium, seed=0)
                P = pipeline.pixel_integrate(10 ** cl.X.reshape(len(cl.X), len(WAVELENGTHS), -1), m.bin_factor)
                X = pipeline.features(P, kw["noise"], rng); t = slice(0, ncau); c = slice(ncau, None)
                m.info["index_model"] = inverse.IndexRegressor().fit(X[t], cl.diameter_um[t], cl.n_real[t],
                                                                    X[c], cl.diameter_um[c], cl.n_real[c])
            return m

        self.train_btn.setEnabled(False); self.bar.setValue(0)
        self.worker = Worker(job); self.worker.progress.connect(self.bar.setValue)
        self.worker.done.connect(self.trained); self.worker.failed.connect(self.err); self.worker.start()

    def trained(self, model):
        self.model = model; self.bar.setValue(100); self.train_btn.setEnabled(True)
        th = model.pixel_angles_deg; i = model.info
        self.out.setText(f"Model: {', '.join(model.materials)} in {model.medium}, d = {i['d_range_um'][0]:g}-{i['d_range_um'][1]:g} um, "
                         f"{i['n_train']} + {i.get('n_submicron', 0)} (below 1 um) training and {i['n_cal']} calibration sizes per polymer, index bands {i['index_band']}, "
                         f"{len(th)} pixels of {i['pixel_deg']:g} deg ({th.min():g}-{th.max():g} deg), noise {model.noise:.3f}.")

    def save_model(self):
        if self.model is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save model", "model.pkl", "Model (*.pkl)")
        if path:
            self.model.save(path)

    def load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load model", "", "Model (*.pkl)")
        if path:
            self.trained(pipeline.Model.load(path))

    def err(self, msg):
        self.bar.setValue(0); self.train_btn.setEnabled(True); QMessageBox.warning(self, "Error", msg)

    def simulate(self):
        if self.model is None:
            QMessageBox.information(self, "Inverse", "Train or load a model first."); return
        name, d, k = self.tmat.currentText(), self.td.value(), self.tk.value()
        th = self.model.angles_deg; lam = np.array(WAVELENGTHS)
        w = materials.medium(self.model.medium).n(lam)
        if k == 0:
            n = self.s.material(name).n(lam)
            Z = np.array([forward.angular_profile(d, n[j], w[j], lam[j], th, cv=0.02) for j in range(4)])
            truth = f"{name}, d = {d:g} um, sphere"
        else:
            try:
                Z, dn, eps = spheroid_profiles(self.state, name, d, k, th)
            except ValueError as e:
                QMessageBox.information(self, "Spheroid library", str(e)); return
            truth = f"{name}, d = {dn:.3f} um, spheroid AR = {eps:.2f}"
        P = inverse.add_noise(pipeline.pixel_integrate(Z, self.model.bin_factor), self.model.noise, np.random.default_rng())
        self.analyze(self.model.pixel_angles_deg, P, f"Truth: {truth}")

    def load(self):
        if self.model is None:
            QMessageBox.information(self, "Inverse", "Train or load a model first."); return
        path, _ = QFileDialog.getOpenFileName(self, "Measured profile", "", "CSV (*.csv)")
        if not path:
            return
        th, data = load_csv(path)
        if sorted(data) != list(WAVELENGTHS):
            QMessageBox.warning(self, "Format", "Expected columns angle_deg, I_405nm, I_450nm, I_520nm, I_650nm."); return
        try:
            self.analyze(th, np.array([data[l] for l in WAVELENGTHS]), f"File: {path}")
        except ValueError as e:
            QMessageBox.warning(self, "Angles", str(e))

    def analyze(self, th_in, Z, label):
        m = self.model
        P = m.to_pixels(th_in, Z)[0]; th = m.pixel_angles_deg
        self.plot.profiles(th, [(f"{l:.0f} nm", l, P[j] / P[j].mean()) for j, l in enumerate(WAVELENGTHS)], label)
        p = m.predict(th, P); inv = m.inverter
        probs = ", ".join(f"{c} {v:.2f}" for c, v in zip(inv.clf.classes_, p.material_prob[0]))
        if p.at_size_edge[0]:
            flag = (f"WARNING: size estimate at the edge of the training range ({inv.d_bounds[0]:g}-"
                    f"{inv.d_bounds[1]:g} um); the particle may lie outside it.")
        elif p.flagged[0]:
            flag = ("WARNING: profile is unlike any training sphere (non-spherical shape, size outside "
                    f"{inv.d_bounds[0]:g}-{inv.d_bounds[1]:g} um, unknown material, medium or setup). The interval and sets "
                    "below are not valid for it.")
        else:
            flag = "Profile is consistent with the training spheres."
        txt = (f"{label}\n\nMismatch score {p.mismatch_score[0]:.2f} (flagged above 1)\n{flag}\n\n"
               f"Diameter: {p.diameter_um[0]:.3f} um, 90 % interval {p.d_low[0]:.3f}-{p.d_high[0]:.3f} um\n"
               f"Polymer: {p.material[0]}  [{probs}]\n90 % polymer set: {{{', '.join(p.polymer_set[0])}}}\n"
               f"Index group: {p.index_group[0]}; 90 % group set: {{{', '.join(p.group_set[0])}}}")
        idx = m.info.get("index_model")
        if idx is not None:
            d2, lo, hi, n2, nh = idx.intervals(pipeline.features(P[None]))
            txt += (f"\n\nMaterial-free model: d = {d2[0]:.3f} um\nn(lambda) (90 % half-width): "
                    + ", ".join(f"{l:.0f} nm {v:.4f} (+/-{h:.4f})" for l, v, h in zip(WAVELENGTHS, n2[0], nh[0])))
        self.out.setText(txt)


# ---------------------------------------------------------------- ensemble tab
class EnsembleTab(QWidget):
    """Size distribution of a dilute ensemble (single scattering) by regularized NNLS (ensemble.invert)."""

    def __init__(self, settings):
        super().__init__(); self.s = settings
        self.mat = QComboBox(); self.mat.addItems(materials.particles()); self.mat.setCurrentText("PS")
        self.dmin = spin(0.05, 1000, 0.1, 0.1, suffix=" um"); self.dmax = spin(0.05, 1000, 100.0, 1, suffix=" um")
        self.ncell = QSpinBox(); self.ncell.setRange(20, 400); self.ncell.setValue(120)
        self.pixel = spin(0.01, 5, 0.2, 0.04, 3, " deg"); self.noise = spin(0.001, 0.2, 0.02, 0.005)
        self.med = spin(0.1, 100, 3.0, 0.1, suffix=" um"); self.sg = spin(1.05, 3.0, 1.5, 0.05, 2)
        kb = QPushButton("Build kernel"); kb.clicked.connect(self.build)
        sim = QPushButton("Simulate log-normal ensemble and invert"); sim.clicked.connect(self.simulate)
        load = QPushButton("Load measured ensemble profile (CSV) and invert"); load.clicked.connect(self.load)
        form = QFormLayout(); form.addRow("Material", self.mat); form.addRow("d min", self.dmin); form.addRow("d max", self.dmax)
        form.addRow("Size cells", self.ncell); form.addRow("Detector pixel", self.pixel); form.addRow("Noise per pixel", self.noise)
        box = QGroupBox("Kernel (single scattering)"); box.setLayout(form)
        f2 = QFormLayout(); f2.addRow("Number median", self.med); f2.addRow("Geometric SD", self.sg)
        tb = QGroupBox("Test ensemble"); v = QVBoxLayout(tb); v.addLayout(f2); v.addWidget(sim); v.addWidget(load)
        self.bar = QProgressBar(); self.bar.setRange(0, 1)
        self.out = QLabel(); self.out.setWordWrap(True)
        left = QVBoxLayout(); left.addWidget(box); left.addWidget(kb); left.addWidget(self.bar); left.addWidget(tb)
        left.addWidget(self.out); left.addStretch()
        w = QWidget(); w.setLayout(left); w.setFixedWidth(400)
        self.fig = Figure(figsize=(6, 4)); self.canvas = FigureCanvasQTAgg(self.fig)
        lay = QHBoxLayout(self); lay.addWidget(w); lay.addWidget(self.canvas, 1)
        self.kernel = None

    def _bin(self):
        th = self.s.angles(); return th, max(1, int(round(self.pixel.value() / (th[1] - th[0]))))

    def build(self):
        th, b = self._bin(); kw = dict(materials_list=(self.mat.currentText(),), d_range_um=(self.dmin.value(), self.dmax.value()),
                                       n_sizes=self.ncell.value(), wavelengths_nm=WAVELENGTHS, angles_deg=th,
                                       medium=self.s.medium.currentText(), bin_factor=b)
        self.bar.setRange(0, 0)
        self.worker = Worker(lambda: ensemble.build_kernel(**kw))
        self.worker.done.connect(self.built); self.worker.failed.connect(lambda m: QMessageBox.warning(self, "Error", m)); self.worker.start()

    def built(self, k):
        self.kernel = k; self.bar.setRange(0, 1); self.bar.setValue(1)
        self.out.setText(f"Kernel: {k.materials[0]}, {len(k.d_um)} cells {k.d_um[0]:g}-{k.d_um[-1]:g} um.")

    def simulate(self):
        if self.kernel is None:
            QMessageBox.information(self, "Ensemble", "Build a kernel first."); return
        th, b = self._bin(); s = np.log(self.sg.value())
        d = np.exp(np.log(self.med.value()) + s * np.linspace(-3.5, 3.5, 301)); w = np.exp(-0.5 * ((np.log(d) - np.log(self.med.value())) / s) ** 2)
        F = ensemble.fine_profiles(self.kernel.materials[0], d, WAVELENGTHS, th, self.s.medium.currentText(), b)
        y = (w / w.sum()) @ F
        y = inverse.add_noise(y, self.noise.value(), np.random.default_rng())
        self.invert(y.reshape(len(WAVELENGTHS), -1), f"simulated log-normal, median {self.med.value():g} um, sigma_g {self.sg.value():g}")

    def load(self):
        if self.kernel is None:
            QMessageBox.information(self, "Ensemble", "Build a kernel first."); return
        path, _ = QFileDialog.getOpenFileName(self, "Ensemble profile", "", "CSV (*.csv)")
        if not path:
            return
        th_m, data = load_csv(path); th, b = self._bin(); tp = pipeline.pixel_angles(th, b)
        if th_m.min() > tp.min() + 1e-6 or th_m.max() < tp.max() - 1e-6:
            QMessageBox.warning(self, "Angles", "The file does not cover the kernel's angle range."); return
        y = np.array([np.exp(np.interp(tp, th_m, np.log(np.clip(data[l], 1e-300, None)))) for l in WAVELENGTHS])
        self.invert(y, path)

    def invert(self, y, label):
        r = ensemble.invert(y, self.kernel, noise=self.noise.value())
        mn, sgn = r.stats("number"); mv, sgv = r.stats("volume")
        self.fig.clear(); ax = self.fig.add_subplot(111)
        n = r.total(); vol = n * r.d_um ** 3; ax.semilogx(r.d_um, n / n.max(), label="number"); ax.semilogx(r.d_um, vol / vol.max(), label="volume")
        ax.set_xlabel("diameter (um)"); ax.set_ylabel("relative amount per cell"); ax.legend(); ax.set_title(label, fontsize=9)
        self.canvas.draw()
        self.out.setText(f"{label}\nNumber median {mn:.3f} um, sigma_g {sgn:.3f}\nVolume median Dv50 {mv:.3f} um, sigma_g {sgv:.3f}\n"
                         f"Residual RMS {r.residual_rms:.4f} (noise {r.noise:.3f})"
                         + ("\nWARNING: residual well above the noise: wrong material, medium, shape or multiple scattering." if r.flagged else ""))


# ---------------------------------------------------------------- materials tab
class MaterialsTab(QWidget):
    def __init__(self, state):
        super().__init__(); self.state = state
        names = materials.available()
        t = QTableWidget(len(names), 6)
        t.setHorizontalHeaderLabels(["Key", "n 405 nm", "n 520 nm", "n 650 nm", "Range (nm)", "Source"])
        for r, nm in enumerate(names):
            m = materials.get(nm); n = m.n(np.array([405.0, 520.0, 650.0]))
            ref = " ".join(m.reference.replace("<br>", " ").split())
            if nm in materials.LOW_CONFIDENCE:
                ref = "LOW CONFIDENCE. " + ref
            for c, v in enumerate([nm, f"{n[0].real:.4f}", f"{n[1].real:.4f}", f"{n[2].real:.4f}",
                                   f"{m.lam_min_um*1000:.0f}-{m.lam_max_um*1000:.0f}", ref[:200]]):
                t.setItem(r, c, QTableWidgetItem(v))
        t.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        b = QPushButton("Load T-matrix spheroid library folder"); b.clicked.connect(self.load)
        self.status = QLabel("No spheroid library loaded: shape index k = 0 only.")
        lay = QVBoxLayout(self); lay.addWidget(t); lay.addWidget(b); lay.addWidget(self.status)

    def load(self):
        path = QFileDialog.getExistingDirectory(self, "Folder with library_<material>.npz files")
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            lib = spheroid.load(path)
        except Exception as e:
            QMessageBox.warning(self, "Spheroid library", str(e)); return
        self.state["spheroids"] = lib
        self.status.setText(f"Spheroid library: {len(lib.d_um)} particles, materials "
                            f"{', '.join(sorted(set(lib.material)))}, k = {lib.k.min()}..{lib.k.max()}, "
                            f"d = {lib.d_um.min():.2f}-{lib.d_um.max():.2f} um, angles {lib.angles_deg.min():g}-{lib.angles_deg.max():g} deg, water only.")


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MPScatLab"); self.resize(1280, 860)
        self.state = {}
        self.settings = Settings(self.state)
        tabs = QTabWidget()
        self.fwd = ForwardTab(self.state, self.settings); self.inv = InverseTab(self.state, self.settings)
        self.ens = EnsembleTab(self.settings); self.mat = MaterialsTab(self.state)
        for wdg, name in ((self.fwd, "Forward model"), (self.inv, "Inverse"), (self.ens, "Ensemble"), (self.mat, "Materials")):
            sc = QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(wdg)   # small screens: scroll instead of clipping
            tabs.addTab(sc, name)
        self.tabs = tabs
        c = QWidget(); v = QVBoxLayout(c); v.addWidget(self.settings); v.addWidget(tabs, 1)
        self.setCentralWidget(c)
        scr = QApplication.primaryScreen().availableGeometry()   # fit the window to the usable screen area
        w, h = min(1280, int(scr.width() * 0.95)), min(860, int(scr.height() * 0.92))
        self.resize(w, h); self.move(scr.left() + (scr.width() - w) // 2, scr.top() + (scr.height() - h) // 2)
        self.statusBar().showMessage(f"Mie backend: miepython ({'numba JIT' if forward.JIT else 'pure Python'})")


def main():
    # sharp rendering on high-density (Retina) displays; must be set before the QApplication exists
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    w = Main(); w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
