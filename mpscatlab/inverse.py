"""Machine-learning inversion with a shape / library-mismatch flag.

Size: ExtraTrees on log(d). Material: RandomForest. Flag: mean distance to the
10 nearest training profiles in standardized feature space, thresholded at the
95th percentile of a held-out calibration split (5 % false-flag rate on data
like the training set). This is the kNN-distance detector of the shapebias_sim
analysis (doi:10.5281/zenodo.24417949).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


@dataclass
class Prediction:
    diameter_um: np.ndarray
    material: np.ndarray
    material_prob: np.ndarray
    mismatch_score: np.ndarray   # kNN distance / size-bin threshold: > 1 means flagged
    flagged: np.ndarray          # mismatch OR at the edge of the training size range
    at_size_edge: np.ndarray
    d_low: np.ndarray = None     # split-conformal interval for the diameter
    d_high: np.ndarray = None

    @property
    def index_group(self):
        """Index group of the predicted material (materials.INDEX_GROUPS): the level at which
        angular scattering separates polymers once their index spread is accounted for."""
        from .materials import group_of
        return np.array([group_of(str(m)) for m in self.material])


BIN_WIDTH = 0.25   # log10 units: quarter-decade size bins for size-conditional calibration


def _decade(d, width=BIN_WIDTH):
    """Index of the log10-size bin of width `width` (0.25 = quarter decade)."""
    return np.floor(np.log10(np.asarray(d, float)) / width + 1e-9).astype(int)


class MondrianConformal:
    """Split-conformal intervals for log quantities, calibrated separately per size bin.

    Interval: exp(log y_hat -/+ q_g), q_g = finite-sample (1 - alpha) quantile of |log y - log y_hat|
    over calibration samples whose PREDICTED size falls in bin g (quarter decade; falls back to
    all samples when a bin has fewer than min_count).
    """

    def __init__(self, alpha=0.1, min_count=30):
        self.alpha, self.min_count = alpha, min_count

    @staticmethod
    def _q(r, alpha):
        n = len(r)
        k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
        return float(np.sort(r)[k - 1])

    def fit(self, d_pred, resid_abs):
        g = _decade(d_pred)
        self.q_all = self._q(resid_abs, self.alpha)
        self.q = {int(k): self._q(resid_abs[g == k], self.alpha) for k in np.unique(g)
                  if (g == k).sum() >= self.min_count}
        return self

    def half_width(self, d_pred):
        return np.array([self.q.get(int(k), self.q_all) for k in _decade(d_pred)])


from .materials import group_of  # noqa: E402


class Inverter:
    """Per-particle inversion of angular profiles: diameter (ExtraTrees on log d), polymer
    (random forest), calibrated kNN mismatch score and flag, size-edge flag, Mondrian split-conformal
    size intervals and conformal polymer / index-group sets (prediction_sets)."""
    def __init__(self, k_neighbors=10, false_flag_rate=0.05, calib_fraction=0.2, n_components=100,
                 edge_margin=0.03, seed=0, regressor=None, classifier=None):
        """regressor / classifier: optional scikit-learn estimators (on log d and material) that
        replace the default ExtraTrees(300) / RandomForest(300)."""
        self.k, self.ffr, self.cf, self.seed = k_neighbors, false_flag_rate, calib_fraction, seed
        self._reg0, self._clf0 = regressor, classifier
        self.n_components, self.edge_margin = n_components, edge_margin

    def fit(self, X, diameter_um, material, X_cal=None, d_cal=None, mat_cal=None, alpha=0.1):
        """X_cal etc.: an independent calibration set (recommended). Without it a random
        fraction calib_fraction of X is held out, which is optimistic when X holds several
        noisy copies of the same particles."""
        if X_cal is None:
            rng = np.random.default_rng(self.seed)
            cal = rng.random(len(X)) < self.cf
            X_cal, d_cal, mat_cal = X[cal], diameter_um[cal], material[cal]
            tr = ~cal
        else:
            tr = np.ones(len(X), bool)
        self.scaler = StandardScaler().fit(X[tr])
        self.pca = None
        if self.n_components:
            k = min(self.n_components, int(tr.sum()) - 1, X.shape[1])
            self.pca = PCA(k, random_state=self.seed).fit(self.scaler.transform(X[tr]))
        self._Xtr = X[tr]
        Z = self._embed(X[tr])
        from sklearn.base import clone
        reg = clone(self._reg0) if self._reg0 is not None else ExtraTreesRegressor(300, n_jobs=-1, random_state=self.seed)
        clf = clone(self._clf0) if self._clf0 is not None else RandomForestClassifier(300, n_jobs=-1, random_state=self.seed)
        self.reg = reg.fit(Z, np.log(diameter_um[tr]))
        self.clf = clf.fit(Z, material[tr])
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(Z)
        # local scale of each training point: its own mean distance to its k nearest other points.
        # The score divides a query's kNN distance by the local scale of those neighbors, so the
        # flag adapts to how fast profiles change with size (LOF-style density ratio).
        dist, _ = NearestNeighbors(n_neighbors=self.k + 1).fit(Z).kneighbors(Z)
        self.local_scale = dist[:, 1:].mean(1)
        sc = self._score(X_cal)
        self.d_bounds = (float(diameter_um.min()), float(diameter_um.max()))
        dp = np.exp(self.reg.predict(self._embed(X_cal)))
        # mismatch threshold per predicted-size bin: kNN distances grow with size (profiles change
        # faster with d), so one global threshold over-flags large and under-flags small particles
        self.threshold = self._conformal_quantile(sc)
        o = np.argsort(dp)
        self._cal_logd, self._cal_score = np.log10(dp[o]), sc[o]
        # locally adaptive (normalized) split conformal: residuals scaled by the spread of the
        # ensemble's per-tree predictions, then calibrated per size bin (Lei et al. 2018)
        self.conformal = MondrianConformal(alpha).fit(dp, np.abs(np.log(d_cal) - np.log(dp)) / self._spread(self._embed(X_cal)))
        # split-conformal prediction sets (score 1 - p_true, Mondrian over size bins) for the
        # polymer and for its index group: sets that contain the true class with prob >= 1 - alpha
        self.temperature = 1.0
        self.temperature = self._fit_temperature(self.clf.predict_proba(self._embed(X_cal)), mat_cal)
        P = self.proba(self._embed(X_cal)); cls = list(self.clf.classes_)
        self._groups, self._G = self._group_matrix(cls)
        it = np.array([cls.index(m) for m in mat_cal])
        Pg = P @ self._G; ig = np.array([self._groups.index(group_of(m)) for m in mat_cal])
        self.set_conformal = MondrianConformal(alpha).fit(dp, 1 - P[np.arange(len(P)), it])
        self.group_set_conformal = MondrianConformal(alpha).fit(dp, 1 - Pg[np.arange(len(Pg)), ig])
        return self

    def _spread(self, Z, floor=1e-4):
        """Standard deviation of the per-tree predictions of log d (difficulty scale of the
        normalized conformal score); 1 for regressors without an ensemble of estimators."""
        est = getattr(self.reg, "estimators_", None)
        if est is None or not len(est) or not hasattr(est[0], "predict"):
            return np.ones(len(Z))
        return np.array([t.predict(Z) for t in np.ravel(est)]).std(0) + floor

    def _fit_temperature(self, P_cal, y, eps=1e-3):
        """Temperature T for p ~ (p_forest + eps)^(1/T), fitted by minimum log loss on the
        calibration set (one parameter; set coverage is then verified on independent test data).
        Random forests are underconfident where classes overlap; T < 1 sharpens."""
        cls = list(self.clf.classes_)
        if any(m not in cls for m in y):
            return 1.0
        it = np.array([cls.index(m) for m in y]); L = np.log(P_cal + eps)

        def nll(T):
            A = L / T; A = A - A.max(1, keepdims=True)
            return -np.mean(A[np.arange(len(A)), it] - np.log(np.exp(A).sum(1)))
        Ts = np.exp(np.linspace(np.log(0.05), np.log(5), 121))
        return float(Ts[np.argmin([nll(t) for t in Ts])])

    def proba(self, Z):
        """Temperature-calibrated class probabilities for embedded features Z."""
        P = self.clf.predict_proba(Z)
        if getattr(self, "temperature", 1.0) == 1.0:
            return P
        A = np.log(P + 1e-3) / self.temperature; A = np.exp(A - A.max(1, keepdims=True))
        return A / A.sum(1, keepdims=True)

    @staticmethod
    def _group_matrix(classes):
        groups = sorted({group_of(c) for c in classes})
        G = np.array([[1.0 if group_of(c) == g else 0.0 for g in groups] for c in classes])
        return groups, G

    def prediction_sets(self, X):
        """Conformal sets of polymers and of index groups (lists per particle)."""
        Z = self._embed(X); P = self.proba(Z); d = np.exp(self.reg.predict(Z)); cls = self.clf.classes_
        qm, qg = self.set_conformal.half_width(d), self.group_set_conformal.half_width(d)
        Pg = P @ self._G
        ms = [[str(c) for c, p in zip(cls, row) if p >= 1 - q] or [str(cls[np.argmax(row)])] for row, q in zip(P, qm)]
        gs = [[g for g, p in zip(self._groups, row) if p >= 1 - q] or [self._groups[np.argmax(row)]] for row, q in zip(Pg, qg)]
        return ms, gs

    def _local_threshold(self, d, half_width=0.05, min_count=40):
        """Finite-sample (1 - false_flag_rate) quantile of calibration scores whose predicted size lies within
        +/- half_width (log10) of each query's predicted size; the window widens until it holds
        min_count samples. Scores grow with size, so a single global threshold over-flags large
        particles and misses mismatches among small ones."""
        x = np.log10(np.asarray(d, float)); out = np.empty(len(x))
        for i, xi in enumerate(x):
            w = half_width
            while True:
                a, b = np.searchsorted(self._cal_logd, [xi - w, xi + w])
                if b - a >= min_count or w > 3:
                    break
                w *= 1.5
            out[i] = self._conformal_quantile(self._cal_score[a:b]) if b > a else self.threshold
        return out

    def _conformal_quantile(self, s):
        """Finite-sample (split-conformal) quantile: the ceil((n + 1)(1 - rate))-th smallest of n
        calibration scores, so that a new sphere exceeds it with probability <= rate."""
        n = len(s); k = int(np.ceil((n + 1) * (1 - self.ffr)))
        return float(np.sort(s)[min(k, n) - 1])

    def _embed(self, X):
        Z = self.scaler.transform(X)
        return self.pca.transform(Z) if self.pca is not None else Z

    def _score(self, X):
        dist, idx = self.nn.kneighbors(self._embed(X))
        return dist.mean(1) / self.local_scale[idx].mean(1)

    def predict(self, X):
        Z = self._embed(X)
        dist, idx = self.nn.kneighbors(Z)
        s = dist.mean(1) / self.local_scale[idx].mean(1)
        d = np.exp(self.reg.predict(Z))
        thr = self._local_threshold(d)
        lo, hi = self.d_bounds
        # trees cannot extrapolate: a size estimate at the edge of the training range may be clipped
        edge = (d < lo * (1 + self.edge_margin)) | (d > hi * (1 - self.edge_margin))
        hw = self.conformal.half_width(d) * self._spread(Z)
        P = self.proba(Z)
        return Prediction(d, self.clf.classes_[P.argmax(1)], P, s / thr, (s > thr) | edge, edge,
                          d * np.exp(-hw), d * np.exp(hw))


def add_noise(z, rel_sigma, rng):
    """Multiplicative Gaussian noise, clipped positive (same model as shapebias_sim)."""
    if rel_sigma <= 0:
        return z
    return z * np.clip(1.0 + rel_sigma * rng.standard_normal(z.shape), 0.05, None)


class IndexRegressor:
    """Joint regression of diameter and n(lambda) at every library wavelength.

    Trained on a continuous-index library (library.generate_cauchy), so it does
    not assume a material list. Optional standardization + PCA embedding as in Inverter.
    Split-conformal intervals for d and for n at each wavelength, per quarter-decade of
    predicted size (index precision depends strongly on size).
    """

    def __init__(self, seed=0, n_components=100):
        self.model = ExtraTreesRegressor(300, n_jobs=-1, random_state=seed)
        self.n_components, self.seed = n_components, seed
        self.n_halfwidth = None
        self.n_conformal = None

    def _embed(self, X):
        Z = self.scaler.transform(X)
        return self.pca.transform(Z) if self.pca is not None else Z

    def fit(self, X, diameter_um, n_real, X_cal=None, d_cal=None, n_cal=None, alpha=0.1):
        self.scaler = StandardScaler().fit(X)
        self.pca = PCA(min(self.n_components, len(X) - 1), random_state=self.seed).fit(self.scaler.transform(X)) \
            if self.n_components else None
        self.model.fit(self._embed(X), np.c_[np.log(diameter_um), n_real])
        if X_cal is not None:
            y = self.model.predict(self._embed(X_cal))
            dp = np.exp(y[:, 0])
            self.d_conformal = MondrianConformal(alpha).fit(dp, np.abs(np.log(d_cal) - y[:, 0]))
            r = np.abs(n_cal - y[:, 1:])
            self.n_halfwidth = np.array([MondrianConformal._q(r[:, j], alpha) for j in range(r.shape[1])])
            self.n_conformal = [MondrianConformal(alpha).fit(dp, r[:, j]) for j in range(r.shape[1])]
        return self

    def predict(self, X):
        y = self.model.predict(self._embed(X))
        return np.exp(y[:, 0]), y[:, 1:]

    def intervals(self, X):
        """(d, d_low, d_high, n, n_halfwidth[N, L]) with size-dependent conformal half-widths."""
        d, n = self.predict(X)
        hw = self.d_conformal.half_width(d)
        nh = np.column_stack([c.half_width(d) for c in self.n_conformal])
        return d, d * np.exp(-hw), d * np.exp(hw), n, nh


class ShapeDiagnostic:
    """Second stage: is a flagged mismatch caused by non-spherical shape?

    Features are the residual of a profile from the mean of its k nearest training spheres,
    pooled into angular bands (mean residual and mean |residual| per band and wavelength), so
    they do not depend on the material list. Train with spheroid profiles (positives) against
    spheres and non-shape perturbations such as index shifts or broader size distributions
    (negatives). Returns P(non-spherical).
    """

    def __init__(self, inverter: Inverter, angles_deg, n_wavelengths, band_deg=10.0, seed=0):
        self.inv, self.L = inverter, n_wavelengths
        th = np.asarray(angles_deg, float)
        self.band = np.digitize(th, np.arange(band_deg, th.max(), band_deg))
        self.model = ExtraTreesClassifier(400, min_samples_leaf=2, n_jobs=-1, random_state=seed)

    def features(self, X):
        _, idx = self.inv.nn.kneighbors(self.inv._embed(X))
        r = (X - self.inv._Xtr[idx].mean(1)).reshape(len(X), self.L, -1)
        b = np.unique(self.band)
        return np.concatenate([r[:, :, self.band == k].mean(2) for k in b]
                              + [np.abs(r[:, :, self.band == k]).mean(2) for k in b], axis=1)

    def fit(self, X_nonspherical, X_other):
        F = np.concatenate([self.features(X_nonspherical), self.features(X_other)])
        y = np.r_[np.ones(len(X_nonspherical)), np.zeros(len(X_other))]
        self.model.fit(F, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.features(X))[:, 1]


def detector(Z, rng, full_well=30000.0, bits=16, read_noise=5.0, peak_fraction=0.9, background=0.0,
             angle_offset_deg=0.0, angles_deg=None, hdr=(1.0,)):
    """Camera-like measurement of profiles Z [..., A].

    The base exposure puts the brightest pixel at peak_fraction of the full well (values > 1
    saturate). Shot noise (Poisson, electrons), Gaussian read noise, a uniform stray-light
    background (fraction of full well at the base exposure, scaling with exposure like the signal;
    subtracted afterwards so only its shot noise remains; scalar or one value per profile),
    ADC quantization to `bits`. angle_offset_deg: scalar or one value per profile (shifts the
    angle grid). hdr: exposure factors relative to the base exposure; each pixel takes the
    longest unsaturated exposure, divided by its factor (standard HDR merge). Returns
    intensities in electrons of the base exposure, floored at 1/max(hdr) electron.
    """
    Z = np.asarray(Z, float)
    off = np.broadcast_to(np.asarray(angle_offset_deg, float), Z.shape[:1]) if Z.ndim > 1 else np.asarray(angle_offset_deg, float)
    if np.any(off != 0):
        th = np.asarray(angles_deg, float)
        Z = Z.copy()
        for i in range(Z.shape[0]):
            if off[i] != 0:
                Z[i] = np.apply_along_axis(lambda z: np.interp(th + off[i], th, z), -1, Z[i])
    e0 = Z / Z.max(axis=-1, keepdims=True) * peak_fraction * full_well
    bg = np.asarray(background, float) * full_well
    if bg.ndim == 1 and Z.ndim > 1:
        bg = bg.reshape((-1,) + (1,) * (Z.ndim - 1))
    lsb = full_well / (2 ** bits - 1)
    out = np.full(e0.shape, np.nan)
    for f in sorted(hdr):
        e = rng.poisson(f * (e0 + bg)).astype(float) + read_noise * rng.standard_normal(e0.shape)
        e = np.clip(np.round(e / lsb) * lsb, 0, full_well)
        ok = e < 0.95 * full_well
        if f == min(hdr):
            out = (e - f * bg) / f
        else:
            out = np.where(ok, (e - f * bg) / f, out)
    return np.maximum(out, 1.0 / max(hdr))
