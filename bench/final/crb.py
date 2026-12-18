"""S11a: information limits in the final configuration (no ML).

Cramer-Rao bounds for theta = (ln d, CV, A, B) of a Cauchy sphere in water on the final grid
(0-180 deg, 0.2 deg pixels, 2 % independent noise per pixel: sigma_y = 0.02 / ln 10), for a
high-index (PS), mid (PE) and the lowest-contrast polymer (PP).
Separability of the 7 polymers and of the 3 index groups: for each ordered pair, the smallest
whole-profile distance (in noise units) between polymer a at its nominal index (CV 3 %) and polymer b
anywhere in its index band, size within +/-10 % and CV 1-5 %: grid start (21 sizes x 3 CV x 3 offsets),
then bounded Nelder-Mead refinement over (ln d, CV, dn) from the 3 best grid points. A distance below
about 3 sigma means the two cannot be told apart from one noisy profile at that size.
Sizes 0.1-10 um (above 10 um every pair is separated by > 100 sigma in the earlier run, and the
+/-10 % grid becomes too coarse relative to the ring spacing to give a meaningful minimum).
"""
import itertools, time, warnings
import numpy as np
from mpscatlab import forward as F, materials as M
from bench.common import M7
from bench.final.common import save, Timer

warnings.simplefilter("ignore", M.OutOfRangeWarning)
LAMS = np.array([405.0, 450.0, 520.0, 650.0]); TH = F.DEFAULT_ANGLES; BIN = 5
w = M.get("water").n(LAMS); SIG = 0.02 / np.log(10)


def feat(d, cv, n):
    out = []
    for j, l in enumerate(LAMS):
        z = F.angular_profile(d, n[j], w[j], l, TH, cv=cv)
        out.append(F.to_features(z[: (len(z) // BIN) * BIN].reshape(-1, BIN).mean(1)))
    return np.concatenate(out)


def crb(d, cv, A, B):
    lu = LAMS / 1000; p0 = np.array([np.log(d), cv, A, B]); h = np.array([1e-4, 2e-4, 2e-5, 2e-5])
    f = lambda p: feat(np.exp(p[0]), max(p[1], 1e-4), p[2] + p[3] / lu ** 2)
    J = np.column_stack([(f(p0 + e) - f(p0 - e)) / (2 * e[i]) for i, e in enumerate(np.diag(h))])
    C = np.linalg.pinv(J.T @ J / SIG ** 2); sd = np.sqrt(np.diag(C)); g = np.array([0, 0, 1, 1 / 0.52 ** 2])
    return {"sd_lnd": float(sd[0]), "sd_cv": float(sd[1]), "sd_n520": float(np.sqrt(g @ C @ g))}


def run():
    T = Timer("S11a"); res = {"crb": {}, "separation": {}, "group_separation": {}}
    sizes = [0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 20, 50, 100]
    for m in ("PS", "PE", "PP"):
        A, B = np.polyfit(1 / (LAMS / 1000) ** 2, M.get(m).n(LAMS).real, 1)[::-1]
        res["crb"][m] = {str(d): crb(d, 0.03, A, B) for d in sizes}; T(f"crb {m}")
        save("S11a_crb", res)
    for d in [0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10]:
        ref, nom = {}, {}
        for m in M7:
            n0 = M.get(m).n(LAMS); b = M.INDEX_BAND.get(m, M.DEFAULT_INDEX_BAND)
            ref[m] = np.array([feat(d * s, cv, n0 + dn) for s in np.linspace(0.9, 1.1, 21) for cv in (0.01, 0.03, 0.05) for dn in (-b, 0, b)])
            nom[m] = feat(d, 0.03, n0)
        sep = {}
        from scipy.optimize import minimize
        grid = [(s_, cv, dnf) for s_ in np.linspace(0.9, 1.1, 21) for cv in (0.01, 0.03, 0.05) for dnf in (-1, 0, 1)]
        for a, b in itertools.permutations(M7, 2):
            dist = np.sqrt(np.sum((ref[b] - nom[a]) ** 2, axis=1))
            n0 = M.get(b).n(LAMS); bb = M.INDEX_BAND.get(b, M.DEFAULT_INDEX_BAND)

            def obj(p):
                ls, cv, dnf = p
                if not (-0.1 <= ls <= 0.1 and 0.01 <= cv <= 0.05 and -1 <= dnf <= 1):
                    return 1e9
                return float(np.sqrt(np.sum((feat(d * np.exp(ls), cv, n0 + dnf * bb) - nom[a]) ** 2)))
            best = dist.min()
            for i in np.argsort(dist)[:3]:
                s_, cv, dnf = grid[i]
                r = minimize(obj, [np.log(s_), cv, dnf], method="Nelder-Mead",
                             options=dict(maxfev=120, xatol=1e-5, fatol=1e-6,
                                          initial_simplex=[[np.log(s_), cv, dnf], [np.log(s_) + 0.005, cv, dnf],
                                                           [np.log(s_), cv + 0.005, dnf], [np.log(s_), cv, dnf + 0.2]]))
                best = min(best, r.fun)
            sep[f"{a}->{b}"] = float(best / SIG)
        res["separation"][str(d)] = sep
        gs = {}
        for a, b in itertools.permutations(M7, 2):
            if M.group_of(a) != M.group_of(b):
                k = "-".join(sorted((M.group_of(a), M.group_of(b))))
                gs[k] = min(gs.get(k, np.inf), sep[f"{a}->{b}"])
        res["group_separation"][str(d)] = gs
        worst = min(sep, key=sep.get); T(f"d {d} worst pair {worst} {sep[worst]:.1f} sigma, worst group pair {min(gs.values()):.1f}")
        save("S11a_crb", res)
    return res


if __name__ == "__main__":
    run()
