"""Forward-model validation against an independent Mie implementation.

bhmie() below is a direct transcription of the Bohren & Huffman (1983)
BHMIE algorithm (downward recurrence for the log-derivative D_n), written
here without reference to miepython.
"""
import numpy as np
import pytest

from mpscatlab import forward as F


def bhmie(x, m, theta_deg):
    nstop = int(np.ceil(x + 4.05 * x ** (1 / 3) + 2))
    y = m * x
    nmx = int(max(nstop, abs(y)) + 15)
    D = np.zeros(nmx + 1, complex)
    for n in range(nmx, 0, -1):
        D[n - 1] = n / y - 1.0 / (D[n] + n / y)
    mu = np.cos(np.radians(theta_deg))
    pi0, pi1 = np.zeros_like(mu), np.ones_like(mu)
    S1 = np.zeros_like(mu, complex); S2 = np.zeros_like(mu, complex)
    psi0, psi1 = np.cos(x), np.sin(x)
    chi0, chi1 = -np.sin(x), np.cos(x)
    xi1 = psi1 - 1j * chi1
    qsca = 0.0
    for n in range(1, nstop + 1):
        psi = (2 * n - 1) * psi1 / x - psi0
        chi = (2 * n - 1) * chi1 / x - chi0
        xi = psi - 1j * chi
        a = ((D[n] / m + n / x) * psi - psi1) / ((D[n] / m + n / x) * xi - xi1)
        b = ((m * D[n] + n / x) * psi - psi1) / ((m * D[n] + n / x) * xi - xi1)
        qsca += (2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)
        pi_n = pi1
        tau = n * mu * pi_n - (n + 1) * pi0
        f = (2 * n + 1) / (n * (n + 1))
        S1 += f * (a * pi_n + b * tau)
        S2 += f * (a * tau + b * pi_n)
        pi1, pi0 = ((2 * n + 1) * mu * pi_n - (n + 1) * pi0) / n, pi_n
        psi0, psi1, chi0, chi1, xi1 = psi1, psi, chi1, chi, xi
    return S1, S2, 2 * qsca / x**2


@pytest.mark.parametrize("d_um,n_p,lam", [(1.92, 1.62, 405), (4.043, 1.597, 520), (7.989, 1.584, 650),
                                          (8.0, 1.4888, 520), (2.0, 1.56 + 1e-4j, 450)])
def test_angular_profile_matches_bhmie(d_um, n_p, lam):
    n_med = 1.3359
    th = F.DEFAULT_ANGLES
    x = np.pi * d_um * n_med / (lam / 1000)
    S1, S2, _ = bhmie(x, n_p / n_med, th)
    ref = (abs(S1) ** 2 + abs(S2) ** 2) / 2
    got = F.angular_profile(d_um, n_p, n_med, lam, th)
    # shapes only: both normalised to mean 1
    r = ref / ref.mean(); g = got / got.mean()
    assert np.max(np.abs(r - g) / r) < 1e-6


def test_monodisperse_limit_of_polydisperse():
    a = F.angular_profile(4.0, 1.6, 1.336, 520, cv=1e-6)
    b = F.angular_profile(4.0, 1.6, 1.336, 520)
    assert np.allclose(a, b, rtol=1e-4)


def test_mixture_endpoints():
    p1 = F.angular_profile(4.0, 1.6, 1.336, 520)
    p2 = F.angular_profile(8.0, 1.6, 1.336, 520)
    assert np.allclose(F.mixture_profile([p1, p2], [1, 0]), p1)
    assert np.allclose(F.mixture_profile([p1, p2], [0, 1]), p2)


def _scipy_mie(x, m, mu):
    """Independent reference for large x: scipy spherical Bessel functions."""
    from scipy.special import spherical_jn, spherical_yn
    N = int(np.ceil(x + 4.05 * x ** (1 / 3) + 2)); n = np.arange(1, N + 1)
    jn, jn1, yn, yn1 = spherical_jn(n, x), spherical_jn(n - 1, x), spherical_yn(n, x), spherical_yn(n - 1, x)
    psi, psi1, xi, xi1 = x * jn, x * jn1, x * (jn + 1j * yn), x * (jn1 + 1j * yn1)
    D = spherical_jn(n - 1, m * x) / spherical_jn(n, m * x) - n / (m * x)
    a = ((D / m + n / x) * psi - psi1) / ((D / m + n / x) * xi - xi1)
    b = ((m * D + n / x) * psi - psi1) / ((m * D + n / x) * xi - xi1)
    S1 = np.zeros_like(mu, complex); S2 = np.zeros_like(mu, complex); p0, p1 = np.zeros_like(mu), np.ones_like(mu)
    for k in range(1, N + 1):
        tau = k * mu * p1 - (k + 1) * p0; f = (2 * k + 1) / (k * (k + 1))
        S1 += f * (a[k - 1] * p1 + b[k - 1] * tau); S2 += f * (a[k - 1] * tau + b[k - 1] * p1)
        p0, p1 = p1, ((2 * k + 1) * mu * p1 - (k + 1) * p0) / k
    return (abs(S1) ** 2 + abs(S2) ** 2) / 2


@pytest.mark.parametrize("d_um,lam", [(20.0, 650), (65.0, 405), (100.0, 405)])
def test_large_particles_match_scipy_reference(d_um, lam):
    """Covers the 100 um end of the default library (x up to ~1040)."""
    n_med, n_p = 1.3431, 1.6338
    th = np.linspace(0, 180, 4501)
    x = np.pi * d_um * n_med / (lam / 1000)
    ref = _scipy_mie(x, n_p / n_med, np.cos(np.radians(th)))
    got = F.angular_profile(d_um, n_p, n_med, lam, th)
    r, g = ref / ref.mean(), got / got.mean()
    assert np.max(np.abs(r / g - 1)) < 1e-5


def test_coated_reduces_to_homogeneous():
    import miepython
    from mpscatlab import coated
    mu = np.cos(np.linspace(0, np.pi, 721))
    a, b = coated.coefficients(30.0, 50.0, 1.19, 1.19)
    S1, S2 = coated.amplitudes(a, b, mu); I = (abs(S1) ** 2 + abs(S2) ** 2) / 2
    ref = miepython.i_unpolarized(1.19, 50.0, mu, norm="qsca")
    assert np.max(np.abs(I / I.sum() / (ref / ref.sum()) - 1)) < 1e-6


def test_coated_vs_scattnlay():
    sc = pytest.importorskip("scattnlay")
    from mpscatlab import coated
    th = np.linspace(0, np.pi, 1001); mu = np.cos(th)
    for xc, xo, m1, m2 in [(1, 1.3, 1.19, 1.03), (150, 153, 1.19, 1.03), (300, 308, 1.19 + 1e-3j, 1.03 + 1e-2j)]:
        a, b = coated.coefficients(xc, xo, m1, m2); S1, S2 = coated.amplitudes(a, b, mu)
        r = sc.scattnlay(np.array([xc, xo]), np.array([m1, m2]), theta=th)
        I, I2 = abs(S1) ** 2 + abs(S2) ** 2, abs(r[-2]) ** 2 + abs(r[-1]) ** 2
        assert np.max(np.abs(I / I2 - 1)) < 1e-6
        assert abs(coated.efficiencies(xc, xo, m1, m2)[0] / r[1] - 1) < 1e-8
