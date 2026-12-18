"""Scattering by a coated (core-shell) sphere, MIT-licensed implementation.

Aden-Kerker solution in the form of Bohren & Huffman, Absorption and Scattering of Light by Small
Particles (Wiley, 1983), section 8.1, eq. (8.2): Mie coefficients a_n, b_n from Riccati-Bessel
functions psi_n(rho) = rho j_n(rho), chi_n(rho) = -rho y_n(rho), xi_n = psi_n - i chi_n, evaluated
with scipy.special for real or complex arguments. Intended for weakly absorbing shells and cores
(|Im m| x << 1 across the particle), the regime of hydrated organic films on polymer particles;
validated against scattnlay (Pena & Pal, Comput. Phys. Commun. 180, 2348 (2009)) in the tests.
"""
from __future__ import annotations

import numpy as np
from scipy.special import spherical_jn, spherical_yn


def _rb(n, z):
    """psi_n, psi_n', chi_n, chi_n' at z (n array, z scalar real or complex)."""
    j, jd = spherical_jn(n, z), spherical_jn(n, z, derivative=True)
    y, yd = spherical_yn(n, z), spherical_yn(n, z, derivative=True)
    return z * j, j + z * jd, -z * y, -(y + z * yd)


def coefficients(x_core, x_outer, m_core, m_shell):
    """Mie coefficients a_n, b_n (n = 1..N) of a coated sphere; m relative to the medium."""
    N = int(np.ceil(x_outer + 4.05 * x_outer ** (1 / 3) + 2))
    n = np.arange(1, N + 1)
    m1, m2, x, y = complex(m_core), complex(m_shell), float(x_core), float(x_outer)
    p1, p1d, _, _ = _rb(n, m1 * x)
    p2x, p2xd, c2x, c2xd = _rb(n, m2 * x)
    A = (m2 * p2x * p1d - m1 * p2xd * p1) / (m2 * c2x * p1d - m1 * c2xd * p1)
    B = (m2 * p1 * p2xd - m1 * p2x * p1d) / (m2 * c2xd * p1 - m1 * p1d * c2x)
    p2y, p2yd, c2y, c2yd = _rb(n, m2 * y)
    py, pyd, cy, cyd = _rb(n, y)
    xi, xid = py - 1j * cy, pyd - 1j * cyd
    a = (py * (p2yd - A * c2yd) - m2 * pyd * (p2y - A * c2y)) / (xi * (p2yd - A * c2yd) - m2 * xid * (p2y - A * c2y))
    b = (m2 * py * (p2yd - B * c2yd) - pyd * (p2y - B * c2y)) / (m2 * xi * (p2yd - B * c2yd) - xid * (p2y - B * c2y))
    return a, b


def amplitudes(a, b, mu):
    """S1, S2 at mu = cos(theta) from the coefficients (angular functions by recurrence)."""
    mu = np.asarray(mu, float)
    S1 = np.zeros_like(mu, complex); S2 = np.zeros_like(mu, complex)
    p0, p1 = np.zeros_like(mu), np.ones_like(mu)
    for k in range(1, len(a) + 1):
        tau = k * mu * p1 - (k + 1) * p0
        f = (2 * k + 1) / (k * (k + 1))
        S1 += f * (a[k - 1] * p1 + b[k - 1] * tau); S2 += f * (a[k - 1] * tau + b[k - 1] * p1)
        p0, p1 = p1, ((2 * k + 1) * mu * p1 - (k + 1) * p0) / k
    return S1, S2


def efficiencies(x_core, x_outer, m_core, m_shell):
    """(Q_ext, Q_sca) referred to the outer cross section."""
    a, b = coefficients(x_core, x_outer, m_core, m_shell)
    n = np.arange(1, len(a) + 1); y = float(x_outer)
    qext = 2 / y ** 2 * np.sum((2 * n + 1) * np.real(a + b))
    qsca = 2 / y ** 2 * np.sum((2 * n + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2))
    return float(qext), float(qsca)
