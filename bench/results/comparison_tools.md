# Comparison with existing open scattering tools (verified features only)

Legend: yes / no / "n.r." = not reported in the cited documentation or paper (not checked further).

| Tool | Language | Forward model | Particle shapes | Inverse problem | Machine learning | Uncertainty / OOD flag | Material library | GUI | Source checked |
|---|---|---|---|---|---|---|---|---|---|
| miepython | Python | Mie (angular intensities, Mueller) | spheres | no | no | no | no | n.r. | miepython docs (MIT, optional numba JIT) |
| PyMieScatt | Python | Mie, coated spheres, size distributions | spheres, coated spheres | complex index from optical coefficients at known or assumed size | no | solution regions within measurement error bounds | no | no (plotting) | Sumlin et al., JQSRT 205, 127-134 (2018); GitHub README (MIT) |
| PyMieLab | Python | Mie, far and near field | spheres, coated spheres | no (forward only) | no | no | yes (370 materials) | yes (Qt) | Heliyon 8, e11469 (2022), PMC9660733; licence not named in the paper |
| SMARTIES | MATLAB | T-matrix (EBCM) | spheroids | no | no | no | no | no | Somerville et al., JQSRT (2016), arXiv:1511.00798 |
| PySphLab | Python | T-matrix, far and near field | spheroids | no | no | no | yes (398 materials) | yes | Zheng et al., Appl. Phys. A 132, 696 (2026) |
| pytmatrix | Python | T-matrix (Mishchenko core) | rotationally symmetric | no | no | no | n.r. | no | Leinonen, Opt. Express 22, 1655 (2014); PyPI (MIT) |
| CATCH | Python (PyTorch) | Lorenz-Mie holograms | spheres | position, radius, index from in-line holograms | yes (CNN) | ambiguity spread among near-degenerate fit solutions; rule-of-thumb quality flags (SNR, saturation, outside prior); no calibrated intervals | no | no | Altman & Grier, Soft Matter 19, 3002 (2023); github.com/laltman2/CATCH README, Dec 2026 (MIT) |
| MPScatLab (this work) | Python | Mie, coated spheres, size distributions; precomputed T-matrix libraries | spheres, coated spheres; spheroids, Chebyshev particles, short cylinders (libraries) | size, polymer and index group, n(lambda), size distribution and known-component fractions from multi-wavelength angular profiles | yes | mismatch flag with calibrated false-alarm rate, shape diagnostic, conformal intervals and prediction sets with measured coverage | yes (polymers with index bands; water, seawater, air) | yes | this work |

Checked 17 Dec 2026: PyMieLab paper (forward only, coated spheres, GUI, 370-material database; no licence named),
PyMieScatt README (MIT; inverse for complex m), CATCH repository README (MIT; ambiguity spreads and quality flags,
added after the 2023 paper). CATCH works on holograms, not angular profiles; its quality flags are rules of thumb
calibrated on simulated scenes, not intervals with stated coverage. Re-read every "no" at submission time.
