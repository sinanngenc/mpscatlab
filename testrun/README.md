# Test run

    pip install .          # or: pip install .[fast] for numba acceleration
    python testrun/run_testrun.py

Runtime about 1.5 min on one CPU core (numba installed). Steps:

1. Train a small model (PE, PMMA, PS; 1-20 um; 405/450/520/650 nm; 0-180 deg, 0.2 deg pixels; 2 % noise) with conformal calibration.
2. Simulate the 12 particles in `input_particles.csv` (2 % noise) and invert them: diameter, 90 % interval, polymer and index group with prediction sets, mismatch flag. Output: `output/output_predictions.csv`.
3. Retrieve the size distribution of water droplets from measured F11(theta) at 488, 520 and 647 nm (`input_water_droplets/`, Granada-Amsterdam Light Scattering Database; cite Munoz et al., JQSRT 111 (2010) 187-196 and Munoz et al., JQSRT 331 (2025) 109252 when using these data). Output: `output/output_water_droplets.json`.
4. Apply the mismatch flag to polydisperse spheres and oblate spheroids computed from a subset of the T-matrix library (`input_tmatrix_subset/`, from doi:10.5281/zenodo.24417949, CC BY 4.0). Output: `output/output_tmatrix.json`.

The script compares `output/` with `expected_output/` (identical class decisions and flags, diameters within 2 %, flag fractions within 0.1) and prints PASSED. Small numerical differences across platforms and library versions are expected; the tolerances absorb them.
