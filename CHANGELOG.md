# Changelog

## 0.14.1 (2026-12-18)
Graphical interface and library loading; no change to the numerical engine or to any result.
- GUI: the window fits the available screen area and the tabs scroll on small screens.
- GUI: labels of the optical-setup panel sit next to their fields; compact plot toolbar; sharp rendering on
  high-density (Retina) displays.
- GUI: the forward-model tab recomputes automatically when an input changes.
- GUI: clearer messages for shapes that need a T-matrix library.
- `spheroid.load` reads whichever materials a library folder holds (for example the test-run subset in
  `testrun/input_tmatrix_subset`).

## 0.14.0 (2026-12-18)
First public release, accompanying the Computer Physics Communications submission.
