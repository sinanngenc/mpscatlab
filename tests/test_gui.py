"""Headless smoke test of the GUI (offscreen Qt platform)."""
import os

import numpy as np
import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("matplotlib")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    from PyQt5.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_gui_tabs(app, tmp_path):
    from mpscatlab import ensemble, gui, pipeline
    w = gui.Main()
    w.settings.preset.setCurrentText("Custom"); w.settings.tmax.setValue(180); w.settings.step.setValue(0.5)
    # forward tab
    w.fwd.d.setValue(3.0); w.fwd.compute()
    th, data = w.fwd.last
    assert len(th) == 361 and len(data) == 4 and "n(PS)" in w.fwd.info.text()
    gui.save_csv(tmp_path / "p.csv", th, data)
    th2, data2 = gui.load_csv(tmp_path / "p.csv")
    assert np.allclose(th2, th) and np.allclose(data2[520.0], data[520.0], rtol=1e-6)
    # inverse tab: a small model through the same pipeline as the paper
    m = pipeline.train(materials_list=("PS", "PMMA"), theta_max_deg=180, step_deg=0.5, pixel_deg=1.0, d_range_um=(1, 10),
                       n_train=40, n_cal=30, n_components=20)
    m.info["index_model"] = None
    w.inv.trained(m)
    assert "PS, PMMA" in w.inv.out.toPlainText()
    w.inv.tmat.setCurrentText("PS"); w.inv.td.setValue(4.0); w.inv.simulate()
    txt = w.inv.out.toPlainText()
    assert "90 % interval" in txt and "polymer set" in txt and "Mismatch score" in txt
    w.inv.analyze(th, np.array([data[l] for l in gui.WAVELENGTHS]), "file")      # measured grid -> pixels
    assert "Diameter" in w.inv.out.toPlainText()
    # ensemble tab
    w.ens.pixel.setValue(1.0)
    k = ensemble.build_kernel(("PS",), d_range_um=(0.5, 20), n_sizes=30, angles_deg=np.linspace(0, 180, 361), bin_factor=2,
                              fine_step=0.02)
    w.ens.built(k); w.ens.med.setValue(3.0); w.ens.sg.setValue(1.4); w.ens.simulate()
    assert "Dv50" in w.ens.out.text()
    w.close()
