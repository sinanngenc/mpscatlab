"""Per-particle predictions of the final model (seed 0) on the test set, for the paper figures."""
import numpy as np, os
from bench.final.common import data, inverter, OUT
from bench.common import feats_pixel
from mpscatlab import materials as M

def run():
    Zte, Dte, Mte, _, _ = data("test"); rng = np.random.default_rng(1900)
    inv = inverter(rng, seed=0); X = feats_pixel(Zte, rng); p = inv.predict(X); ms, gs = inv.prediction_sets(X)
    np.savez(os.path.join(OUT, "F_seed0_predictions.npz"), d=Dte, mat=Mte, dp=p.diameter_um, lo=p.d_low, hi=p.d_high,
             pm=p.material, grp=p.index_group, true_grp=np.array([M.group_of(m) for m in Mte]), score=p.mismatch_score,
             flag=p.flagged, gset=np.array([len(s) for s in gs]), mset=np.array([len(s) for s in ms]))

if __name__ == "__main__":
    run()
