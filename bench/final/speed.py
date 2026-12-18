"""S14: timing of the engine's operations (run on an otherwise idle machine; hardware recorded).

Forward Mie profile (4501 angles, one wavelength, Gaussian CV with 9 nodes) vs diameter, with and
without the numba JIT; core-shell profile; training a model with the default pipeline (scaled from a
timed subset); ML prediction per particle; ensemble kernel build and inversion; classical fit per
particle (from S13).
"""
import json, os, platform, subprocess, sys, time
import numpy as np
from bench.final.common import save, OUT


def _forward_times(label):
    code = r"""
import time, json, numpy as np
from mpscatlab import forward as F
th = F.DEFAULT_ANGLES; r = {}
F.angular_profile(1.0, 1.59, 1.335, 520, th, cv=0.03)
for d in (0.1, 1, 10, 100):
    t = time.perf_counter(); n = 0
    while time.perf_counter() - t < 2.0:
        F.angular_profile(d, 1.59, 1.335, 520, th, cv=0.03); n += 1
    r[str(d)] = (time.perf_counter() - t) / n
t = time.perf_counter(); F.coated_profile(10, 0.3, 1.59, 1.38, 1.335, 520, th, cv=0.03); r["coated_10um"] = time.perf_counter() - t
print(json.dumps(r))
"""
    env = dict(os.environ, MIEPYTHON_USE_JIT="1" if label == "jit" else "0")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def run():
    from mpscatlab import ensemble, pipeline
    res = {"hardware": {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(), "python": platform.python_version()},
           "forward_s_per_profile": {"jit": _forward_times("jit"), "pure_python": _forward_times("nojit")}}
    t = time.time()
    m = pipeline.train(n_train=30, n_submicron=20, n_cal=10)   # 7 polymers, a tenth of the default library
    sub = time.time() - t
    res["train_subset_s"] = {"n_particles": 7 * 60, "seconds": sub, "estimated_default_s": sub * 10}
    t = time.time(); K = ensemble.build_kernel(("PS",)); res["ensemble_kernel_build_s"] = time.time() - t
    d = np.geomspace(1, 10, 40); y = ensemble.fine_profiles("PS", d).mean(0).reshape(4, -1)
    t = time.time(); ensemble.invert(y, K); res["ensemble_invert_s"] = time.time() - t
    for name, key in (("S1_headline", ("fit_s", "predict_ms")),):
        f = os.path.join(OUT, name + ".json")
        if os.path.exists(f):
            r = json.load(open(f)); res["inverter_fit_s"], res["inverter_predict_ms"] = r[key[0]], r[key[1]]
    f = os.path.join(OUT, "S13_classical.json")
    if os.path.exists(f):
        r = json.load(open(f)); res["classical_fit_mean_s"], res["classical_fit_median_s"] = r["fit"]["mean_s"], r["fit"]["median_s"]
    save("S14_speed", res)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    run()
