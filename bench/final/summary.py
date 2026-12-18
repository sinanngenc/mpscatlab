"""Build bench/results/final/SUMMARY.md from the study JSON files (missing studies are listed)."""
import json, os
from bench.final.common import OUT, CONFIG

pc = lambda v: "-" if v is None else f"{100 * v:.1f} %"
pc2 = lambda v: "-" if v is None else f"{100 * v:.2f} %"


def _load(n):
    f = os.path.join(OUT, f"{n}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def _row(name, r):
    return (f"| {name} | {pc2(r.get('median_err'))} | {pc(r.get('p90_err'))} | {pc(r.get('flag'))} | {pc(r.get('coverage'))} | "
            f"{pc(r.get('coverage_unflagged'))} | {pc(r.get('polymer_acc'))} | {pc(r.get('group_acc'))} |")


HDR = "| Set | Median size err | p90 | Flag | 90 % interval cov. | cov. unflagged | Polymer acc. | Group acc. |\n|---|---|---|---|---|---|---|---|"


def write():
    L = ["# Final-configuration results", "", "Configuration: " + json.dumps({k: v for k, v in CONFIG.items()}), ""]
    missing = []
    for v, title in (("", "S1 headline"), ("_k3e-04", "S1k headline, absorption-aware library")):
        r = _load("S1_headline" + v)
        if r is None:
            missing.append(title); continue
        L += [f"## {title}", "", f"5 seeds; mean [95 % bootstrap CI]. Fit {r['fit_s']:.0f} s, predict {r['predict_ms']:.2f} ms/particle. "
              f"ECE polymer {r['ece']['material'][0]:.3f}, group {r['ece']['group'][0]:.3f}.", "",
              "| Subset | Median err | p90 | Flag | Cov. | Cov. unfl. | Polymer | Group | Group set cov./size | Polymer set cov./size |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k in ("all", "0.1-1", "1-10", "10-100"):
            s = r[k]; f = lambda a, p=pc: f"{p(s[a][0])} [{p(s[a][1])}, {p(s[a][2])}]"
            L.append(f"| {k} | {f('median_err', pc2)} | {pc(s['p90_err'][0])} | {pc(s['flag'][0])} | {pc(s['coverage'][0])} | "
                     f"{pc(s['coverage_unflagged'][0])} | {pc(s['polymer_acc'][0])} | {f('group_acc')} | "
                     f"{pc(s['group_set_cov'][0])} / {s['group_set_size'][0]:.2f} | {pc(s['polymer_set_cov'][0])} / {s['polymer_set_size'][0]:.2f} |")
        L += ["", "Selective prediction (accept lowest mismatch scores):", "", "| Retained | Median err | p90 | Cov. | Polymer | Group |", "|---|---|---|---|---|---|"]
        L += [f"| {pc(c['retained'])} | {pc2(c['median_err'])} | {pc(c['p90_err'])} | {pc(c['coverage'])} | {pc(c['polymer_acc'])} | {pc(c['group_acc'])} |"
              for c in r["selective"]]
        L += ["", "Conditional coverage per polymer (coverage / unflagged / polymer set / group set; median err; flag):", ""]
        L += [f"- {m}: {pc(v['coverage'])} / {pc(v['coverage_unflagged'])} / {pc(v['polymer_set_cov'])} / {pc(v['group_set_cov'])}; "
              f"{pc2(v['median_err'])}; {pc(v['flag'])}" for m, v in r.get("by_polymer", {}).items()]
        L += ["", "Coverage by |index offset| / band half-width: " + ", ".join(f"{k}: {pc(v)}" for k, v in r.get("by_band_position", {}).items())]
        cm = r["confusion"]; L += ["", "Confusion (rows true, columns predicted, 5 seeds): " + ", ".join(cm["labels"]), ""]
        L += ["    " + " ".join(f"{x:4d}" for x in row) for row in cm["counts_5seeds"]] + [""]
    r = _load("S2_ood")
    if r:
        L += ["## S2 out of distribution", "", HDR]
        for k, v in r.items():
            if k in ("config", "remedies") or not isinstance(v, dict):
                continue
            if "median_err" in v:
                L.append(_row(k, v))
            elif k.startswith("range"):
                L.append(f"| {k} | {pc2(v['median_err'])} | | flag {pc(v['flag'])} (edge {pc(v['size_edge'])}, mismatch {pc(v['mismatch_only'])}) | | | | |")
            else:
                L += [_row(f"{k} {a}", b) for a, b in v.items()]
        L += ["", "Remedies:", "", HDR] + [_row(k, v) for k, v in r["remedies"].items()] + [""]
    else:
        missing.append("S2")
    simple = {"S3_angles": "S3 angular window (theta_min-theta_max)", "S6_pixels": "S6 pixel size"}
    for n, t in simple.items():
        r = _load(n)
        if r is None:
            missing.append(t); continue
        L += [f"## {t}", "", HDR] + [_row(k, v) for k, v in r.items() if k != "config"]
        L += ["", "Per decade median size error / group accuracy:", ""]
        L += [f"- {k}: " + "; ".join(f"{a}: {pc2(v[a]['median_err'])} / {pc(v[a]['group_acc'])}" for a in ("0.1-1", "1-10", "10-100") if a in v)
              for k, v in r.items() if k != "config"] + [""]
    r = _load("S4_detector")
    if r:
        L += ["## S4 noise and detector", "", "Noise sweep, matched training:", "", HDR] + [_row(k, v) for k, v in r["snr_matched"].items()]
        L += ["", "Noise sweep, 2 % model:", "", HDR] + [_row(k, v) for k, v in r["snr_default_model"].items()]
        for mn, d in r["camera"].items():
            L += ["", f"Camera model, {mn}:", "", HDR] + [_row(k, v) for k, v in d.items()]
        L.append("")
    else:
        missing.append("S4")
    r = _load("S5_ablation")
    if r:
        L += ["## S5 ablation (2 seeds)", "", "| Group | Choice | Median err | p90 | Polymer | Group | Group <1 um | Flag | Cov. | Fit s | ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {x['group']} | {x['name']} | {pc2(x['median_err'])} | {pc(x['p90_err'])} | {pc(x['polymer_acc'])} | {pc(x['group_acc'])} | "
              f"{pc(x['group_acc_submicron'])} | {pc(x['flag'])} | {pc(x['coverage'])} | {x['fit_s']:.0f} | {x['predict_ms']:.2f} |" for x in r["runs"]] + [""]
    else:
        missing.append("S5")
    r = _load("S7_absorb_coat")
    if r:
        L += ["## S7 absorption and coatings"]
        for mn, d in r.items():
            if mn == "config":
                continue
            L += ["", mn, "", HDR] + [_row(k, v) for k, v in d.items()]
            L += [f"- {k}: error vs outer diameter {pc2(v['median_err_vs_outer'])}" for k, v in d.items() if "median_err_vs_outer" in v]
        L.append("")
    else:
        missing.append("S7")
    for n in ("S9_shapes", "S10_index", "S11_submicron", "S11a_crb", "S12_ensemble", "S13_classical", "S14_speed"):
        r = _load(n)
        if r is None:
            missing.append(n); continue
        r.pop("config", None)
        if n == "S11_submicron":
            for v in r.values():
                v.pop("runs", None)
        L += [f"## {n}", "", "```", json.dumps(r, indent=1)[:12000], "```", ""]
    L += ["## Not yet run", ""] + [f"- {m}" for m in missing]
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(L))
    print("SUMMARY.md written; missing:", missing)


if __name__ == "__main__":
    write()
