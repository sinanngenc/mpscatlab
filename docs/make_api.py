"""Generate docs/API.md from the package docstrings (python docs/make_api.py)."""
import importlib, inspect, os

MODS = ["materials", "forward", "coated", "library", "pipeline", "inverse", "fit", "ensemble", "spheroid", "cli"]
out = ["# MPScatLab API reference", "", "Generated from docstrings by docs/make_api.py.", ""]
for name in MODS:
    m = importlib.import_module(f"mpscatlab.{name}")
    out += [f"## mpscatlab.{name}", "", inspect.getdoc(m) or "", ""]
    for n, obj in inspect.getmembers(m):
        if n.startswith("_") or getattr(obj, "__module__", None) != m.__name__:
            continue
        if inspect.isclass(obj) or inspect.isfunction(obj):
            try:
                sig = str(inspect.signature(obj))
                sig = __import__("re").sub(r"array\(\[[^\]]*\]\)", "DEFAULT_ANGLES", sig.replace("\n", " "))
            except (TypeError, ValueError):
                sig = "(...)"
            out += [f"### `{n}{sig}`", "", inspect.getdoc(obj) or "(no docstring)", ""]
            if inspect.isclass(obj):
                for mn, meth in inspect.getmembers(obj, inspect.isfunction):
                    if not mn.startswith("_") and meth.__qualname__.startswith(obj.__name__):
                        out += [f"- `{n}.{mn}{inspect.signature(meth)}`: {(inspect.getdoc(meth) or '').splitlines()[0] if inspect.getdoc(meth) else ''}"]
                out += [""]
open(os.path.join(os.path.dirname(__file__), "API.md"), "w").write("\n".join(out))
print("written", sum(1 for l in out if l.startswith("### ")), "entries")
