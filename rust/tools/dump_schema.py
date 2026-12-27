"""Dump every generator's parameters and presets from the Python app to JSON."""
import dataclasses, json, sys
from plottter.generators import GENERATORS

out = []
for name, cls in GENERATORS.items():
    g = cls()
    params = [{"type": type(p).__name__, **dataclasses.asdict(p)} for p in g.get_parameters()]
    presets = [dataclasses.asdict(p) for p in g.get_presets()]
    out.append({"name": name, "category": cls.category, "uses_image": cls.uses_source_image,
                "params": params, "presets": presets})
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1, default=str)
print(len(out), "generators", sum(len(g["params"]) for g in out), "params", sum(len(g["presets"]) for g in out), "presets")
