"""Compare the Rust port with the Python app, point by point.

  python tools/parity.py ref   NAME PRESET IMAGE.png OUT.json   # run the Python generator
  python tools/parity.py check RUST_BINARY IMAGE.png OUT.json   # run Rust and compare
"""
import json, re, subprocess, sys, tempfile, time
import numpy as np

if sys.argv[1] == "ref":
    from plottter.generators import GENERATORS
    from plottter.io.image_import import load_image, to_grayscale
    from plottter.models import Canvas
    name, preset, image, out = sys.argv[2:]
    if name == "Sketch":  # the port follows the numba path; its kernels also run as plain Python
        import plottter.generators.sketch.generator as sketch
        sketch._NUMBA_AVAILABLE = True
    g = GENERATORS[name]()
    params = {p.name: p.default for p in g.get_parameters()}
    if preset:
        params.update(next(p.params for p in g.get_presets() if p.name == preset))
    if g.category == "image" or g.uses_source_image:  # the app hands the picture to no others
        picture = load_image(image)
        params["_source_image"] = picture if g.uses_color_source else to_grayscale(picture)
    t = time.perf_counter()
    paths = g.generate(params, Canvas.from_preset("A4", margin=10.0))
    dt = time.perf_counter() - t
    json.dump({"name": name, "preset": preset, "seconds": dt, "paths": paths}, open(out, "w"))
else:
    binary, image, ref = sys.argv[2:]
    r = json.load(open(ref))
    with tempfile.NamedTemporaryFile(suffix=".svg") as f:
        cmd = [binary, "-g", r["name"], "--image", image, "-o", f.name, "--no-registration-marks"]
        log = subprocess.run(cmd + (["-p", r["preset"]] if r["preset"] else []), capture_output=True, text=True, check=True).stdout
        svg = open(f.name).read()
    secs = float(re.search(r"in ([\d.]+)s", log)[1])
    mine = [np.array([p.split(",") for p in m.split()], float) for m in re.findall(r'points="([^"]*)"', svg)]
    ref_paths = [np.array(p) for p in r["paths"] if len(p) >= 2]
    n_pts = lambda ps: sum(map(len, ps))
    same = [np.abs(a - b).max() for a, b in zip(mine, ref_paths) if len(a) == len(b)] if len(mine) == len(ref_paths) else []
    # Order-free check: distance from every Rust point to the nearest Python point.
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.vstack(ref_paths)).query(np.vstack(mine))
    print(f"{r['name'][:24]:24} {r['preset'][:20]:20} paths {len(ref_paths):6}/{len(mine):6} pts {n_pts(ref_paths):8}/{n_pts(mine):8} "
          f"| identical {100 * sum(e < 0.002 for e in same) / len(ref_paths):5.1f}% | nearest p99 {np.percentile(d, 99):.3f} mm "
          f"| {r['seconds']:7.2f}s -> {secs:.3f}s  x{r['seconds'] / max(secs, 1e-3):.0f}")
