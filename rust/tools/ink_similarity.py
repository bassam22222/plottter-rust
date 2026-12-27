"""Compare drawings that are random by design (Sketch): ink per 5 mm cell and stroke statistics.

  python tools/ink_similarity.py RUST_BINARY IMAGE.png REF_A.json REF_B.json   # two Python runs of the same preset

The Python-vs-Python correlation is the best score the port can be expected to reach.
"""
import json, re, subprocess, sys, tempfile
import numpy as np

binary, image, a, b = sys.argv[1:]
a, b = json.load(open(a)), json.load(open(b))


def rust(seed):
    with tempfile.NamedTemporaryFile(suffix=".svg") as f:
        cmd = [binary, "-g", a["name"], "--image", image, "-o", f.name, "--no-registration-marks", "--param", f"seed={seed}"]
        log = subprocess.run(cmd + (["-p", a["preset"]] if a["preset"] else []), capture_output=True, text=True, check=True).stdout
        svg = open(f.name).read()
    paths = [[tuple(map(float, p.split(","))) for p in m.split()] for m in re.findall(r'points="([^"]*)"', svg)]
    return paths, float(re.search(r"in ([\d.]+)s", log)[1])


def stats(paths):
    seg = np.vstack([np.hstack([np.array(p[:-1]), np.array(p[1:])]) for p in paths if len(p) > 1])
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    n = np.maximum(1, np.ceil(length / 0.5).astype(int))
    i = np.repeat(np.arange(len(seg)), n)
    t = (np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[i]
    pts = seg[i, :2] + (seg[i, 2:] - seg[i, :2]) * t[:, None]
    ink, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=(60, 42), range=((0, 300), (0, 210)), weights=(length / n)[i])
    return ink, f"paths {len(paths):5} segments {len(seg):6} ink {length.sum() / 1000:6.1f} m  mean stroke {length.mean():.2f} mm"


(r1, t1), (r2, _) = rust(1), rust(2)
runs = {"python A": a["paths"], "python B": b["paths"], "rust 1": r1, "rust 2": r2}
ink = {}
print(f"== {a['name']} / {a['preset'] or 'defaults'}: {a['seconds']:.1f}s -> {t1:.3f}s")
for k, p in runs.items():
    ink[k], text = stats(p)
    print(f"   {k:9} {text}")
corr = lambda p, q: np.corrcoef(ink[p].ravel(), ink[q].ravel())[0, 1]
print(f"   ink map correlation: python/python {corr('python A', 'python B'):.3f}  python/rust {corr('python A', 'rust 1'):.3f}  rust/rust {corr('rust 1', 'rust 2'):.3f}")
