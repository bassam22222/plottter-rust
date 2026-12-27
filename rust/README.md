<img src="assets/icon/plottter.svg" alt="" width="96" align="right">

# Plottter in Rust

A native rewrite of [Plottter](https://github.com/pywkt/plottter) by pywkt, which makes vector art for pen plotters. It opens
and saves the same `.plottter` projects as the Python app in the parent folder.

![The app with a picture split into four pens and a mask painted over it](docs/screenshot.png)

**On Ubuntu or Debian**, download the `.deb` from the
[releases](https://github.com/bassam22222/plottter-rust/releases) and open it, or run `sudo apt install ./plottter_*.deb`. For other
Linux systems there is a `.tar.gz`; `./install.sh` in it adds the app to your menu.

To build it yourself, you need [Rust](https://rustup.rs) 1.95 or newer and a C compiler. Maps also need `curl`, and sound files other than WAV need
`ffmpeg`.

```bash
cargo run --release                 # open the app
cargo run --release -- --help       # command line
cargo test --release
```

Developed and tested on Linux. It should build on Windows and macOS, but nobody has tried yet. Files have been compared
with the Python app's, not yet with a long run on a real plotter: check a drawing in the preview, and press Clip, before
you plot it.

Ported generators: Parametric Curves, Polar Curves, Modular Multiplication, Hatching,
Flow Image, Line Integral Convolution, Circular Scribble, Mosaic Hatching, Sketch,
XDoG, Coherent Lines (FDoG), Tonal Art Maps (TAM), Edge Detect, Contour Lines,
Hedcut, Stipple, Scanline Halftone, Dot Grid, Dot Grid Halftone, Voronoi / Delaunay, Flow Field,
Spiral, Concentric Rings, Geometric Grid, L-System / Fractal, Grid Pattern,
Penrose Tiling, Pixel Art, ASCII Art,
Text, Calligraphy, Audio Waveform, 3D Scene, Mesh Slicer,
Map, TurtleToy. That is all 36 of them.

`assets/generators.json` holds every generator's parameters and presets. Regenerate it with
`../.venv/bin/python tools/dump_schema.py assets/generators.json`. `tools/parity.py`
compares a ported generator with the Python original, point by point. Sketch is random by design,
so `tools/ink_similarity.py` compares where the ink lands instead.

Differences from the Python app:

- Sketch has a Random Seed; the original draws a different sketch on every run. It follows
  the original's numba code path. Without numba the original draws far fewer lines.
- Superpixel cells use a built-in SLIC, not compared with scikit-image yet.
- Contour Lines, FMM mode: contours follow what the original draws without scikit-image. With it,
  the original traces the travel-time field directly instead of an 8-bit copy.
- Stipple, single line: a different and shorter route through the same dots.
- Dot Grid and Geometric Grid: noise seeds repeat every 256. Above that the original's noise library reads
  unrelated memory.
- Voronoi / Delaunay: the frame around the cells is always complete. In the original, rounding
  drops random pieces of it.
- Spiral: Brightness, Contrast, Blur and Invert work; the original shows them but ignores them.
  Blur starts at 0 so that the presets still draw the same. As in the original, the spiral runs
  past the paper to reach the corners of the picture; press Clip (or pass `--clip`) before plotting.
- Pixel Art draws one layer per colour. Drawing again replaces the whole set and keeps hidden colours
  hidden; Clip, Optimize and Simplify work on the whole set. With Fit the grid stays on the page (the
  original fills the width and lets tall pictures run off the bottom, as Stretch does here).
- ASCII Art: Random rotation has a seed, so a drawing can be repeated.
- Auto contrast works on the colours before they become grey, as in the original.
- Text: accented letters that a font builds from parts (é, ñ) are drawn; the original leaves them out.
  Curves in the three Custom fonts are smooth. Only installed fonts can be used: the original downloads
  missing ones from Google Fonts.
- Text and Calligraphy: Arabic is joined up and runs from right to left, also mixed with Latin words. The bundled
  fonts have no Arabic letters, so single strokes are traced from the middle of Noto Naskh Arabic's.
- Calligraphy: letters are evenly spaced; the original shifts each one by half its width.
- Audio Waveform reads 24-bit WAV files too. Contour draws smooth level lines, as the original does with
  `scikit-image` installed. Formats other than WAV need `ffmpeg`, as in the original.

- 3D Scene: cones, cylinders and terrain hide lines with their real surface. The original treats them as
  boxes, which hides all or most of their own lines. Terrain, shards and shaded spheres can be hatched too.
  Hatching runs on across a flat side instead of restarting in every triangle, and leaves out triangles
  that the rest of the model hides. Lines that leave the page and come back are drawn whole.
- 3D layers: drawing one draws the others again, since they share a camera and hide each other.
  A model is scaled to fit when it is loaded; the original draws it in file units, usually far off the page.
- On the command line, `--param camera.azimuth=60` and so on set the camera.

- Map: the requested area fills the page. In the original, one long road that leaves the area can shrink the map to
  a seventh; Frame: All data does the same here. Outlines of islands and courtyards are drawn too. Arabic names are
  written properly, and names in letters that no bundled font has fall back to English. Downloads go through `curl`
  and are kept in `~/.plottter/maps`, where the Python app finds them as well. All streets gets its own copy; the
  original shows the standard streets again if those were downloaded before.

- TurtleToy runs sketches in QuickJS, like the original (`rquickjs`). The time limit also covers code outside `walk()`,
  where the original hangs on an endless loop, and memory is limited. Mistakes are reported with their line number.
  A choice between numbers stays a number; the original turns it into text. On the command line, `--param sides=8`
  sets a variable of the sketch.

- Separate: CMYK layers draw where there is ink. The original draws them where there is none, so black areas get no
  black lines. One layer can be drawn again with another generator, also after opening the project later (with the
  picture loaded). `--separate K-Means --colors 4` does the same on the command line.
- Mask: lines are cut exactly at the edge; the original drops or keeps whole stretches between two points, so a long
  straight line can cross a mask uncut. The brush marks the whole circle it shows and has no hardness, which made the
  original's mark far smaller. Grow and shrink keep round corners round. Only saved masks are stored in the project.
- Tools: they show their work on the page while you change settings. Merge joins lines at either end; the original's menu
  only looks from the end of a line. Offset draws the edge of a line once: for lines that cross themselves the original
  draws much more, and for closed shapes "left" gives both sides. Left and right are as seen on the page (the original has
  them the other way round). Taper also works on straight lines. On the command line: `--tool "Offset,distance_mm=1"`.
- Mural export writes the same files. It says so in the window when the drawing is out of the plotter's reach.
- Not ported: AI features, direct AxiDraw control and plugins.

Projects, pictures, models and sounds from others are treated as untrusted: `src/hostile.rs` feeds the app damaged and
malicious ones (`ROUNDS=3000 cargo test --release hostile` for more of them). Sketches run in QuickJS without access to
files or the network, with limits on time and memory.

Where the bundled fonts come from, and their licences: `assets/fonts/SOURCES.md`.

## Contributing

Changes are welcome. Fork the repository, make a branch, and open a pull request.

- `src/generators/` has one file per generator; `src/generators.rs` lists them. `src/app.rs` is the interface.
- Run `cargo test --release` before you send a change. Every preset of every generator is drawn there.
- [ROADMAP.md](ROADMAP.md) says what comes next.
- Good places to start: what is listed above as not ported, trying the app on Windows or macOS, and plotting with it.

## Licence

[MIT](LICENSE). The original app states the same licence in its README. The fonts have licences of their own, listed in
[`assets/fonts/SOURCES.md`](assets/fonts/SOURCES.md).
