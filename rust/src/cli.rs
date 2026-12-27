//! Headless mode, with the Python app's flags plus `--image`, `--clip` and `--optimize`.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::time::Instant;

use serde_json::Value;

use crate::export::{Format, Settings, export};
use crate::generators::{CATALOGUE, Ctx, Values, find, scene3d, turtletoy};
use crate::model::{Canvas, Layer, Project};
use crate::{optimize, raster::Colour, separate, tools};

const HELP: &str = "\
Plottter - vector art for pen plotters

  plottter                          open the app
  plottter FILE.plottter            open a project
  plottter --list-generators
  plottter --list-presets NAME
  plottter --generator NAME --output FILE [options]

Options:
  --preset NAME        start from a preset
  --param name=value   override a parameter (repeatable)
  --param camera.name=value
                       azimuth, elevation, distance, look_at_x, look_at_y, look_at_z,
                       fov or projection of the camera for 3D generators
  --image FILE         source image for image generators
  --separate METHOD    draw one layer per colour: K-Means, Luminance, RGB or CMYK
  --colors N           how many colours or brightness bands (default 3)
  --paper SIZE         A4 (default), A3, A2, A1, A0, Letter, Legal
  --margin MM          page margin (default 10)
  --output FILE        a .plottter name saves an editable project
  --format FMT         svg (default), hpgl, gcode, mural
  --pin-distance MM    between the pins of a mural plotter (default 1025)
  --layer-color HEX    pen colour (default #000000)
  --stroke-width MM    SVG stroke width (default 0.3)
  --no-registration-marks
  --tool NAME[,setting=value...]
                       rework the lines (repeatable, in this order): Merge, Weld,
                       Remove short, Smooth, Offset, Taper, Dots, Several strokes, Broad nib
  --clip               cut off everything outside the page margins
  --optimize           shorten pen-up travel before exporting";

/// "Offset,distance_mm=1,sides=Both"
fn parse_tool(text: &str) -> Result<(&'static tools::Tool, Values), String> {
    let mut parts = text.split(',');
    let name = parts.next().unwrap_or_default().trim();
    let tool = tools::find(name).ok_or(format!("Unknown tool '{name}'"))?;
    let mut values = tool.defaults();
    for part in parts {
        let (k, v) = part.split_once('=').map(|(k, v)| (k.trim(), v.trim())).ok_or(format!("Expected setting=value, got '{part}'"))?;
        let p = tool.params.iter().find(|p| p.name == k).ok_or_else(|| {
            let all: Vec<_> = tool.params.iter().map(|p| p.name.as_str()).collect();
            format!("{} has no setting '{k}'. It has: {}", tool.name, all.join(", "))
        })?;
        let value = match p.kind.as_str() {
            "BoolParam" => v.parse::<bool>().ok().map(Value::from),
            "ChoiceParam" => p.choices.iter().find(|c| c.eq_ignore_ascii_case(v)).map(|c| c.as_str().into()),
            _ => v.parse::<f64>().ok().filter(|n| (p.min..=p.max).contains(n)).map(Value::from),
        };
        let allowed = || if p.choices.is_empty() { format!("{} to {}", p.min, p.max) } else { p.choices.join(", ") };
        values.insert(k.into(), value.ok_or_else(|| format!("'{v}' is not possible for {k} ({})", allowed()))?);
    }
    Ok((tool, values))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut it = args.iter();
    let (mut name, mut preset, mut output, mut image) = (None, None, None, None);
    let (mut paper, mut margin, mut format, mut color) = ("A4".to_string(), 10.0, Format::Svg, "#000000".to_string());
    let mut reworks = Vec::new();
    let (mut separation, mut colors) = (None, 3);
    let (mut params, mut marks, mut clip, mut shorten, mut settings) = (Vec::new(), true, false, false, Settings::default());
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--list-generators" => {
                for g in CATALOGUE.iter() {
                    println!("[{}] {}{}", g.category, g.name, if g.run.is_some() { "" } else { "  (not ported yet)" });
                }
                return Ok(());
            }
            "--list-presets" => {
                let n = val()?;
                let g = find(&n).ok_or(format!("Unknown generator '{n}'"))?;
                g.presets.iter().for_each(|p| println!("{}", p.name));
                return Ok(());
            }
            "-g" | "--generator" => name = Some(val()?),
            "-p" | "--preset" => preset = Some(val()?),
            "-o" | "--output" => output = Some(val()?),
            "--image" => image = Some(val()?),
            "--separate" => separation = Some(val()?),
            "--colors" => colors = val()?.parse().map_err(|_| "--colors must be a whole number")?,
            "--param" => params.push(val()?),
            "--paper" => paper = val()?,
            "--margin" => margin = val()?.parse().map_err(|_| "--margin must be a number")?,
            "--layer-color" => color = val()?,
            "--stroke-width" => settings.stroke_width = val()?.parse().map_err(|_| "--stroke-width must be a number")?,
            "--no-registration-marks" => marks = false,
            "--pin-distance" => {
                let d = val()?.parse().ok().filter(|d| (100.0..=5000.0).contains(d));
                settings.pin_distance = d.ok_or("--pin-distance must be a number from 100 to 5000")?;
            }
            "--tool" => reworks.push(parse_tool(&val()?)?),
            "--clip" => clip = true,
            "--optimize" => shorten = true,
            "-f" | "--format" => {
                format = match val()?.as_str() {
                    "svg" => Format::Svg,
                    "hpgl" => Format::Hpgl,
                    "gcode" => Format::Gcode,
                    "mural" => Format::Mural,
                    o => return Err(format!("Unknown format '{o}'")),
                }
            }
            _ => return Err(format!("Unknown option '{a}' (see --help)")),
        }
    }
    let name = name.ok_or("--generator is required (see --help)")?;
    let output = output.ok_or("--output is required")?;
    let g = find(&name).ok_or(format!("Unknown generator '{name}'"))?;
    let run = g.run.ok_or(format!("'{}' has not been ported yet", g.name))?;
    let mut values = g.defaults();
    let chosen = preset.clone();
    if let Some(p) = preset {
        let p = g.presets.iter().find(|q| q.name.eq_ignore_ascii_case(&p)).ok_or(format!("Unknown preset '{p}'"))?;
        values.extend(p.params.clone());
    }
    let mut camera = scene3d::default_camera();
    for p in params {
        let (k, v) = p.split_once('=').ok_or(format!("Expected name=value, got '{p}'"))?;
        let v = v.trim();
        if let Some(k) = k.trim().strip_prefix("camera.") {
            camera.insert(k.into(), v.parse::<f64>().map_or(v.into(), Value::from));
            continue;
        }
        let is_text = g.params.iter().any(|q| q.name == k.trim() && !["BoolParam", "FloatParam", "IntParam"].contains(&q.kind.as_str()));
        let parsed = match v.to_ascii_lowercase().as_str() {
            _ if is_text => v.into(),
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => match v.parse::<f64>() {
                Ok(n) if n.is_finite() => n.into(),
                _ => v.into(),
            },
        };
        // A variable of the sketch itself.
        if g.name == "TurtleToy" && g.params.iter().all(|q| q.name != k.trim()) {
            let changed = values.entry(turtletoy::OVERRIDES).or_insert_with(|| Values::new().into());
            changed.as_object_mut().expect("made here").insert(k.trim().into(), if parsed.is_number() { parsed } else { v.into() });
            continue;
        }
        values.insert(k.trim().into(), parsed);
    }
    let canvas = Canvas::from_preset(&paper, margin).ok_or(format!("Unknown paper size '{paper}'"))?;
    let image = image.map(|p| Colour::load(Path::new(&p)).map_err(|e| format!("{p}: {e}"))).transpose()?;
    let cancel = AtomicBool::new(false);
    let mut given = values.clone();
    if scene3d::uses_camera(&g.name, &values) {
        given.insert(scene3d::CAMERA.into(), camera.clone().into());
    }
    let t = Instant::now();
    let note = Mutex::default();
    let grey = image.as_ref().map(Colour::grey);
    let ctx = Ctx { values: &given, canvas: &canvas, image: grey.as_ref(), colour: image.as_ref(), cancel: &cancel, progress: &AtomicU32::new(0), note: &note };
    let method = separation.map(|m| separate::METHODS.into_iter().find(|n| n.eq_ignore_ascii_case(&m)).ok_or(format!("Unknown separation '{m}'"))).transpose()?;
    let mut layers = match g.layers {
        _ if method.is_some() => {
            let preset = g.presets.iter().find(|p| chosen.as_ref().is_some_and(|c| p.name.eq_ignore_ascii_case(c))).map(|p| p.name.clone());
            let s = separate::Settings { method: method.unwrap().into(), count: colors, generator: g.name.clone(), preset, ..Default::default() };
            separate::layers(&ctx, image.as_ref().ok_or("--separate needs --image")?, &s, None)?
        }
        Some(layers) => layers(&ctx)?,
        None => vec![Layer { paths: Arc::new(run(&ctx)?), ..Layer::new("Layer 1", color) }],
    };
    let count = |layers: &[Layer]| layers.iter().map(|l| l.paths.len()).sum::<usize>();
    println!(
        "{}: {} paths, {} points in {:.3}s",
        g.name,
        count(&layers),
        layers.iter().flat_map(|l| l.paths.iter()).map(Vec::len).sum::<usize>(),
        t.elapsed().as_secs_f64()
    );
    let note = note.into_inner().unwrap();
    if !note.is_empty() {
        eprintln!("{note}");
    }
    for (tool, values) in &reworks {
        let t = Instant::now();
        layers.iter_mut().for_each(|l| l.paths = Arc::new(tool.run(&l.paths, values)));
        println!("{}: {} paths in {:.3}s", tool.name, count(&layers), t.elapsed().as_secs_f64());
    }
    if clip {
        layers.iter_mut().for_each(|l| l.paths = Arc::new(optimize::clip(&l.paths, canvas.drawing_area())));
        println!("Clipped to the margins: {} paths", count(&layers));
    }
    if shorten {
        let travel = |layers: &[Layer]| layers.iter().map(|l| optimize::travel(&l.paths)).sum::<f64>();
        let (t, before) = (Instant::now(), travel(&layers));
        layers.iter_mut().for_each(|l| l.paths = Arc::new(optimize::optimize(&l.paths, &cancel, |_| ())));
        println!("Pen-up travel: {before:.0} mm -> {:.0} mm in {:.3}s", travel(&layers), t.elapsed().as_secs_f64());
    }
    if method.is_none() {
        g.sign(&mut layers, &values);
    }
    let mut project = Project { canvas: canvas.clone(), layers, registration_marks: marks, ..Project::default() };
    if g.category == "3d" {
        project.metadata.insert("scene3d_camera".into(), camera.into());
    }
    if output.ends_with(".plottter") {
        project.save(Path::new(&output))?;
        println!("Wrote {output}");
        return Ok(());
    }
    if let Some(trouble) = crate::export::mural_trouble(&project, &settings).filter(|_| format == Format::Mural) {
        eprintln!("Warning: {trouble}");
    }
    for f in export(&project, format, Path::new(&output), &settings)? {
        println!("Wrote {}", f.display());
    }
    Ok(())
}
