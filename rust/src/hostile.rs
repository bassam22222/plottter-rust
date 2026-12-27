//! Files made to do harm, or just broken: nothing in them may crash the app or use up the memory.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32};

use serde_json::{Value, json};

use crate::generators::{Ctx, Values, find};
use crate::model::{Canvas, Project};
use crate::rng::Pcg64;

/// A file that goes away with the test.
struct Temp(PathBuf);

impl Temp {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!("plottter-{}-{name}", uuid::Uuid::new_v4()));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn draw(name: &str, changes: Value) -> Result<usize, String> {
    let g = find(name).unwrap();
    let mut values: Values = g.defaults();
    values.extend(changes.as_object().unwrap().clone());
    let ctx = Ctx {
        values: &values,
        canvas: &Canvas::from_preset("A4", 10.0).unwrap(),
        image: None,
        colour: None,
        cancel: &AtomicBool::new(false),
        progress: &AtomicU32::new(0),
        note: &Mutex::default(),
    };
    g.run.unwrap()(&ctx).map(|p| p.len())
}

/// Change, drop, repeat or cut some bytes.
fn damage(rng: &mut Pcg64, good: &[u8]) -> Vec<u8> {
    let mut bytes = good.to_vec();
    for _ in 0..1 + rng.below(6) {
        let at = rng.below(bytes.len().max(1) as u32);
        match rng.below(6) {
            0 | 1 => bytes[at] = rng.below(256) as u8,
            2 => bytes[at] = [0, 0xff, 0x7f, 0x80, b'9', b'-'][rng.below(6)],
            3 => drop(bytes.drain(at..(at + 1 + rng.below(8)).min(bytes.len()))),
            4 => {
                let piece = bytes[at..(at + 1 + rng.below(40)).min(bytes.len())].to_vec();
                bytes.splice(at..at, piece);
            }
            _ => bytes.truncate(at.max(1)),
        }
        if bytes.is_empty() {
            bytes.push(0);
        }
    }
    bytes
}

#[test]
fn a_small_file_cannot_unpack_to_gigabytes() {
    use std::io::Write;
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    let zeros = vec![b' '; 1 << 20];
    for _ in 0..3000 {
        gz.write_all(&zeros).unwrap();
    }
    let file = Temp::new("bomb.plottter", &gz.finish().unwrap());
    assert!(Project::load(&file.0).err().unwrap().contains("too large"));
}

#[test]
fn a_page_must_have_a_sensible_size() {
    for (w, h, margin) in [(1e12, 297.0, 10.0), (-5.0, 297.0, 10.0), (0.0, 0.0, 0.0), (210.0, 297.0, -1e9), (210.0, 297.0, 1e300)] {
        let text = json!({"canvas": {"width_mm": w, "height_mm": h, "margin_mm": margin}}).to_string();
        let file = Temp::new("page.plottter", text.as_bytes());
        assert!(Project::load(&file.0).is_err(), "{w} x {h}, {margin}");
    }
}

#[test]
fn devices_are_not_read_as_files() {
    #[cfg(unix)]
    {
        let link = std::env::temp_dir().join(format!("plottter-{}.stl", uuid::Uuid::new_v4()));
        std::os::unix::fs::symlink("/dev/zero", &link).unwrap();
        let r = draw("Mesh Slicer", json!({"mesh_file": link}));
        let sound = draw("Audio Waveform", json!({"audio_file": "/dev/zero"}));
        let project = Project::load(&link);
        std::fs::remove_file(link).unwrap();
        assert!(r.is_err() && sound.is_err() && project.is_err());
    }
}

#[test]
fn absurd_settings_are_brought_back() {
    let mut layer = crate::model::Layer::new("x", "#000000");
    let params = json!({"num_points": 1e15, "t_end": -1e300, "scale": 0.5, "x_expr": "t"});
    for info in [json!({"generator_name": "Parametric Curves", "params": params}), json!({"_generator_settings": {"generator_name": "Parametric Curves", "params": params}})] {
        layer.generator_info = Some(info);
        crate::generators::tame(&mut layer);
        let info = layer.generator_info.as_ref().unwrap();
        let info = info.get("_generator_settings").unwrap_or(info);
        let g = find("Parametric Curves").unwrap();
        for p in g.params.iter().filter(|p| p.max > p.min) {
            assert!(info["params"].get(&p.name).and_then(Value::as_f64).is_none_or(|v| v >= p.min && v <= p.max), "{}", p.name);
        }
        assert_eq!((&info["params"]["scale"], &info["params"]["x_expr"]), (&json!(0.5), &json!("t")));
    }
}

#[test]
fn a_model_the_size_of_a_planet_is_drawn_or_refused() {
    for size in ["1e8", "9e8", "1e30"] {
        let file = Temp::new("big.obj", crate::mesh::tests::BOX.replace("0 40", &format!("0 {size}")).replace("v 20", &format!("v {size}")).as_bytes());
        for view in ["Camera", "Stacked"] {
            let _ = draw("Mesh Slicer", json!({"mesh_file": file.0, "view_mode": view}));
        }
        for hatched in ["Wireframe", "Hatched"] {
            let _ = draw("3D Scene", json!({"shape_type": "Mesh Import", "mesh_file": file.0, "render_style": hatched, "shadow_enabled": true, "shadow_ground_plane": true, "shadow_style": "Hatch"}));
        }
    }
}

#[test]
fn damaged_files_are_refused_or_read() {
    let mut project = Project::default();
    project.layers[0].paths = std::sync::Arc::new(vec![vec![[1.0, 2.0], [3.0, 4.5]]]);
    project.layers[0].generator_info = Some(json!({"generator_name": "Map", "params": {"location": "x"}, "_generator_run_id": "1"}));
    project.metadata.insert("scene3d_camera".into(), json!({"azimuth": 3.0}));
    let mut mask = crate::mask::Mask::blank(&project.canvas);
    mask.invert();
    crate::mask::save(&mut project.masks, "m", &mask).unwrap();
    let project = serde_json::to_vec(&project).unwrap();

    let obj = crate::mesh::tests::BOX.as_bytes();
    let mut stl = vec![0u8; 80];
    stl.extend(4u32.to_le_bytes());
    for i in 0..4 {
        for k in 0..12 {
            stl.extend((((i * 7 + k * 5) % 11) as f32).to_le_bytes());
        }
        stl.extend([0, 0]);
    }
    let mut wav = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\x00\x7d\0\0".to_vec();
    wav.extend((0..16000).flat_map(|i| ((((i * i) as f64 / 9000.0).sin() * 2e4) as i16).to_le_bytes()));

    let mut png = std::io::Cursor::new(Vec::new());
    let picture: Vec<u8> = (0..40 * 30 * 3).map(|i| (i * 7 % 251) as u8).collect();
    image::write_buffer_with_format(&mut png, &picture, 40, 30, image::ExtendedColorType::Rgb8, image::ImageFormat::Png).unwrap();
    let mut bmp = std::io::Cursor::new(Vec::new());
    image::write_buffer_with_format(&mut bmp, &picture, 40, 30, image::ExtendedColorType::Rgb8, image::ImageFormat::Bmp).unwrap();

    let mut rng = Pcg64::new(7);
    let mut failed = Vec::new();
    for round in 0..rounds() {
        let kinds: [(&str, &[u8]); 6] = [("a.png", png.get_ref()), ("a.bmp", bmp.get_ref()), ("a.plottter", &project), ("a.stl", &stl), ("a.obj", obj), ("a.wav", &wav[..4044])];
        for (name, good) in kinds {
            // The head of these files is where the numbers are.
            let head = [("a.wav", 44), ("a.bmp", 60)].iter().find(|h| h.0 == name).map(|h| h.1);
            let bad = if let Some(n) = head { [damage(&mut rng, &good[..n]), good[n..].to_vec()].concat() } else { damage(&mut rng, good) };
            let file = Temp::new(name, &bad);
            if std::env::var("ROUNDS").is_ok() {
                eprintln!("{round} {name}");
            }
            let r = catch_unwind(AssertUnwindSafe(|| match name {
                "a.plottter" => {
                    if let Ok(p) = Project::load(&file.0) {
                        crate::app::tests::look_at(p, &file.0);
                    }
                }
                "a.png" | "a.bmp" => drop(crate::raster::Colour::load(&file.0)),
                "a.wav" => drop(draw("Audio Waveform", json!({"audio_file": file.0}))),
                _ => {
                    drop(draw("Mesh Slicer", json!({"mesh_file": file.0})));
                    drop(draw("3D Scene", json!({"shape_type": "Mesh Import", "mesh_file": file.0})));
                }
            }));
            if r.is_err() {
                failed.push(format!("{name} in round {round}"));
                let _ = std::fs::copy(&file.0, std::env::temp_dir().join(format!("plottter-crash-{round}-{name}")));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

fn rounds() -> usize {
    std::env::var("ROUNDS").ok().and_then(|r| r.parse().ok()).unwrap_or(60)
}
