#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod cli;
mod contour;
mod export;
mod expr;
mod font;
mod generators;
mod gl_canvas;
#[cfg(test)]
mod hostile;
mod mask;
mod mesh;
mod model;
mod noise;
mod optimize;
mod osm;
mod paths;
mod raster;
mod rng;
mod scene3d;
mod separate;
mod signal;
mod strokes;
mod theme;
mod tools;

use eframe::egui;

/// The Windows program has no console of its own; write to the one it was started from.
#[cfg(windows)]
fn use_console() {
    unsafe extern "system" {
        fn AttachConsole(process: u32) -> i32;
    }
    // SAFETY: a plain system call; it fails harmlessly if there is no console.
    unsafe { AttachConsole(u32::MAX) };
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(windows)]
    use_console();
    let result = match args.first() {
        Some(a) if a.starts_with('-') => cli::run(&args),
        file => {
            let file = file.map(std::path::PathBuf::from);
            let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon/256.png")).expect("bundled");
            let options = eframe::NativeOptions {
                viewport: egui::ViewportBuilder::default()
                    .with_app_id("plottter")
                    .with_icon(icon)
                    .with_inner_size([1360.0, 860.0])
                    .with_min_inner_size([960.0, 600.0])
                    .with_drag_and_drop(true),
                multisampling: 4,
                ..Default::default()
            };
            let start = move |cc: &eframe::CreationContext<'_>| -> Result<Box<dyn eframe::App>, _> {
                Ok(Box::new(app::App::new(&cc.egui_ctx, file.as_deref())))
            };
            eframe::run_native("Plottter", options, Box::new(start)).map_err(|e| {
                let e = e.to_string();
                // Started from an icon, there is nowhere else to read it.
                if cfg!(any(windows, target_os = "macos")) {
                    let text = format!("Plottter could not open its window. It needs OpenGL 2 or newer; updating the graphics driver may help.\n\n{e}");
                    rfd::MessageDialog::new().set_level(rfd::MessageLevel::Error).set_title("Plottter").set_description(text).show();
                }
                e
            })
        }
    };
    if let Err(e) = result {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
