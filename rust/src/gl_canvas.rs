//! GPU line renderer. Geometry is uploaded once per change, so panning, zooming and
//! playback only change uniforms no matter how many points the drawing has.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use eframe::egui;
use eframe::egui_glow;
use eframe::glow::{self, HasContext as _};

use crate::model::Polyline;

pub struct Draw {
    pub key: String,
    pub paths: Arc<Vec<Polyline>>,
    pub color: egui::Color32,
    pub opacity: f32,
    pub width_px: f32,
    /// Draw only this many segments (playback).
    pub limit: usize,
}

/// Page-to-screen transform, in physical pixels relative to the canvas rectangle.
#[derive(Clone, Copy)]
pub struct View {
    pub scale: f32,
    pub offset: [f32; 2],
}

struct Buffer {
    source: Weak<Vec<Polyline>>,
    vbo: glow::Buffer,
    vao: glow::VertexArray,
    segments: usize,
}

#[derive(Default)]
pub struct GlCanvas {
    program: Option<glow::Program>,
    buffers: HashMap<String, Buffer>,
}

const VERTEX: &str = r#"
layout(location = 0) in vec4 seg;
uniform float u_scale;
uniform vec2 u_offset;
uniform vec2 u_size;
uniform float u_width;
void main() {
    vec2 a = seg.xy * u_scale + u_offset;
    vec2 b = seg.zw * u_scale + u_offset;
    vec2 d = b - a;
    float len = length(d);
    d = len > 1e-6 ? d / len : vec2(1.0, 0.0);
    float r = u_width * 0.5;
    vec2 p = (gl_VertexID & 1) == 0 ? a - d * r : b + d * r;
    p += vec2(-d.y, d.x) * ((gl_VertexID & 2) == 0 ? -r : r);
    gl_Position = vec4(p.x / u_size.x * 2.0 - 1.0, 1.0 - p.y / u_size.y * 2.0, 0.0, 1.0);
}"#;

const FRAGMENT: &str = r#"
uniform vec4 u_color;
out vec4 color;
void main() { color = u_color; }"#;

impl GlCanvas {
    pub fn paint(&mut self, painter: &egui_glow::Painter, size: [f32; 2], view: View, draws: &[Draw]) {
        let gl = painter.gl();
        // SAFETY: called from egui_glow's paint callback with its context current; every
        // object used here was created on that same context.
        unsafe {
            let program = match self.program {
                Some(p) => p,
                None => match compile(gl) {
                    Ok(p) => *self.program.insert(p),
                    Err(e) => {
                        eprintln!("Canvas shader failed to compile: {e}");
                        return;
                    }
                },
            };
            self.buffers.retain(|k, b| {
                let live = draws.iter().any(|d| d.key == *k);
                if !live {
                    gl.delete_buffer(b.vbo);
                    gl.delete_vertex_array(b.vao);
                }
                live
            });
            gl.use_program(Some(program));
            let at = |name| gl.get_uniform_location(program, name);
            gl.uniform_1_f32(at("u_scale").as_ref(), view.scale);
            gl.uniform_2_f32(at("u_offset").as_ref(), view.offset[0], view.offset[1]);
            gl.uniform_2_f32(at("u_size").as_ref(), size[0], size[1]);
            for d in draws {
                let Some(b) = self.buffer(gl, d) else { continue };
                gl.bind_vertex_array(Some(b.vao));
                // Below one pixel, fade instead of thinning so dense art keeps its tone.
                let a = d.opacity * d.width_px.clamp(0.35, 1.0);
                let c = d.color.to_normalized_gamma_f32();
                gl.uniform_4_f32(at("u_color").as_ref(), c[0] * a, c[1] * a, c[2] * a, a);
                gl.uniform_1_f32(at("u_width").as_ref(), d.width_px.max(1.0));
                gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, b.segments.min(d.limit) as i32);
            }
            gl.bind_vertex_array(None);
            gl.use_program(None);
        }
    }

    unsafe fn buffer(&mut self, gl: &glow::Context, d: &Draw) -> Option<&Buffer> {
        let fresh = self.buffers.get(&d.key).is_some_and(|b| std::ptr::eq(b.source.as_ptr(), Arc::as_ptr(&d.paths)));
        if !fresh {
            let data: Vec<f32> = d
                .paths
                .iter()
                .flat_map(|p| p.windows(2))
                .flat_map(|w| [w[0][0] as f32, w[0][1] as f32, w[1][0] as f32, w[1][1] as f32])
                .collect();
            // SAFETY: see `paint`. The byte view covers exactly the initialised `data`.
            unsafe {
                let (vbo, vao) = match self.buffers.remove(&d.key) {
                    Some(b) => (b.vbo, b.vao),
                    None => (gl.create_buffer().ok()?, gl.create_vertex_array().ok()?),
                };
                gl.bind_vertex_array(Some(vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
                let bytes = std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(&data[..]));
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytes, glow::STATIC_DRAW);
                gl.enable_vertex_attrib_array(0);
                gl.vertex_attrib_pointer_f32(0, 4, glow::FLOAT, false, 16, 0);
                gl.vertex_attrib_divisor(0, 1);
                gl.bind_buffer(glow::ARRAY_BUFFER, None);
                let b = Buffer { source: Arc::downgrade(&d.paths), vbo, vao, segments: data.len() / 4 };
                self.buffers.insert(d.key.clone(), b);
            }
        }
        self.buffers.get(&d.key)
    }
}

unsafe fn compile(gl: &glow::Context) -> Result<glow::Program, String> {
    let header = if gl.version().is_embedded { "#version 300 es\nprecision highp float;\n" } else { "#version 330\n" };
    // SAFETY: plain object creation on the current context.
    unsafe {
        let program = gl.create_program()?;
        for (kind, src) in [(glow::VERTEX_SHADER, VERTEX), (glow::FRAGMENT_SHADER, FRAGMENT)] {
            let s = gl.create_shader(kind)?;
            gl.shader_source(s, &format!("{header}{src}"));
            gl.compile_shader(s);
            if !gl.get_shader_compile_status(s) {
                return Err(gl.get_shader_info_log(s));
            }
            gl.attach_shader(program, s);
            gl.delete_shader(s);
        }
        gl.link_program(program);
        if gl.get_program_link_status(program) { Ok(program) } else { Err(gl.get_program_info_log(program)) }
    }
}
