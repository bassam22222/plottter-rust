//! TurtleToy: runs a JavaScript turtle sketch from turtletoy.net and draws its lines.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

use rquickjs::context::EvalOptions;
use rquickjs::function::MutFn;
use rquickjs::{CatchResultExt, CaughtError, Context, Error, FromJs, Function, Runtime};
use serde_json::Value;

use super::{Ctx, Param, Values};
use crate::model::{Point, Polyline};

/// The setting that holds changed variables, named as in the Python app's projects.
pub const OVERRIDES: &str = "_dynamic_overrides";

/// A sketch can draw forever, and memory runs out long before the time limit.
const MAX_LINES: usize = 10_000_000;
const MAX_MEMORY: usize = 512 << 20;

pub fn run(ctx: &Ctx) -> Result<Vec<Polyline>, String> {
    let code = with_overrides(ctx.text("code", ""), ctx.values.get(OVERRIDES).and_then(Value::as_object));
    let seconds = ctx.num("timeout_seconds", 30.0);
    let (lines, trouble) = sketch(&code, ctx, seconds)?;
    if let Some(e) = trouble {
        if lines.is_empty() {
            return Err(e);
        }
        *ctx.note.lock().unwrap() = format!("{e}. Showing what was drawn until then.");
    }
    let [x1, y1, x2, y2] = ctx.canvas.drawing_area();
    let (w, h) = (x2 - x1, y2 - y1);
    let (sx, sy) = match ctx.text("fit_mode", "letterbox") {
        "stretch" => (w / 200.0, h / 200.0),
        "fixed_scale" => (ctx.num("mm_per_unit", 1.0), ctx.num("mm_per_unit", 1.0)),
        _ => (w.min(h) / 200.0, w.min(h) / 200.0),
    };
    let (cx, cy) = (x1 + w / 2.0, y1 + h / 2.0);
    Ok(lines.into_iter().map(|l| l.into_iter().map(|[x, y]| [cx + x * sx, cy - y * sy]).collect()).collect())
}

/// The lines in the sketch's own units, and what cut it short.
fn sketch(code: &str, ctx: &Ctx, seconds: f64) -> Result<(Vec<Polyline>, Option<String>), String> {
    let lines = Rc::new(RefCell::new(Vec::<Polyline>::new()));
    let (drawn, mut count) = (lines.clone(), 0);
    let line = move |x1: f64, y1: f64, x2: f64, y2: f64| {
        let mut lines = drawn.borrow_mut();
        let end: Point = [x2, y2];
        match lines.last_mut() {
            Some(l) if l.last().is_some_and(|p| (p[0] - x1).abs() < 1e-6 && (p[1] - y1).abs() < 1e-6) => l.push(end),
            _ => lines.push(vec![[x1, y1], end]),
        }
        count += 1;
        count < MAX_LINES
    };

    let deadline = Instant::now() + Duration::from_secs_f64(seconds.clamp(0.0, 3600.0));
    let setup = |e: Error| format!("The JavaScript engine did not start: {e}");
    let runtime = Runtime::new().map_err(setup)?;
    runtime.set_memory_limit(MAX_MEMORY);
    runtime.set_max_stack_size(1 << 20);
    // SAFETY: the handler must be 'static, but it only lives as long as `runtime` and its
    // context, which never leave this function. The flag outlives both.
    let cancel: &'static AtomicBool = unsafe { &*std::ptr::from_ref(ctx.cancel) };
    runtime.set_interrupt_handler(Some(Box::new(move || cancel.load(Relaxed) || Instant::now() > deadline)));
    let late = || Instant::now() > deadline;
    let slow = || format!("The sketch was stopped after {seconds} s (Timeout)");

    let context = Context::full(&runtime).map_err(setup)?;
    let trouble = context.with(|js| -> Result<Option<String>, String> {
        let api: Function = js.eval(include_str!("turtletoy.js")).map_err(setup)?;
        let line = Function::new(js.clone(), MutFn::new(line)).map_err(setup)?;
        api.call::<_, ()>((line, ctx.int("seed", 0) as f64)).map_err(setup)?;

        if let Err(e) = eval::<rquickjs::Value>(&js, code).catch(&js) {
            // The original has no limit here and would hang.
            return if late() { Ok(Some(slow())) } else { Err(explain(e)) };
        }
        let Some(walk) = eval::<Option<Function>>(&js, "typeof walk === 'function' ? i => !!walk(i) : null").map_err(setup)? else {
            return Ok(None);
        };
        let steps = ctx.int("max_steps", 100_000);
        for i in 0..steps {
            if ctx.cancelled() {
                break;
            }
            if late() {
                return Ok(Some(slow()));
            }
            match walk.call::<_, bool>((i as f64,)).catch(&js) {
                Ok(true) => ctx.report(i as f64 / steps as f64),
                Ok(false) => break,
                Err(_) if late() => return Ok(Some(slow())),
                Err(e) => return Ok(Some(explain(e))),
            }
        }
        Ok(None)
    })?;
    Ok((lines.take(), trouble))
}

/// Not in strict mode: many sketches use variables that they never declare.
fn eval<'js, V: FromJs<'js>>(js: &rquickjs::Ctx<'js>, code: &str) -> Result<V, Error> {
    let mut options = EvalOptions::default();
    options.strict = false;
    options.filename = Some("sketch".into());
    js.eval_with_options(code, options)
}

/// "line 3: foo is not defined"
fn explain(e: CaughtError) -> String {
    let CaughtError::Exception(e) = e else { return format!("The sketch failed: {e}") };
    let message = e.message().unwrap_or_default();
    let stack = e.stack().unwrap_or_default();
    let line = stack.split("sketch:").nth(1).map(|s| s.chars().take_while(char::is_ascii_digit).collect::<String>());
    match line {
        Some(n) if !n.is_empty() => format!("The sketch failed on line {n}: {message}"),
        _ => format!("The sketch failed: {message}"),
    }
}

/// `const name = default; // comment`
struct Declaration<'a> {
    name: &'a str,
    /// Where the default is in the line.
    default: Range<usize>,
    comment: &'a str,
}

fn declaration(line: &str) -> Option<Declaration<'_>> {
    let rest = line.trim_start();
    let rest = rest.strip_prefix("const ").or(rest.strip_prefix("let "))?.trim_start();
    let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))?;
    let (name, rest) = rest.split_at(end);
    if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let rest = rest.trim_start().strip_prefix('=')?.trim_start();
    let (mut quote, mut escaped, mut end) = (None, false, None);
    for (i, c) in rest.char_indices() {
        match quote {
            Some(_) if escaped => escaped = false,
            Some(_) if c == '\\' => escaped = true,
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '\'' || c == '"' => quote = Some(c),
            None if c == ';' => {
                end = Some(i);
                break;
            }
            None => {}
        }
    }
    let end = end?;
    let start = line.len() - rest.len();
    let comment = rest[end + 1..].trim_start().strip_prefix("//")?.trim();
    Some(Declaration { name, default: start..start + rest[..end].trim_end().len(), comment })
}

fn unquote(s: &str) -> Option<&str> {
    ['\'', '"'].iter().find_map(|q| s.strip_prefix(*q)?.strip_suffix(*q))
}

impl Declaration<'_> {
    /// The control this variable asks for in its comment, `None` if it asks for none or makes no sense.
    fn param(&self, line: &str) -> Option<Param> {
        let default = &line[self.default.clone()];
        let text = unquote(default).unwrap_or(default);
        let new = |kind: &str, default: Value, description: &str| Param {
            kind: kind.into(),
            name: self.name.into(),
            label: self.name.into(),
            default,
            description: description.trim().into(),
            ..super::seed("", None)
        };
        if let Some((choices, description)) = self.comment.strip_prefix('(').and_then(|c| c.split_once(')')) {
            let choices = choices.split(',').map(str::trim).map(|c| unquote(c).unwrap_or(c).to_string());
            let choices: Vec<_> = choices.filter(|c| !c.is_empty()).collect();
            return (choices.len() > 1).then(|| Param { choices, ..new("ChoiceParam", text.into(), description) });
        }
        // The first `n` fields; the description after them may have commas too.
        let field = |s: &str, key: &str| Some(s.trim().strip_prefix(key)?.trim_start().strip_prefix('=')?.trim().to_string());
        let (first, rest) = self.comment.split_once(',').unwrap_or((self.comment, ""));
        if let Some(kind) = field(first, "type") {
            return ["string", "path"].contains(&kind.as_str()).then(|| new("StringParam", text.into(), rest));
        }
        let (second, rest) = rest.split_once(',').unwrap_or((rest, ""));
        let (third, after) = rest.split_once(',').unwrap_or((rest, ""));
        let (min, max) = (field(first, "min")?, field(second, "max")?);
        let step = field(third, "step").filter(|s| s.parse::<f64>().is_ok());
        let number = |s: &str| s.parse::<f64>().ok().filter(|v| v.is_finite());
        let int = ![min.as_str(), &max, step.as_deref().unwrap_or(""), default].iter().any(|s| s.contains(['.', 'e', 'E']));
        let value = number(text)?;
        let param = new(
            if int { "IntParam" } else { "FloatParam" },
            if int { (value as i64).into() } else { value.into() },
            if step.is_some() { after } else { rest },
        );
        let step = step.as_deref().and_then(number).unwrap_or(if int { 1.0 } else { 0.1 });
        let (min, max) = (number(&min)?, number(&max)?);
        (min <= max).then_some(Param { min, max, step, ..param })
    }
}

/// The controls a sketch asks for, and the lines that look like one but cannot be read.
pub fn variables(code: &str) -> (Vec<Param>, Vec<usize>) {
    let (mut params, mut bad) = (Vec::<Param>::new(), Vec::new());
    for (i, line) in code.lines().enumerate() {
        let Some(d) = declaration(line) else { continue };
        match d.param(line) {
            Some(p) if params.iter().all(|q| q.name != p.name) => params.push(p),
            Some(_) => {}
            None if ["min", "max", "step", "type"].iter().any(|k| d.comment.split([',', ' ', '=']).next() == Some(k)) => bad.push(i + 1),
            None => {}
        }
    }
    (params, bad)
}

/// What a control shows: the changed value while it still suits the code, else the code's own.
pub fn value(p: &Param, overrides: Option<&Values>) -> Value {
    let changed = overrides.and_then(|o| o.get(&p.name)).and_then(|v| match p.kind.as_str() {
        "IntParam" => v.as_f64().map(|x| (x.clamp(p.min, p.max) as i64).into()),
        "FloatParam" => v.as_f64().map(|x| x.clamp(p.min, p.max).into()),
        "ChoiceParam" => v.as_str().filter(|s| p.choices.iter().any(|c| c == s)).map(Value::from),
        _ => v.as_str().map(Value::from),
    });
    changed.unwrap_or_else(|| p.default.clone())
}

fn with_overrides(code: &str, overrides: Option<&Values>) -> String {
    let Some(overrides) = overrides.filter(|o| !o.is_empty()) else { return code.into() };
    let params = variables(code).0;
    let mut out = String::with_capacity(code.len());
    let mut done = Vec::new();
    for line in code.split_inclusive('\n') {
        let found = declaration(line).and_then(|d| {
            let p = params.iter().find(|p| p.name == d.name && overrides.contains_key(&p.name))?;
            Some((d.default, p))
        });
        let Some((range, p)) = found.filter(|(_, p)| !done.contains(&&p.name)) else {
            out.push_str(line);
            continue;
        };
        done.push(&p.name);
        let v = value(p, Some(overrides));
        let v = match &v {
            // A choice between numbers stays a number.
            Value::String(s) if p.kind == "ChoiceParam" && unquote(&line[range.clone()]).is_none() && s.parse::<f64>().is_ok() => s.clone(),
            // JSON strings are JavaScript strings.
            v => v.to_string(),
        };
        out.push_str(&line[..range.start]);
        out.push_str(&v);
        out.push_str(&line[range.end..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Canvas;
    use std::sync::{Mutex, atomic::AtomicU32};

    fn draw(code: &str, more: &[(&str, Value)], cancel: &AtomicBool) -> (Result<Vec<Polyline>, String>, String) {
        let mut values = Values::from_iter([("code".to_string(), code.into())]);
        values.extend(more.iter().map(|(k, v)| (k.to_string(), v.clone())));
        let canvas = Canvas::from_preset("A4", 10.0).unwrap();
        let note = Mutex::default();
        let ctx = Ctx { values: &values, canvas: &canvas, image: None, colour: None, cancel, progress: &AtomicU32::new(0), note: &note };
        let r = run(&ctx);
        (r, note.into_inner().unwrap())
    }

    #[test]
    fn endless_sketches_stop() {
        let no = AtomicBool::new(false);
        let second = ("timeout_seconds", Value::from(0.2));
        let (r, _) = draw("while (true) {}", &[second.clone()], &no);
        assert!(r.unwrap_err().contains("0.2 s"));
        let (r, note) = draw("const t = new Turtle(); t.fd(5); function walk() { while (true) {} }", &[second.clone()], &no);
        assert_eq!((r.unwrap().len(), note.contains("0.2 s")), (1, true));
        // Within one call, and with the pen up.
        let (r, _) = draw("const t = new Turtle(); t.pu(); t.circle(1, 360, 1e15)", &[second], &no);
        assert!(r.is_err());
        // A click on Cancel gets through to a loop that never returns.
        assert!(draw("while (true) {}", &[], &AtomicBool::new(true)).0.is_err());
    }

    #[test]
    fn a_greedy_or_broken_sketch_only_fails() {
        let no = AtomicBool::new(false);
        let fail = |code: &str| draw(code, &[], &no).0.unwrap_err();
        assert!(fail("const a = []; while (true) a.push(new Array(1000).fill(1.5))").contains("memory"));
        assert!(fail("const f = n => 1 + f(n + 1); f(0)").contains("stack"));
        assert_eq!(fail("const t = new Turtle();\nt.fd(1);\nt.fdd(1);"), "The sketch failed on line 3: not a function");
        assert!(fail("let a = 1;\nlet b = = 2;").contains("line 2"));
        assert!(fail("new Turtle().fd()").contains("number"));
        // Nothing of the computer is within reach.
        assert!(fail("require('fs')").contains("require"));
        let (r, note) = draw("const t = new Turtle(); function walk(i) { t.fd(1); return i < 5 || oops }", &[], &no);
        assert_eq!((r.unwrap()[0].len(), note.contains("oops")), (7, true));
    }

    #[test]
    fn comments_make_controls() {
        let code = "const a = 3; // min=1, max=9, Sides, or so\n  let b = 2; // min=0, max=1.5, step=0.5, B\n\
                    const c = 'x;//'; // ('x;//', \"y\") Pick\nconst d = \"q\"; // type=string, Name\n\
                    const n = 4; // (4, 5)\nconst bad = 1; // min=a, max=3\nconst plain = 1; // just a note\nconst a = 7; // min=1, max=8";
        let (p, bad) = variables(code);
        let seen: Vec<_> = p.iter().map(|p| (p.name.as_str(), p.kind.as_str(), p.default.clone(), p.description.as_str())).collect();
        assert_eq!(seen, [
            ("a", "IntParam", 3.into(), "Sides, or so"),
            ("b", "FloatParam", 2.0.into(), "B"),
            ("c", "ChoiceParam", "x;//".into(), "Pick"),
            ("d", "StringParam", "q".into(), "Name"),
            ("n", "ChoiceParam", "4".into(), ""),
        ]);
        assert_eq!((p[1].step, bad), (0.5, vec![6]));

        let o = serde_json::json!({"a": 99, "b": 0.5, "c": "gone", "d": "it's \"\\", "n": "5"});
        let new = with_overrides(code, o.as_object());
        let lines: Vec<_> = new.lines().map(|l| l.split("; //").next().unwrap()).collect();
        // Out of range is clamped, an unknown choice is ignored, numbers stay numbers.
        assert_eq!(lines[..5], ["const a = 9", "  let b = 0.5", "const c = \"x;//\"", "const d = \"it's \\\"\\\\\"", "const n = 5"]);
        assert_eq!(new.lines().last(), code.lines().last());
    }
}
