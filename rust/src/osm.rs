//! Map data from OpenStreetMap, kept in the same files as the Python app keeps it in.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::Point;

/// Latitude and longitude everywhere in this file.
type Ring = Vec<Point>;

#[derive(Serialize, Deserialize)]
pub struct Feature {
    pub tags: BTreeMap<String, String>,
    pub coords: Ring,
    pub is_area: bool,
    #[serde(default)]
    pub inner_coords: Vec<Ring>,
}

#[derive(Serialize, Deserialize)]
pub struct Data {
    schema_version: u32,
    location: String,
    center: Point,
    /// South, west, north, east.
    pub bbox: [f64; 4],
    pub features: BTreeMap<String, Vec<Feature>>,
    #[serde(default = "credit")]
    attribution: String,
}

pub const CREDIT: &str = "\u{a9} OpenStreetMap contributors";

fn credit() -> String {
    CREDIT.into()
}

/// What to get.
#[derive(Clone, PartialEq)]
pub struct Request {
    pub location: String,
    pub radius_km: f64,
    /// "radius" or "place_bbox".
    pub extent: String,
    /// "major_only", "standard" or "all_streets".
    pub detail: String,
    pub kinds: Vec<&'static str>,
}

const MAJOR: &str = "motorway|trunk|primary|secondary|motorway_link|trunk_link|primary_link|secondary_link";
const MINOR: &str = "tertiary|residential|living_street|unclassified";
const EXTRA: &str = "service|track|footway|path|pedestrian|cycleway";
const RAIL: &str = "rail|light_rail|subway|tram|monorail|narrow_gauge";
const PLACES: &str = "island|islet|neighbourhood|suburb";
const GREEN: [(&str, &str); 3] = [
    ("leisure", "park|garden|nature_reserve|recreation_ground"),
    ("landuse", "forest|grass|meadow|cemetery|orchard"),
    ("natural", "wood|scrub|grassland"),
];

impl Request {
    fn selectors(&self) -> Vec<String> {
        let any = |what: &str, key: &str, values: &str| format!("{what}[\"{key}\"~\"^({values})$\"]");
        let mut out = Vec::new();
        for kind in &self.kinds {
            match *kind {
                "roads_major" => out.push(any("way", "highway", MAJOR)),
                "roads_minor" => {
                    out.push(any("way", "highway", MINOR));
                    if self.detail == "all_streets" {
                        out.push(any("way", "highway", EXTRA));
                    }
                }
                "rail" => out.push(any("way", "railway", RAIL)),
                "water" => out.extend(["way", "relation"].map(|w| format!("{w}[\"natural\"=\"water\"]"))),
                "waterways" => out.push(any("way", "waterway", "river|stream|canal")),
                "parks" => out.extend(GREEN.map(|(k, v)| any("way", k, v))),
                "buildings" => out.extend(["way", "relation"].map(|w| format!("{w}[\"building\"]"))),
                "coastline" => out.push("way[\"natural\"=\"coastline\"]".into()),
                "places" => {
                    out.push(any("node", "place", PLACES));
                    out.extend(["way", "relation"].map(|w| any(w, "place", "island|islet")));
                }
                _ => {}
            }
        }
        out
    }

    /// The first kind that a feature belongs to.
    fn kind(&self, tags: &BTreeMap<String, String>) -> Option<&'static str> {
        let is = |key: &str, values: &str| tags.get(key).is_some_and(|v| values.split('|').any(|w| w == v));
        let roads = if self.detail == "all_streets" { [MINOR, EXTRA] } else { [MINOR, MINOR] };
        let order = ["places", "buildings", "water", "coastline", "parks", "rail", "waterways", "roads_major", "roads_minor"];
        order.into_iter().filter(|k| self.kinds.contains(k)).find(|k| match *k {
            "places" => is("place", PLACES),
            "buildings" => tags.get("building").is_some_and(|b| !b.is_empty() && b != "no"),
            "water" => is("natural", "water"),
            "coastline" => is("natural", "coastline"),
            "parks" => GREEN.iter().any(|(k, v)| is(k, v)),
            "rail" => is("railway", RAIL),
            "waterways" => is("waterway", "river|stream|canal"),
            "roads_major" => is("highway", MAJOR),
            _ => roads.iter().any(|r| is("highway", r)),
        })
    }

    /// The file the Python app would keep this in.
    fn file(&self) -> Option<PathBuf> {
        let mut kinds: Vec<String> = self.kinds.iter().map(|k| format!("'{k}'")).collect();
        kinds.sort();
        let mut key = format!("{}|{:?}|{}|[{}]", self.location, (self.radius_km * 1000.0).round() / 1000.0, self.extent, kinds.join(", "));
        if self.detail == "all_streets" {
            // The original forgets this and shows the standard streets again.
            key += "|all_streets";
        }
        let name: String = sha256(key.as_bytes())[..8].iter().map(|b| format!("{b:02x}")).collect();
        Some(std::env::home_dir()?.join(".plottter/maps").join(name + ".json"))
    }

    /// Whether data for another request holds all this one needs.
    fn within(&self, other: &Self) -> bool {
        let place = |r: &Self| (r.location.clone(), r.radius_km.to_bits(), r.extent.clone());
        place(self) == place(other)
            && (self.detail == other.detail || !self.kinds.contains(&"roads_minor"))
            && self.kinds.iter().all(|k| other.kinds.contains(k))
    }
}

/// The last few maps, newest first.
static RECENT: Mutex<Vec<(Request, Arc<Data>)>> = Mutex::new(Vec::new());

fn keep(request: Request, data: Arc<Data>) {
    let mut recent = RECENT.lock().unwrap();
    recent.insert(0, (request, data));
    recent.truncate(4);
}

/// The data if it is on this computer.
pub fn at_hand(request: &Request) -> Option<Arc<Data>> {
    if let Some((_, data)) = RECENT.lock().unwrap().iter().find(|r| request.within(&r.0)) {
        return Some(data.clone());
    }
    let data: Data = serde_json::from_slice(&std::fs::read(request.file()?).ok()?).ok()?;
    let data = Arc::new((data.schema_version == 2).then_some(data)?);
    keep(request.clone(), data.clone());
    Some(data)
}

/// The data, downloaded if need be.
pub fn get(request: &Request, cancel: &AtomicBool, report: impl Fn(f64)) -> Result<Arc<Data>, String> {
    if request.location.is_empty() {
        return Err("Type the name of a place first.".into());
    }
    if let Some(data) = at_hand(request) {
        return Ok(data);
    }
    report(0.02);
    let (center, place) = find_place(&request.location, cancel)?;
    report(0.1);
    let bbox = if request.extent == "place_bbox" {
        place
    } else {
        let north = request.radius_km / 111.32;
        let east = north / center[0].to_radians().cos();
        [center[0] - north, center[1] - east, center[0] + north, center[1] + east]
    };
    let mut data = Data { schema_version: 2, location: request.location.clone(), center, bbox, features: BTreeMap::new(), attribution: credit() };
    let [s, w, n, e] = bbox;
    let clauses: String = request.selectors().iter().map(|q| format!("  {q}({s},{w},{n},{e});\n")).collect();
    if !clauses.is_empty() {
        let answer = overpass(&format!("[out:json][timeout:90];\n(\n{clauses});\nout geom;"), cancel)?;
        for f in parse(&answer) {
            if let Some(kind) = request.kind(&f.tags) {
                data.features.entry(kind.into()).or_default().push(f);
            }
        }
    }
    report(0.4);
    // Keeping a copy is a convenience; the map can be drawn without.
    if let Some(file) = request.file()
        && let Ok(json) = serde_json::to_vec(&data)
        && std::fs::create_dir_all(file.parent().unwrap()).is_ok()
    {
        let part = file.with_extension("json.tmp");
        let _ = std::fs::write(&part, json).and_then(|_| std::fs::rename(&part, &file));
    }
    let data = Arc::new(data);
    keep(request.clone(), data.clone());
    Ok(data)
}

/// Middle and bounding box of a place.
fn find_place(name: &str, cancel: &AtomicBool) -> Result<(Point, [f64; 4]), String> {
    type Found = (String, Point, [f64; 4]);
    static FOUND: Mutex<Option<Found>> = Mutex::new(None);
    if let Some(f) = FOUND.lock().unwrap().as_ref().filter(|f| f.0 == name) {
        return Ok((f.1, f.2));
    }
    let query = format!("q={name}");
    let args = ["--max-time", "15", "--get", "--data-urlencode", &query, "--data", "format=jsonv2&limit=1&addressdetails=0", "https://nominatim.openstreetmap.org/search"];
    let (code, body) = curl(&args, "", cancel)?;
    if code != 200 {
        return Err(format!("The place search is not available right now (HTTP {code}). Try again later."));
    }
    let hits: Value = serde_json::from_slice(&body).map_err(|_| "The place search sent an answer that makes no sense.")?;
    let number = |v: &Value| v.as_f64().or_else(|| v.as_str()?.parse().ok());
    let read = |hit: &Value| {
        let b = [0, 1, 2, 3].map(|i| number(&hit["boundingbox"][i]));
        Some(([number(&hit["lat"])?, number(&hit["lon"])?], [b[0]?, b[2]?, b[1]?, b[3]?]))
    };
    let (center, bbox) = read(&hits[0]).ok_or(format!("No place called \"{name}\" was found. Try adding the city or country."))?;
    *FOUND.lock().unwrap() = Some((name.into(), center, bbox));
    Ok((center, bbox))
}

fn overpass(query: &str, cancel: &AtomicBool) -> Result<Value, String> {
    let mut problem = String::new();
    for wait in [0, 2, 8] {
        for _ in 0..wait * 10 {
            if cancel.load(Relaxed) {
                return Err("Cancelled.".into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let args = ["--max-time", "100", "--data-urlencode", "data@-", "https://overpass-api.de/api/interpreter"];
        match curl(&args, query, cancel) {
            Ok((200, body)) => return serde_json::from_slice(&body).map_err(|_| "The map server sent an answer that makes no sense.".into()),
            Ok((429 | 504, _)) => problem = "The map server is busy. Try again in a minute, or use a smaller radius.".into(),
            Ok((code, _)) => return Err(format!("The map server refused the request (HTTP {code}).")),
            Err(e) if cancel.load(Relaxed) => return Err(e),
            Err(e) => problem = e,
        }
    }
    Err(problem)
}

/// Run `curl`: HTTP status and body. It comes with every system this app runs on.
fn curl(args: &[&str], input: &str, cancel: &AtomicBool) -> Result<(u16, Vec<u8>), String> {
    let mut child = Command::new("curl")
        .args(["--silent", "--show-error", "--location", "--proto", "=https", "--user-agent", "Plottter (pen-plotter map art)", "--write-out", "\n%{http_code}"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Downloading maps needs curl, which could not be started: {e}"))?;
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    let mut stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut out = Vec::new();
        stdout.read_to_end(&mut out).map(|_| out)
    });
    let status = loop {
        if cancel.load(Relaxed) {
            let _ = child.kill();
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => std::thread::sleep(Duration::from_millis(30)),
            Err(e) => return Err(e.to_string()),
        }
    };
    let mut body = reader.join().unwrap().map_err(|e| e.to_string())?;
    if cancel.load(Relaxed) {
        return Err("Cancelled.".into());
    }
    if !status.success() {
        let mut why = String::new();
        let _ = child.stderr.take().unwrap().read_to_string(&mut why);
        return Err(format!("Could not reach the map server. {}", why.trim().trim_start_matches("curl: ")));
    }
    let end = body.iter().rposition(|b| *b == b'\n').unwrap_or(0);
    let code = String::from_utf8_lossy(&body[end..]).trim().parse().unwrap_or(0);
    body.truncate(end);
    Ok((code, body))
}

fn parse(answer: &Value) -> Vec<Feature> {
    let point = |p: &Value| Some([p["lat"].as_f64()?, p["lon"].as_f64()?]);
    let line = |v: &Value| -> Ring { v["geometry"].as_array().into_iter().flatten().filter_map(point).collect() };
    let mut out = Vec::new();
    for item in answer["elements"].as_array().into_iter().flatten() {
        let tags: BTreeMap<String, String> =
            item["tags"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect();
        let mut add = |coords: Ring, is_area: bool, inner_coords: Vec<Ring>| {
            if !coords.is_empty() {
                out.push(Feature { tags: tags.clone(), coords, is_area, inner_coords });
            }
        };
        match item["type"].as_str() {
            Some("node") => add(point(item).into_iter().collect(), false, Vec::new()),
            Some("way") => {
                let coords = line(item);
                let natural = tags.get("natural").is_some_and(|v| ["water", "wood", "scrub", "grassland", "wetland"].contains(&v.as_str()));
                let area = natural || ["building", "leisure", "landuse", "amenity"].iter().any(|k| tags.contains_key(*k));
                let closed = coords.len() > 1 && coords.first() == coords.last();
                add(coords, area && closed, Vec::new());
            }
            Some("relation") => {
                let members = item["members"].as_array().into_iter().flatten().filter(|m| m["type"] == "way");
                let (inner, outer): (Vec<&Value>, Vec<&Value>) = members.partition(|m| m["role"] == "inner");
                let [outer, inner] = [outer, inner].map(|ways| rings(ways.into_iter().map(line).filter(|l| l.len() > 1).collect()));
                let alone = outer.len() == 1;
                for ring in outer {
                    let holes = inner.iter().filter(|h| alone || within(h[0], &ring)).cloned().collect();
                    add(ring, true, holes);
                }
            }
            _ => {}
        }
    }
    out
}

/// Join ways that share their ends into closed rings.
fn rings(mut ways: Vec<Ring>) -> Vec<Ring> {
    let mut out = Vec::new();
    while !ways.is_empty() {
        let mut ring = ways.remove(0);
        while ring[0] != ring[ring.len() - 1] {
            let (start, end) = (ring[0], ring[ring.len() - 1]);
            let Some(i) = ways.iter().position(|w| [w[0], w[w.len() - 1]].iter().any(|p| *p == start || *p == end)) else { break };
            let mut way = ways.remove(i);
            if way[0] == end || way[way.len() - 1] == end {
                if way[0] != end {
                    way.reverse();
                }
                ring.extend(&way[1..]);
            } else {
                if way[way.len() - 1] != start {
                    way.reverse();
                }
                way.extend(&ring[1..]);
                ring = way;
            }
        }
        if ring[0] != ring[ring.len() - 1] {
            ring.push(ring[0]);
        }
        if ring.len() >= 4 {
            out.push(ring);
        }
    }
    out
}

pub fn within(p: Point, ring: &[Point]) -> bool {
    let sides = ring.iter().zip(ring.iter().cycle().skip(1));
    let right = sides.filter(|(a, b)| (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]);
    right.count() % 2 == 1
}

fn sha256(data: &[u8]) -> [u8; 32] {
    // The first 64 primes give the constants.
    let mut primes: Vec<u64> = Vec::new();
    (2..).find(|n: &u64| {
        if primes.iter().all(|p| n % p != 0) {
            primes.push(*n);
        }
        primes.len() == 64
    });
    // 32 bits after the point of a root, exactly.
    let root = |n: u64, power: u32| {
        let (mut low, mut high) = (0u128, 1u128 << 40);
        while high - low > 1 {
            let mid = (low + high) / 2;
            if mid.pow(power) <= (n as u128) << (32 * power) { low = mid } else { high = mid }
        }
        low as u32
    };
    let k: Vec<u32> = primes.iter().map(|p| root(*p, 3)).collect();
    let mut h: Vec<u32> = primes[..8].iter().map(|p| root(*p, 2)).collect();
    let mut data = data.to_vec();
    let bits = data.len() as u64 * 8;
    data.push(0x80);
    data.resize((data.len() + 8).next_multiple_of(64) - 8, 0);
    data.extend(bits.to_be_bytes());
    for block in data.chunks_exact(64) {
        let mut w: Vec<u32> = block.chunks_exact(4).map(|b| u32::from_be_bytes(b.try_into().unwrap())).collect();
        for i in 16..64 {
            let (a, b) = (w[i - 15], w[i - 2]);
            let s0 = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
            let s1 = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
            w.push(w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1));
        }
        let mut v = h.clone();
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let choice = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(choice).wrapping_add(k[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let most = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            v.rotate_right(1);
            v[4] = v[4].wrapping_add(t1);
            v[0] = t1.wrapping_add(s0).wrapping_add(most);
        }
        h.iter_mut().zip(v).for_each(|(h, v)| *h = h.wrapping_add(v));
    }
    let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_be_bytes()).collect();
    bytes.try_into().unwrap()
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A lake with an island, a park, streets and places around 0, 0, as the server would send them.
    pub fn sample(request: Request) {
        let line = |points: &[[f64; 2]]| -> Value { points.iter().map(|p| serde_json::json!({"lat": p[0] / 1000.0, "lon": p[1] / 1000.0})).collect() };
        let way = |tags: Value, points: &[[f64; 2]]| serde_json::json!({"type": "way", "tags": tags, "geometry": line(points)});
        let member = |role: &str, points: &[[f64; 2]]| serde_json::json!({"type": "way", "role": role, "geometry": line(points)});
        let answer = serde_json::json!({"elements": [
            {"type": "relation", "tags": {"natural": "water", "name": "Lake"}, "members": [
                member("outer", &[[1.0, 1.0], [1.0, 8.0], [8.0, 8.0]]),
                member("outer", &[[1.0, 1.0], [8.0, 1.0], [8.0, 8.0]]),
                member("inner", &[[4.0, 4.0], [4.0, 5.0], [5.0, 5.0], [5.0, 4.0], [4.0, 4.0]])]},
            way(serde_json::json!({"leisure": "park", "name": "\u{62d}\u{62f}\u{64a}\u{642}\u{629}"}), &[[-1.0, -1.0], [-1.0, -9.0], [-9.0, -9.0], [-9.0, -1.0], [-1.0, -1.0]]),
            way(serde_json::json!({"building": "yes"}), &[[-1.0, 1.0], [-1.0, 3.0], [-3.0, 3.0], [-3.0, 1.0], [-1.0, 1.0]]),
            way(serde_json::json!({"highway": "primary", "name": "Main Road"}), &[[0.0, -90.0], [0.0, 0.0]]),
            way(serde_json::json!({"highway": "primary", "name": "Main Road"}), &[[0.0, 0.0], [0.0, 90.0]]),
            way(serde_json::json!({"highway": "residential"}), &[[-9.0, 5.0], [9.0, 5.5]]),
            way(serde_json::json!({"railway": "rail"}), &[[-9.0, 9.0], [9.0, 9.0]]),
            way(serde_json::json!({"waterway": "river", "name": "River"}), &[[-9.0, -3.0], [0.5, -4.0], [9.0, -3.0]]),
            way(serde_json::json!({"natural": "coastline"}), &[[-9.0, 12.0], [9.0, 12.0]]),
            {"type": "node", "lat": -0.006, "lon": 0.006, "tags": {"place": "suburb", "name": "Suburb"}},
        ]});
        let mut data = Data { schema_version: 2, location: request.location.clone(), center: [0.0; 2], bbox: [-0.013, -0.013, 0.013, 0.013], features: BTreeMap::new(), attribution: credit() };
        for f in parse(&answer) {
            data.features.entry(request.kind(&f.tags).expect("all kinds are asked for").into()).or_default().push(f);
        }
        keep(request, Arc::new(data));
    }

    #[test]
    fn files_are_named_as_in_the_python_app() {
        assert_eq!(sha256(b"abc")[..4], [0xba, 0x78, 0x16, 0xbf]);
        assert_eq!(sha256(&[b'a'; 200])[..4], [0xc2, 0xa9, 0x08, 0xd9]);
        let r = Request { location: "Kyoto".into(), radius_km: 1.5, extent: "radius".into(), detail: "standard".into(), kinds: vec!["roads_major", "rail"] };
        assert_eq!(r.file().unwrap().file_name().unwrap(), "6f0fe163adf74cd1.json");
        assert!(r.selectors()[1].starts_with("way[\"railway\"~\"^(rail|"));
    }

    #[test]
    fn rings_join_ways_in_any_direction() {
        let r = rings(vec![vec![[0.0, 0.0], [0.0, 1.0]], vec![[1.0, 1.0], [0.0, 1.0]], vec![[1.0, 1.0], [0.0, 0.0]]]);
        assert_eq!(r, [vec![[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]]);
        assert!(within([0.4, 0.6], &r[0]) && !within([0.6, 0.4], &r[0]));
    }
}
