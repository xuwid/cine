// Scene description (JSON) -> runtime scene: meshes+BVHs, materials, objects, lights, camera, physics.
use crate::anim::*;
use crate::assets;
use crate::bvh::Bvh;
use crate::material::*;
use crate::math::*;
use crate::mesh::{self, GlbMat, Mesh};
use crate::physics::{self, Body, Shape};
use serde_json::Value;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct Object {
    pub name: String,
    pub mesh: usize,
    pub slots: Vec<usize>, // mesh material slot -> scene material id
    pub anim: TrsAnim,
    pub center: V3, // local-space bounds centre (for focus / colliders)
}

pub struct Env {
    pub tex: Option<Tex>,
    pub strength: f32,
    pub rot: f32, // radians
    pub color: V3,
    gw: usize,
    gh: usize,
    marg: Vec<f32>,     // cumulative over rows, len gh
    cond: Vec<f32>,     // cumulative per row, len gw*gh
    row_sum: Vec<f32>,  // un-normalised row weights
    cell: Vec<f32>,     // un-normalised cell weights
    total: f32,
}

pub struct Sun {
    pub dir: V3, // towards the sun
    pub irradiance: V3,
    pub cos_max: f32,
}

pub struct PointLight {
    pub pos: V3,
    pub radius: f32,
    pub intensity: V3, // W/sr
}

#[derive(Clone)]
pub struct Output {
    pub width: usize,
    pub height: usize,
    pub fps: f32,
    pub start: i32,
    pub end: i32,
    pub spp: u32,
    pub max_bounces: u32,
    pub clamp: f32,
    /// volumetric sun light (god rays): (density per metre, HG anisotropy, march steps, max distance)
    pub volume: Option<(f32, f32, u32, f32)>,
    pub exposure: f32,
    pub letterbox: f32,
    pub denoise: bool,
    pub bloom: f32,
    pub vignette: f32,
    pub grain: f32,
    pub look: String,
    pub fog: f32,
    pub fog_color: V3,
}

pub struct Scene {
    pub meshes: Vec<(Mesh, Bvh)>,
    pub humans: Vec<(usize, Box<dyn crate::rig::Pose>)>,
    pub has_cutouts: bool, // (mesh id, rig) re-posed every frame
    pub materials: Vec<Material>,
    pub objects: Vec<Object>,
    pub env: Env,
    pub sun: Option<Sun>,
    pub lights: Vec<PointLight>,
    pub camera: CameraAnim,
    pub out: Output,
}

// ---------------- JSON helpers ----------------
fn f(v: &Value, d: f32) -> f32 {
    v.as_f64().map(|x| x as f32).unwrap_or(d)
}
fn vec3(v: &Value, d: V3) -> V3 {
    match v {
        Value::Array(a) if a.len() >= 3 => v3(f(&a[0], d.x), f(&a[1], d.y), f(&a[2], d.z)),
        Value::Number(n) => V3::splat(n.as_f64().unwrap_or(1.0) as f32),
        _ => d,
    }
}
fn pair(v: &Value, d: (f32, f32)) -> (f32, f32) {
    match v {
        Value::Array(a) if a.len() >= 2 => (f(&a[0], d.0), f(&a[1], d.1)),
        Value::Number(n) => (n.as_f64().unwrap() as f32, n.as_f64().unwrap() as f32),
        _ => d,
    }
}
fn srgb_lin(c: V3) -> V3 {
    let g = |x: f32| if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
    v3(g(c.x), g(c.y), g(c.z))
}

fn track_v3(keys: &Value, field: &str, smooth: bool, map: impl Fn(V3) -> V3) -> Option<Track<V3>> {
    let a = keys.as_array()?;
    let ks: Vec<Key<V3>> = a
        .iter()
        .filter(|k| !k[field].is_null())
        .map(|k| Key { t: f(&k["t"], 0.0), v: map(vec3(&k[field], V3::ZERO)), ease: Ease::parse(k["ease"].as_str().unwrap_or("in_out")) })
        .collect();
    (!ks.is_empty()).then_some(Track { keys: ks, smooth })
}
fn track_f(keys: &Value, field: &str, d: f32) -> Track<f32> {
    let ks: Vec<Key<f32>> = keys
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|k| !k[field].is_null())
                .map(|k| Key { t: f(&k["t"], 0.0), v: f(&k[field], d), ease: Ease::parse(k["ease"].as_str().unwrap_or("in_out")) })
                .collect()
        })
        .unwrap_or_default();
    if ks.is_empty() { Track::constant(d) } else { Track { keys: ks, smooth: false } }
}

impl Env {
    pub fn new(tex: Option<Tex>, strength: f32, rot: f32, color: V3) -> Env {
        let (gw, gh) = (256usize, 128usize);
        let mut e = Env { tex, strength, rot, color, gw, gh, marg: vec![], cond: vec![], row_sum: vec![], cell: vec![], total: 0.0 };
        let mut cell = vec![0f32; gw * gh];
        for y in 0..gh {
            let th = PI * (y as f32 + 0.5) / gh as f32;
            for x in 0..gw {
                let d = e.dir_of((x as f32 + 0.5) / gw as f32, (y as f32 + 0.5) / gh as f32);
                cell[y * gw + x] = (e.eval(d).lum() * th.sin()).max(1e-6);
            }
        }
        let mut cond = vec![0f32; gw * gh];
        let mut row_sum = vec![0f32; gh];
        for y in 0..gh {
            let mut acc = 0.0;
            for x in 0..gw {
                acc += cell[y * gw + x];
                cond[y * gw + x] = acc;
            }
            row_sum[y] = acc;
        }
        let mut marg = vec![0f32; gh];
        let mut acc = 0.0;
        for y in 0..gh {
            acc += row_sum[y];
            marg[y] = acc;
        }
        e.total = acc;
        e.marg = marg;
        e.cond = cond;
        e.row_sum = row_sum;
        e.cell = cell;
        e
    }
    fn dir_of(&self, u: f32, v: f32) -> V3 {
        let ph = (u - 0.5) * 2.0 * PI - self.rot;
        let th = v * PI;
        v3(th.sin() * ph.sin(), th.cos(), -th.sin() * ph.cos())
    }
    fn uv_of(&self, d: V3) -> (f32, f32) {
        let ph = d.x.atan2(-d.z) + self.rot;
        let u = (ph / (2.0 * PI) + 0.5).rem_euclid(1.0);
        (u, d.y.clamp(-1.0, 1.0).acos() / PI)
    }
    pub fn eval(&self, d: V3) -> V3 {
        match &self.tex {
            Some(t) => {
                let (u, v) = self.uv_of(d);
                t.sample(u, v) * self.strength
            }
            None => {
                // simple sky: horizon haze to zenith, dark ground
                let y = d.y;
                let sky = self.color.lerp(self.color * v3(0.55, 0.7, 1.15), y.max(0.0).sqrt());
                let ground = self.color * 0.18;
                (if y >= 0.0 { sky } else { ground.lerp(sky * 0.6, (1.0 + y * 8.0).max(0.0)) }) * self.strength
            }
        }
    }
    /// Importance-sample a direction: (dir, radiance, solid-angle pdf).
    pub fn sample(&self, r1: f32, r2: f32) -> (V3, V3, f32) {
        let y = self.marg.partition_point(|c| *c < r1 * self.total).min(self.gh - 1);
        let row = &self.cond[y * self.gw..(y + 1) * self.gw];
        let x = row.partition_point(|c| *c < r2 * self.row_sum[y]).min(self.gw - 1);
        let (u, v) = ((x as f32 + 0.5) / self.gw as f32, (y as f32 + 0.5) / self.gh as f32);
        let d = self.dir_of(u, v);
        (d, self.eval(d), self.pdf(d))
    }
    pub fn pdf(&self, d: V3) -> f32 {
        let (u, v) = self.uv_of(d);
        let x = ((u * self.gw as f32) as usize).min(self.gw - 1);
        let y = ((v * self.gh as f32) as usize).min(self.gh - 1);
        let p_uv = self.cell[y * self.gw + x] / self.total * (self.gw * self.gh) as f32;
        let s = (v * PI).sin().max(1e-4);
        p_uv / (2.0 * PI * PI * s)
    }
}

// ---------------- loader ----------------
pub fn load(path: &str) -> Result<Scene, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let j: Value = serde_json::from_str(&txt).map_err(|e| format!("{path}: {e}"))?;
    let base = Path::new(path).parent().unwrap_or(Path::new(".")).to_path_buf();
    let rel = |p: &str| -> PathBuf { if Path::new(p).is_absolute() { PathBuf::from(p) } else { base.join(p) } };
    let cache = rel(j["assets"].as_str().unwrap_or("assets"));

    // output
    let o = &j["output"];
    let out = Output {
        width: f(&o["width"], 960.0) as usize,
        height: f(&o["height"], 540.0) as usize,
        fps: f(&o["fps"], 24.0),
        start: f(&o["start"], 0.0) as i32,
        end: f(&o["end"], 0.0) as i32,
        spp: f(&o["spp"], 64.0) as u32,
        max_bounces: f(&o["max_bounces"], 6.0) as u32,
        clamp: f(&o["clamp"], 20.0),
        volume: o["volume"].as_object().map(|_| {
            let v = &o["volume"];
            (f(&v["density"], 0.03), f(&v["anisotropy"], 0.6), f(&v["steps"], 8.0) as u32, f(&v["distance"], 40.0))
        }),
        exposure: f(&o["exposure"], 0.0),
        letterbox: f(&o["letterbox"], 0.0),
        denoise: o["denoise"].as_bool().unwrap_or(true),
        bloom: f(&o["bloom"], 0.03),
        vignette: f(&o["vignette"], 0.2),
        grain: f(&o["grain"], 0.012),
        look: o["look"].as_str().unwrap_or("filmic").to_string(),
        fog: f(&o["fog"], 0.0),
        fog_color: srgb_lin(vec3(&o["fog_color"], v3(0.55, 0.52, 0.48))) * f(&o["fog_strength"], 1.0),
    };
    let duration = (out.end - out.start).max(0) as f32 / out.fps + 1.0 / out.fps;

    // world
    let w = &j["world"];
    let tex = match w["hdri"].as_str() {
        Some(h) => {
            let p = if h.starts_with("polyhaven:") { assets::hdri(h, &cache)? } else { rel(h) };
            Some(Tex::load(p.to_str().unwrap(), false)?)
        }
        None => None,
    };
    let env = Env::new(tex, f(&w["strength"], 1.0), f(&w["rotation"], 0.0).to_radians(), vec3(&w["color"], v3(0.55, 0.62, 0.75)));
    let sun = (!w["sun"].is_null()).then(|| {
        let s = &w["sun"];
        let dir = if !s["direction"].is_null() {
            vec3(&s["direction"], v3(0.3, 1.0, 0.2)).norm()
        } else {
            let (el, az) = (f(&s["elevation"], 35.0).to_radians(), f(&s["azimuth"], 30.0).to_radians());
            v3(el.cos() * az.sin(), el.sin(), -el.cos() * az.cos())
        };
        Sun { dir, irradiance: vec3(&s["color"], v3(1.0, 0.95, 0.88)) * f(&s["intensity"], 3.0), cos_max: (f(&s["angle"], 0.53).to_radians() * 0.5).cos() }
    });
    let lights = j["lights"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|l| PointLight {
                    pos: vec3(&l["position"], V3::ZERO),
                    radius: f(&l["radius"], 0.05),
                    intensity: vec3(&l["color"], v3(1.0, 0.85, 0.65)) * (f(&l["power"], 60.0) / (4.0 * PI)),
                })
                .collect()
        })
        .unwrap_or_default();

    // materials
    let mut materials: Vec<Material> = vec![Material::default()];
    let mut mat_ids: HashMap<String, usize> = HashMap::new();
    if let Some(m) = j["materials"].as_object() {
        for (name, d) in m {
            let mut mt = Material { name: name.clone(), ..Default::default() };
            mt.base = srgb_lin(vec3(&d["base_color"], v3(0.7, 0.7, 0.7)));
            mt.metallic = f(&d["metallic"], 0.0);
            mt.rough = f(&d["roughness"], 0.5);
            mt.transmission = f(&d["transmission"], 0.0);
            mt.ior = f(&d["ior"], 1.5);
            mt.emission = srgb_lin(vec3(&d["emission"], V3::ZERO)) * f(&d["emission_strength"], 1.0);
            mt.tex_scale = f(&d["scale"], 1.0);
            mt.triplanar = d["mapping"].as_str().unwrap_or("triplanar") != "uv";
            mt.normal_strength = f(&d["normal_strength"], 1.0);
            mt.tint = vec3(&d["tint"], V3::ONE);
            mt.sss = f(&d["subsurface"], 0.0);
            mt.sss_color = vec3(&d["subsurface_color"], v3(1.0, 0.35, 0.2));
            mt.pores = f(&d["pores"], 0.0);
            let t = &d["texture"];
            let (alb, rgh, nrm): (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) = if let Some(s) = t.as_str() {
                if s.starts_with("polyhaven:") {
                    let (a, r, n) = assets::texture_set(s, &cache)?;
                    (Some(a), r, n)
                } else {
                    (Some(rel(s)), None, None)
                }
            } else if t.is_object() {
                (t["albedo"].as_str().map(rel), t["roughness"].as_str().map(rel), t["normal"].as_str().map(rel))
            } else {
                (None, None, None)
            };
            let ld = |p: Option<PathBuf>, srgb| -> Result<Option<Arc<Tex>>, String> {
                p.map(|p| Tex::load(p.to_str().unwrap(), srgb).map(Arc::new)).transpose()
            };
            mt.albedo = ld(alb, true)?;
            mt.rough_tex = ld(rgh, false)?;
            mt.normal_tex = ld(nrm, false)?;
            if let Some(v) = d["variation"].as_object() {
                let v = Value::Object(v.clone());
                mt.var = Some(Variation {
                    color: srgb_lin(vec3(&v["color"], v3(0.35, 0.18, 0.08))),
                    amount: f(&v["amount"], 0.4),
                    scale: f(&v["scale"], 2.0),
                    rough: f(&v["roughness"], 0.9),
                    metallic: f(&v["metallic"], 0.0),
                });
            }
            mat_ids.insert(name.clone(), materials.len());
            materials.push(mt);
        }
    }

    // objects
    let mut meshes: Vec<(Mesh, Bvh)> = Vec::new();
    let mut objects: Vec<Object> = Vec::new();
    let mut glb_cache: HashMap<String, usize> = HashMap::new();
    let mut bodies: Vec<(usize, Body, V3, V3)> = Vec::new(); // (object, body, local centre, scale)
    let mut humans: Vec<(usize, Box<dyn crate::rig::Pose>)> = Vec::new();
    let objs = j["objects"].as_array().cloned().unwrap_or_default();
    for (oi, od) in objs.iter().enumerate() {
        let name = od["name"].as_str().map(String::from).unwrap_or(format!("object{oi}"));
        let scale = vec3(&od["scale"], V3::ONE);
        let (mesh_id, glb_mats): (usize, Vec<GlbMat>) = if od["human"].is_object() {
            let hd = &od["human"];
            let eth = vec3(&hd["ethnic"], v3(0.33, 0.33, 0.34));
            let shape: Vec<(String, f32)> = hd["shape"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.0) as f32)).collect()).unwrap_or_default();
            let dance = hd["dance"].as_str().unwrap_or("");
            let mut h = crate::human::Human::build(&rel(hd["base"].as_str().unwrap_or("assets/makehuman")), [eth.x, eth.y, eth.z], f(&hd["height"], 1.75), dance, &shape)?;
            if let Some(file) = dance.strip_prefix("mocap:") {
                let (m, rep) = crate::mocap::fit(&h, rel(file).to_str().unwrap())?;
                eprintln!("  mocap: {} frames ({} tracked), reprojection error {:.1} px", rep.frames, rep.tracked, rep.rms_px);
                h.motion = Some(m);
            }
            let m = h.pose(0.0);
            let b = Bvh::build(&m);
            meshes.push((m, b));
            humans.push((meshes.len() - 1, Box::new(h)));
            let mats = crate::human::SLOTS
                .iter()
                .map(|n| GlbMat::plain(n, V3::splat(0.5), 0.0, 0.6))
                .collect();
            (meshes.len() - 1, mats)
        } else if od["model"].is_string() || od["glb"].is_string() || od["sculta"].is_string() {
            let spec = od["model"].as_str().or(od["glb"].as_str()).unwrap_or("");
            let file = if let Some(s) = od["sculta"].as_str() {
                assets::sculta(&rel(s), &cache.join("sculta"))?
            } else if spec.starts_with("polyhaven:") {
                assets::model(spec, &cache)?
            } else {
                rel(spec)
            };
            let nodes: Vec<String> = od["nodes"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
            let key = format!("{}|{}", file.display(), nodes.join(","));
            // rigged glTF + "dance": retarget cine's motion (procedural or video mocap) onto the file's skeleton
            if let Some(dance) = od["dance"].as_str() {
                let fname = file.to_str().unwrap();
                let (m, mats, rig) = mesh::load_gltf_rig(fname, &nodes)?;
                let rig = rig.ok_or(format!("{fname}: \"dance\" needs a rigged (skinned) glTF"))?;
                let base = rel(od["base"].as_str().unwrap_or("assets/makehuman"));
                let mut src = crate::human::Human::build(&base, [0.33, 0.33, 0.34], 1.75, dance, &[])?;
                if let Some(f) = dance.strip_prefix("mocap:") {
                    let (mo, rep) = crate::mocap::fit(&src, rel(f).to_str().unwrap())?;
                    eprintln!("  mocap: {} frames ({} tracked), reprojection error {:.1} px", rep.frames, rep.tracked, rep.rms_px);
                    src.motion = Some(mo);
                }
                let r = crate::rig::Rigged::new(m, rig, src)?;
                let pm = crate::rig::Pose::pose(&r, 0.0);
                let b = Bvh::build(&pm);
                meshes.push((pm, b));
                humans.push((meshes.len() - 1, Box::new(r)));
                (meshes.len() - 1, mats)
            } else {
            let (m, mats) = mesh::load_model(file.to_str().unwrap(), &nodes)?;
            let id = *glb_cache.entry(key).or_insert_with(|| {
                let b = Bvh::build(&m);
                meshes.push((m, b));
                meshes.len() - 1
            });
            (id, mats)
            }
        } else {
            let m = match od["shape"].as_str().unwrap_or("box") {
                "plane" => {
                    let (sx, sz) = pair(&od["size"], (10.0, 10.0));
                    mesh::plane(sx, sz)
                }
                "sphere" => mesh::sphere(f(&od["radius"], 0.5), 96),
                _ => mesh::cuboid(vec3(&od["size"], V3::ONE) * 0.5),
            };
            let b = Bvh::build(&m);
            meshes.push((m, b));
            (meshes.len() - 1, vec![])
        };
        // material slots
        let overrides = &od["materials"];
        let mut slots = Vec::new();
        if glb_mats.is_empty() {
            let mname = od["material"].as_str().unwrap_or("");
            slots.push(*mat_ids.get(mname).unwrap_or(&0));
        } else {
            for gm in &glb_mats {
                let o = overrides[&gm.name].as_str().or(overrides["*"].as_str()).or(od["material"].as_str());
                let id = o.and_then(|n| mat_ids.get(n)).or(mat_ids.get(&gm.name)).copied();
                let id = id.unwrap_or_else(|| {
                    let glass = gm.transmission > 0.5;
                    let textured = gm.albedo.is_some() || gm.mr.is_some() || gm.normal.is_some();
                    materials.push(Material {
                        name: format!("{name}/{}", gm.name),
                        // with an albedo map the factor becomes a tint, exactly like glTF
                        base: gm.base,
                        tint: gm.base,
                        metallic: gm.metallic,
                        rough: gm.rough,
                        transmission: if glass { 1.0 } else { 0.0 },
                        emission: gm.emission,
                        albedo: gm.albedo.clone(),
                        mr_tex: gm.mr.clone(),
                        normal_tex: gm.normal.clone(),
                        normal_strength: gm.normal_scale,
                        emissive_tex: gm.emissive.clone(),
                        alpha_cutoff: gm.alpha_cutoff,
                        triplanar: !textured,
                        tex_scale: 1.0,
                        ..Default::default()
                    });
                    materials.len() - 1
                });
                slots.push(id);
            }
        }
        let (lo, hi) = meshes[mesh_id].0.bounds();
        let center = (lo + hi) * 0.5;
        // transform & keyframes
        let p0 = vec3(&od["position"], V3::ZERO);
        let r0 = Quat::euler_deg(vec3(&od["rotation"], V3::ZERO));
        let mut anim = TrsAnim::fixed(p0, r0, scale);
        let a = &od["animation"];
        if a.is_array() {
            let smooth = od["smooth"].as_bool().unwrap_or(true);
            if let Some(t) = track_v3(a, "position", smooth, |v| v) {
                anim.pos = t;
            }
            if let Some(t) = track_v3(a, "rotation", false, |v| v) {
                anim.rot = Track { keys: t.keys.iter().map(|k| Key { t: k.t, v: Quat::euler_deg(k.v), ease: k.ease }).collect(), smooth: false };
            }
            if let Some(t) = track_v3(a, "scale", false, |v| v) {
                anim.scl = t;
            }
        }
        // physics body
        let bd = &od["body"];
        if bd.is_object() {
            let dynamic = bd["type"].as_str().unwrap_or("dynamic") != "static";
            let half = (hi - lo) * 0.5 * scale;
            let shape = match bd["shape"].as_str().unwrap_or("auto") {
                "sphere" => Shape::Sphere(half.max_comp()),
                "box" => Shape::Box(half),
                _ => {
                    if od["shape"].as_str() == Some("sphere") { Shape::Sphere(half.max_comp()) } else { Shape::Box(half.max(V3::splat(0.005))) }
                }
            };
            let mass = if dynamic { f(&bd["mass"], 1.0) } else { 0.0 };
            let mut b = Body::new(shape, mass, p0 + r0.rotate(center * scale), r0);
            b.rest = f(&bd["restitution"], 0.25);
            b.fric = f(&bd["friction"], 0.6);
            b.v = vec3(&bd["velocity"], V3::ZERO);
            b.w = vec3(&bd["spin"], V3::ZERO);
            bodies.push((objects.len(), b, center, scale));
        }
        objects.push(Object { name, mesh: mesh_id, slots, anim, center });
    }

    // physics -> baked tracks
    if !bodies.is_empty() {
        let ph = &j["physics"];
        let hz = f(&ph["hz"], 240.0);
        let ground = if ph["ground"].is_null() { Some(0.0) } else { ph["ground"].as_f64().map(|g| g as f32) };
        let mut bs: Vec<Body> = bodies.iter().map(|b| b.1.clone()).collect();
        let t0 = out.start as f32 / out.fps;
        eprintln!("  physics: simulating {} bodies for {:.2}s at {hz} Hz", bs.len(), duration);
        let rec = physics::simulate(&mut bs, vec3(&ph["gravity"], v3(0.0, -9.81, 0.0)), ground, duration + 0.1, hz);
        for ((oi, _b, c, s), samples) in bodies.iter().zip(rec) {
            if bs[0].inv_m == 0.0 && samples.iter().all(|x| x.0 == samples[0].0) {
                // static: nothing to bake
            }
            let baked: Vec<(V3, Quat)> = samples.iter().map(|(p, r)| (*p - r.rotate(*c * *s), *r)).collect();
            objects[*oi].anim.baked = Some((t0, 1.0 / hz, baked));
        }
    }

    // camera
    let c = &j["camera"];
    let keys = &c["keys"];
    let target_track = |d: V3| track_v3(keys, "target", true, |v| v).unwrap_or(Track::constant(vec3(&c["target"], d)));
    let path = if c["orbit"].is_object() {
        let ob = &c["orbit"];
        let (r0, r1) = pair(&ob["radius"], (4.0, 4.0));
        let (h0, h1) = pair(&ob["height"], (1.5, 1.5));
        let (a0, a1) = pair(&ob["angle"], (0.0, 90.0));
        let (t0, t1) = pair(&ob["time"], (out.start as f32 / out.fps, out.end as f32 / out.fps));
        let center = vec3(&ob["center"], V3::ZERO);
        CamPath::Orbit {
            center,
            r0,
            r1,
            h0,
            h1,
            a0,
            a1,
            t0,
            t1,
            ease: Ease::parse(ob["ease"].as_str().unwrap_or("in_out")),
            target: Track::constant(vec3(&ob["target"], center + v3(0.0, h0 * 0.5, 0.0))),
        }
    } else {
        CamPath::Keys {
            pos: track_v3(keys, "position", true, |v| v).unwrap_or(Track::constant(vec3(&c["position"], v3(0.0, 1.6, 5.0)))),
            target: target_track(V3::ZERO),
        }
    };
    let focus = match &c["focus"] {
        Value::Number(n) => Focus::Distance(Track::constant(n.as_f64().unwrap() as f32)),
        Value::String(s) if s != "target" => Focus::Object(s.clone()),
        _ => {
            if keys.as_array().map(|a| a.iter().any(|k| !k["focus"].is_null())).unwrap_or(false) {
                Focus::Distance(track_f(keys, "focus", 3.0))
            } else {
                Focus::Target
            }
        }
    };
    let camera = CameraAnim {
        path,
        lens_mm: track_f(keys, "lens", f(&c["lens"], 35.0)),
        fstop: track_f(keys, "fstop", f(&c["fstop"], 4.0)),
        roll: track_f(keys, "roll", f(&c["roll"], 0.0)),
        focus,
        handheld: f(&c["handheld"], 0.0),
        handheld_freq: f(&c["handheld_freq"], 0.7),
        sensor_mm: f(&c["sensor"], 36.0),
        shutter_deg: f(&c["shutter"], 180.0),
    };

    let has_cutouts = materials.iter().any(|m| m.alpha_cutoff > 0.0 && m.albedo.is_some());
    Ok(Scene { meshes, humans, has_cutouts, materials, objects, env, sun, lights, camera, out })
}
