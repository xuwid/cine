// Parametric human from the MakeHuman CC0 base mesh: ethnic/gender targets, height,
// default skeleton + skin weights, clothing / hair / beard shells, eyes, and a
// procedural bhangra dance. Posed with linear-blend skinning each frame.
use crate::math::*;
use crate::mesh::Mesh;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const SLOTS: [&str; 10] = ["skin", "hair", "beard", "sweater", "shirt", "pants", "shoes", "eye", "iris", "pupil"];
const SKIN: u32 = 0;
const HAIR: u32 = 1;
const BEARD: u32 = 2;
const SWEATER: u32 = 3;
const SHIRT: u32 = 4;
const PANTS: u32 = 5;
const SHOES: u32 = 6;
const EYE: u32 = 7;
const IRIS: u32 = 8;
const PUPIL: u32 = 9;

pub(crate) struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub head: V3,
}

pub struct Human {
    pub(crate) rest: Vec<V3>,
    tri: Vec<[u32; 3]>,
    mat: Vec<u32>,
    infl: Vec<[(u16, f32); 4]>,
    pub(crate) bones: Vec<Bone>, // parents always precede children
    idx: HashMap<String, usize>,
    pub dance: String,
    pub eyes: (V3, V3),                         // rest eye centres (left, right)
    pub motion: Option<crate::mocap::Motion>,   // captured animation (dance = "mocap:...")
}

fn read(p: &Path) -> Result<String, String> {
    std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Human {
    /// ethnic = [african, asian, caucasian] (normalised); height in metres.
    /// `shape`: extra MakeHuman targets (e.g. "head/head-round" -> 0.5), fetched on demand.
    pub fn build(dir: &Path, ethnic: [f32; 3], height: f32, dance: &str, shape: &[(String, f32)]) -> Result<Human, String> {
        // --- fetch MakeHuman CC0 data on first use ---
        for f in ["3dobjs/base.obj", "rigs/default.mhskel", "rigs/default_weights.mhw"] {
            let file = dir.join(f);
            if !file.exists() {
                std::fs::create_dir_all(file.parent().unwrap()).map_err(|e| e.to_string())?;
                eprintln!("  fetching MakeHuman {f}");
                crate::assets::curl(&format!("https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/{f}"), &file)?;
            }
        }
        // --- base mesh (decimetres) ---
        let obj = read(&dir.join("3dobjs/base.obj"))?;
        let mut pos: Vec<V3> = Vec::new();
        let mut quads: Vec<Vec<u32>> = Vec::new();
        let mut groups: HashMap<String, Vec<u32>> = HashMap::new();
        let mut g = String::new();
        for l in obj.lines() {
            let mut it = l.split_whitespace();
            match it.next() {
                Some("v") => {
                    let c: Vec<f32> = it.filter_map(|x| x.parse().ok()).collect();
                    pos.push(v3(c[0], c[1], c[2]));
                }
                Some("g") => g = it.next().unwrap_or("").to_string(),
                Some("f") => {
                    let f: Vec<u32> = it.filter_map(|x| x.split('/').next()?.parse::<u32>().ok()).map(|i| i - 1).collect();
                    if g == "body" {
                        quads.push(f);
                    } else {
                        groups.entry(g.clone()).or_default().extend(f);
                    }
                }
                _ => {}
            }
        }
        // --- targets ---
        let s: f32 = ethnic.iter().sum::<f32>().max(1e-6);
        let mut tl: Vec<(String, f32)> = ["african-male-young", "asian-male-young", "caucasian-male-young"].iter().zip(ethnic).map(|(n, w)| (n.to_string(), w / s)).collect();
        tl.extend(shape.iter().cloned());
        for (name, w) in tl {
            if w == 0.0 {
                continue;
            }
            let file = dir.join(format!("targets/{name}.target"));
            if !file.exists() {
                let base = if name.contains('/') { "" } else { "macrodetails/" };
                std::fs::create_dir_all(file.parent().unwrap()).map_err(|e| e.to_string())?;
                eprintln!("  fetching MakeHuman target {name}");
                crate::assets::curl(&format!("https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/targets/{base}{name}.target"), &file)?;
            }
            for l in read(&file)?.lines() {
                if l.starts_with('#') {
                    continue;
                }
                let c: Vec<f32> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                if c.len() == 4 {
                    pos[c[0] as usize] += v3(c[1], c[2], c[3]) * w;
                }
            }
        }
        // --- normalise to metres, feet on y=0, requested height ---
        let used: Vec<u32> = {
            let mut u = vec![false; pos.len()];
            quads.iter().flatten().for_each(|&i| u[i as usize] = true);
            (0..pos.len() as u32).filter(|&i| u[i as usize]).collect()
        };
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for &i in &used {
            lo = lo.min(pos[i as usize].y);
            hi = hi.max(pos[i as usize].y);
        }
        let k = height / (hi - lo);
        for p in pos.iter_mut() {
            *p = v3(p.x * k, (p.y - lo) * k, p.z * k);
        }
        let centroid = |vs: &[u32]| vs.iter().fold(V3::ZERO, |a, &i| a + pos[i as usize]) / vs.len().max(1) as f32;

        // --- skeleton ---
        let sk: Value = serde_json::from_str(&read(&dir.join("rigs/default.mhskel"))?).map_err(|e| e.to_string())?;
        let joints = &sk["joints"];
        let jpos = |name: &str| -> V3 {
            let vs: Vec<u32> = joints[name].as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as u32)).collect()).unwrap_or_default();
            centroid(&vs)
        };
        let bmap = sk["bones"].as_object().ok_or("mhskel: no bones")?;
        let mut bones: Vec<Bone> = Vec::new();
        let mut idx: HashMap<String, usize> = HashMap::new();
        // topological order
        let mut pending: Vec<&String> = bmap.keys().collect();
        while !pending.is_empty() {
            let before = pending.len();
            pending.retain(|n| {
                let b = &bmap[*n];
                let parent = b["parent"].as_str();
                if parent.map_or(true, |p| idx.contains_key(p)) {
                    idx.insert((*n).clone(), bones.len());
                    bones.push(Bone { name: (*n).clone(), parent: parent.map(|p| idx[p]), head: jpos(b["head"].as_str().unwrap_or("")) });
                    false
                } else {
                    true
                }
            });
            if pending.len() == before {
                return Err("mhskel: cyclic or orphan bones".into());
            }
        }
        // --- weights (top 4 per vertex) ---
        let wj: Value = serde_json::from_str(&read(&dir.join("rigs/default_weights.mhw"))?).map_err(|e| e.to_string())?;
        let mut vw: Vec<Vec<(u16, f32)>> = vec![Vec::new(); pos.len()];
        for (bn, list) in wj["weights"].as_object().ok_or("mhw: no weights")? {
            let Some(&bi) = idx.get(bn) else { continue };
            for e in list.as_array().into_iter().flatten() {
                let (v, w) = (e[0].as_u64().unwrap_or(0) as usize, e[1].as_f64().unwrap_or(0.0) as f32);
                if v < vw.len() {
                    vw[v].push((bi as u16, w));
                }
            }
        }
        let top4 = |l: &Vec<(u16, f32)>| -> [(u16, f32); 4] {
            let mut l = l.clone();
            l.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut o = [(0u16, 0f32); 4];
            let s: f32 = l.iter().take(4).map(|x| x.1).sum::<f32>().max(1e-6);
            for (i, x) in l.iter().take(4).enumerate() {
                o[i] = (x.0, x.1 / s);
            }
            if l.is_empty() {
                o[0] = (0, 1.0);
            }
            o
        };

        // --- landmarks for region masks ---
        let b = |n: &str| idx.get(n).map(|&i| bones[i].head).unwrap_or(V3::ZERO);
        let le = centroid(groups.get("joint-l-eye").map(|v| v.as_slice()).unwrap_or(&[]));
        let re = centroid(groups.get("joint-r-eye").map(|v| v.as_slice()).unwrap_or(&[]));
        let eye = (le + re) * 0.5;
        if std::env::var_os("CINE_DEBUG").is_some() {
            eprintln!("  eyes L {le:?} R {re:?}");
        }
        let neck = b("neck01");
        let ankle = b("foot.L").y;
        let waist = b("spine04").y.min(b("spine05").y + 0.04);
        let is_desc = |mut i: usize, anc: usize| loop {
            if i == anc {
                return true;
            }
            match bones[i].parent {
                Some(p) => i = p,
                None => return false,
            }
        };
        let head_i = idx["head"];
        let dom = |v: usize| top4(&vw[v])[0].0 as usize;
        let named = |v: usize, keys: &[&str]| {
            let n = &bones[dom(v)].name;
            keys.iter().any(|k| n.starts_with(k))
        };

        // --- rest normals for shell offsets ---
        let mut tris: Vec<[u32; 3]> = Vec::new();
        for q in &quads {
            for i in 1..q.len() - 1 {
                tris.push([q[0], q[i], q[i + 1]]);
            }
        }
        let nrm = vertex_normals(&pos, &tris);

        // --- regions ---
        #[derive(PartialEq, Clone, Copy)]
        enum R {
            Skin,
            Hair(f32),
            Beard,
            Sweater,
            Collar,
            Pants,
            Shoes,
        }
        let region = |v: usize| -> R {
            let p = pos[v];
            let d = p - eye;
            let in_head = is_desc(dom(v), head_i) || (named(v, &["neck0"]) && p.y > neck.y + 0.06);
            if in_head {
                let front = d.z > -0.03;
                // hair: top, sides above ears, back of head
                let hair_line = if front { 0.065 } else if d.z > -0.08 { 0.03 } else { -0.06 };
                if d.y > hair_line && !(d.z > -0.06 && d.x.abs() > 0.06 && d.y < 0.03) {
                    let top = smooth(0.02, 0.11, d.y) * smooth(-0.14, -0.02, d.z).max(0.4);
                    return R::Hair(0.007 + 0.03 * top);
                }
                // brows
                if d.y > 0.012 && d.y < 0.024 && d.x.abs() > 0.012 && d.x.abs() < 0.052 && front {
                    return R::Hair(0.0025);
                }
                // beard + moustache (keep lips and upper cheeks clean)
                let lips = d.x.abs() < 0.026 && d.y > -0.083 && d.y < -0.062 && d.z > 0.0;
                // cheek line: from the mouth corner rising diagonally to the sideburn
                let cheek = -0.066 + 0.5 * (d.x.abs() - 0.03).max(0.0);
                let beard = d.y < cheek && d.z > -0.085 && !lips;
                let tache = d.x.abs() < 0.034 && d.y > -0.064 && d.y < -0.05 && d.z > 0.0;
                if beard || tache {
                    return R::Beard;
                }
                return R::Skin;
            }
            if named(v, &["foot", "toe"]) || (named(v, &["lowerleg"]) && p.y < ankle + 0.03) {
                return R::Shoes;
            }
            if named(v, &["wrist", "finger", "metacarpal", "thumb"]) {
                return R::Skin;
            }
            if named(v, &["upperleg", "lowerleg"]) || (named(v, &["pelvis", "root", "spine05"]) && p.y < waist) {
                return R::Pants;
            }
            if named(v, &["neck0"]) {
                return if p.y < neck.y + 0.035 { R::Collar } else { R::Skin };
            }
            R::Sweater
        };
        let regions: Vec<R> = (0..pos.len()).map(region).collect();

        // --- assemble: body (skin) + shells, compacted ---
        let mut out_pos: Vec<V3> = Vec::new();
        let mut infl: Vec<[(u16, f32); 4]> = Vec::new();
        let mut out_tri: Vec<[u32; 3]> = Vec::new();
        let mut out_mat: Vec<u32> = Vec::new();
        let mut add_layer = |regs: &[R], sel: &dyn Fn(R, V3) -> Option<(u32, f32)>| {
            let mut remap: HashMap<u32, u32> = HashMap::new();
            for t in &tris {
                let rs = t.map(|v| sel(regs[v as usize], pos[v as usize]));
                if rs.iter().any(|r| r.is_none()) {
                    continue;
                }
                let slot = rs[0].unwrap().0;
                let mut nt = [0u32; 3];
                for (j, &v) in t.iter().enumerate() {
                    let off = rs[j].unwrap().1;
                    nt[j] = *remap.entry(v).or_insert_with(|| {
                        out_pos.push(pos[v as usize] + nrm[v as usize] * off);
                        infl.push(top4(&vw[v as usize]));
                        out_pos.len() as u32 - 1
                    });
                }
                out_tri.push(nt);
                out_mat.push(slot);
            }
        };
        // skin everywhere the clothes don't fully cover (keeps hands/neck/face watertight)
        add_layer(&regions, &|r, _| (r != R::Shoes).then_some((SKIN, 0.0))); // feet are fully inside the shoes
        let mut scalp: Vec<R> = regions.iter().map(|r| if matches!(r, R::Hair(o) if *o > 0.005) { *r } else { R::Skin }).collect();
        for _ in 0..2 {
            let mut edge = vec![false; scalp.len()];
            for t in &tris {
                let h = t.iter().filter(|&&v| scalp[v as usize] != R::Skin).count();
                if h > 0 && h < 3 {
                    t.iter().for_each(|&v| edge[v as usize] = true);
                }
            }
            scalp.iter_mut().zip(&edge).for_each(|(r, e)| if *e { *r = R::Skin });
        }
        add_layer(&scalp, &|r, _| match r {
            R::Hair(_) => Some((HAIR, 0.003)),
            _ => None,
        });
        // sweater overlaps the jeans waistband so no skin shows between them
        add_layer(&regions, &|r, p| match r {
            R::Sweater => Some((SWEATER, 0.011)),
            R::Pants if p.y > waist - 0.07 => Some((SWEATER, 0.014)),
            R::Collar => Some((SWEATER, 0.013)),
            _ => None,
        });
        add_layer(&regions, &|r, _| (r == R::Collar).then_some((SHIRT, 0.006)));
        add_layer(&regions, &|r, p| match r {
            R::Pants => Some((PANTS, 0.008)),
            R::Shoes if p.y > ankle - 0.02 => Some((PANTS, 0.008)), // hem overlaps the shoe collar
            _ => None,
        });
        add_layer(&regions, &|r, _| matches!(r, R::Shoes).then_some((SHOES, 0.026)));
        // round the toes off into a shoe: Laplacian-smooth the shoe shell (last layer added, so contiguous)
        {
            let shoe0 = out_tri.iter().zip(&out_mat).filter(|x| *x.1 == SHOES).flat_map(|x| *x.0).min().unwrap_or(0) as usize;
            let n = out_pos.len() - shoe0;
            let mut nb: Vec<Vec<usize>> = vec![Vec::new(); n];
            for t in out_tri.iter().zip(&out_mat).filter(|x| *x.1 == SHOES).map(|x| x.0) {
                for j in 0..3 {
                    let (a, b) = (t[j] as usize - shoe0, t[(j + 1) % 3] as usize - shoe0);
                    nb[a].push(b);
                    nb[b].push(a);
                }
            }
            for _ in 0..15 {
                let prev: Vec<V3> = out_pos[shoe0..].to_vec();
                for i in 0..n {
                    if !nb[i].is_empty() {
                        let avg = nb[i].iter().fold(V3::ZERO, |a, &j| a + prev[j]) / nb[i].len() as f32;
                        out_pos[shoe0 + i] = prev[i].lerp(avg, 0.6);
                    }
                }
            }
        }
        // strands: scalp hair, beard and brows as tapered ribbons, skinned with their root vertex
        let head_c = eye + v3(0.0, 0.03, -0.085);
        let mut rng = Rng::new(0x5eed);
        for t in &tris {
            let rs = t.map(|v| regions[v as usize]);
            let kind = match rs {
                [R::Hair(a), R::Hair(b), R::Hair(c)] if a > 0.005 && b > 0.005 && c > 0.005 => 0, // scalp
                [R::Hair(_), R::Hair(_), R::Hair(_)] => 2,                                       // brows
                [R::Beard, R::Beard, R::Beard] => 1,
                _ => continue,
            };
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            let area = (b - a).cross(c - a).len() * 0.5;
            let density = [3.2e5, 1.1e6, 1.6e6][kind];
            let count = (area * density + rng.f()) as usize;
            let wts = top4(&vw[t[0] as usize]);
            for _ in 0..count {
                let (mut u, mut v) = (rng.f(), rng.f());
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let w = 1.0 - u - v;
                let n = (nrm[t[0] as usize] * w + nrm[t[1] as usize] * u + nrm[t[2] as usize] * v).norm();
                let root = a * w + b * u + c * v + n * 0.0015;
                let jit = v3(rng.f() - 0.5, rng.f() - 0.5, rng.f() - 0.5);
                let (segs, len, width, slot): (usize, f32, f32, u32);
                let mut pts: Vec<V3> = vec![root];
                match kind {
                    0 => {
                        // swept back on top, combed down-and-back on the sides; volume at the front
                        let top = smooth(0.2, 0.75, n.y);
                        let front = smooth(-0.13, 0.0, root.z - eye.z);
                        let flow = v3(0.0, -0.7, -1.0).lerp(v3(0.0, 0.3, -1.0), top) + jit * 0.18;
                        len = (0.035 + 0.06 * top) * (0.8 + 0.4 * rng.f());
                        let lift = (0.004 + 0.014 * top * (0.4 + 0.6 * front)) * (0.7 + 0.6 * rng.f());
                        segs = 8;
                        width = 0.00035;
                        slot = HAIR;
                        let r0 = (root - head_c).len();
                        let mut dir = (flow - n * flow.dot(n)).norm();
                        let mut p = root;
                        for i in 1..=segs {
                            let f = i as f32 / segs as f32;
                            let q = p + dir * (len / segs as f32);
                            let radial = (q - head_c).norm();
                            // rise off the scalp, then settle back toward it at the tip
                            let h = lift * (f * std::f32::consts::PI * 0.9).sin().max(0.0) + 0.0015;
                            let np = head_c + radial * (r0 + h);
                            dir = (np - p).norm();
                            dir = (dir - radial * dir.dot(radial) * 0.5 + jit * 0.03).norm();
                            p = np;
                            pts.push(p);
                        }
                    }
                    1 => {
                        // short beard hair: out from the skin, combed downward
                        let down = v3(0.0, -1.0, 0.15);
                        let tdir = (down - n * down.dot(n)).norm();
                        len = 0.003 + 0.005 * rng.f();
                        segs = 2;
                        width = 0.00022;
                        slot = BEARD;
                        let d = (tdir * 0.75 + n * 0.55 + jit * 0.5).norm();
                        for i in 1..=segs {
                            pts.push(root + d * (len * i as f32 / segs as f32) - n * (0.0006 * (i * i) as f32));
                        }
                    }
                    _ => {
                        // brows: lie flat, pointing out toward the temples and slightly up
                        let side = v3(root.x.signum(), 0.35, 0.0);
                        let tdir = (side - n * side.dot(n)).norm();
                        len = 0.006 + 0.004 * rng.f();
                        segs = 2;
                        width = 0.0003;
                        slot = HAIR;
                        for i in 1..=segs {
                            pts.push(root + (tdir + n * 0.25 + jit * 0.3).norm() * (len * i as f32 / segs as f32));
                        }
                    }
                }
                let _ = len;
                // ribbon with a random twist about the strand so it catches light from all sides
                let th = rng.f() * std::f32::consts::PI;
                let base = out_pos.len() as u32;
                for (i, p) in pts.iter().enumerate() {
                    let tg = if i + 1 < pts.len() { pts[i + 1] - *p } else { *p - pts[i - 1] }.norm();
                    let side = (tg.cross(n) * th.cos() + n * th.sin()).norm();
                    let wd = width * (1.0 - 0.75 * i as f32 / segs as f32);
                    out_pos.push(*p + side * wd);
                    out_pos.push(*p - side * wd);
                    infl.push(wts);
                    infl.push(wts);
                }
                for i in 0..segs as u32 {
                    let (q0, q1) = (base + 2 * i, base + 2 * i + 2);
                    out_tri.push([q0, q0 + 1, q1 + 1]);
                    out_tri.push([q0, q1 + 1, q1]);
                    out_mat.push(slot);
                    out_mat.push(slot);
                }
            }
        }
        // eyes: spheres rigid to the eye bones
        for (c, bn) in [(le, "eye.L"), (re, "eye.R")] {
            let r = 0.0118;
            let bi = idx.get(bn).copied().unwrap_or(head_i) as u16;
            let sph = crate::mesh::sphere(r, 24);
            let base = out_pos.len() as u32;
            for p in &sph.pos {
                out_pos.push(c + *p - v3(0.0, 0.0, 0.002));
                infl.push([(bi, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]);
            }
            for t in &sph.tri {
                let ctr = (sph.pos[t[0] as usize] + sph.pos[t[1] as usize] + sph.pos[t[2] as usize]).norm();
                out_tri.push([t[0] + base, t[1] + base, t[2] + base]);
                out_mat.push(if ctr.z > 0.985 { PUPIL } else if ctr.z > 0.93 { IRIS } else { EYE });
            }
        }
        let _ = (SKIN, SHIRT);
        Ok(Human { rest: out_pos, tri: out_tri, mat: out_mat, infl, bones, idx, dance: dance.to_string(), eyes: (le, re), motion: None })
    }

    /// Posed, skinned mesh at time t (seconds).
    pub fn bone(&self, name: &str) -> Option<usize> {
        self.idx.get(name).copied()
    }

    /// Forward kinematics from per-bone local rotations (rest-aligned axes, about each bone head).
    /// Returns global rotations and the skinning transform per bone (head position = skin[i].point(rest head)).
    pub fn fk(&self, local: &HashMap<usize, Quat>) -> (Vec<Quat>, Vec<Xf>) {
        let mut gr: Vec<Quat> = Vec::with_capacity(self.bones.len());
        let mut skin: Vec<Xf> = Vec::with_capacity(self.bones.len());
        for (i, b) in self.bones.iter().enumerate() {
            let q = local.get(&i).copied().unwrap_or(Quat::ID);
            let (r, p) = match b.parent {
                Some(pi) => (gr[pi] * q, skin[pi].point(b.head)),
                None => (q, b.head),
            };
            gr.push(r);
            skin.push(Xf::trs(p - r.rotate(b.head), r, V3::ONE));
        }
        (gr, skin)
    }

    pub fn pose(&self, t: f32) -> Mesh {
        let (local, root) = match &self.motion {
            Some(m) => m.sample(t),
            None => (if self.dance == "bhangra" { self.bhangra(t) } else { HashMap::new() }, v3(0.0, self.hop(t), 0.0)),
        };
        let mut local = local;
        self.face_and_hands(t, &mut local);
        let (_, skin) = self.fk(&local);
        let mut pos: Vec<V3> = self
            .rest
            .iter()
            .zip(&self.infl)
            .map(|(p, inf)| inf.iter().filter(|x| x.1 > 0.0).fold(V3::ZERO, |a, &(bi, w)| a + skin[bi as usize].point(*p) * w))
            .collect();
        // plant: lowest point on the floor (plus hop height)
        let lo = pos.iter().fold(f32::MAX, |a, p| a.min(p.y));
        // root.y = hop / jump height; root.x,z = foot-lock shift (mocap)
        let shift = v3(root.x, root.y - lo, root.z);
        pos.iter_mut().for_each(|p| *p = *p + shift);
        let nrm = vertex_normals(&pos, &self.tri);
        Mesh { uv: vec![[0.0, 0.0]; pos.len()], pos, nrm, tri: self.tri.clone(), mat: self.mat.clone(), tan: Vec::new() }
    }

    /// Secondary animation layered on any body motion: blinks, eye darts, smile, shouts, fingers.
    /// CINE_EXPR="blink=1,jaw=1,smile=1,point=1,curl=1" forces values (for checking rig axes).
    pub(crate) fn face_and_hands(&self, t: f32, local: &mut HashMap<usize, Quat>) {
        let force: HashMap<String, f32> = std::env::var("CINE_EXPR")
            .unwrap_or_default()
            .split(',')
            .filter_map(|kv| kv.split_once('=').map(|(k, v)| (k.to_string(), v.parse().unwrap_or(0.0))))
            .collect();
        let hash = |i: i32, salt: u32| {
            let mut x = (i as u32).wrapping_mul(0x9E37_79B9) ^ salt.wrapping_mul(0x85EB_CA6B);
            x ^= x >> 15;
            x = x.wrapping_mul(0x2C1B_3C6D);
            x ^= x >> 12;
            (x & 0xFFFF) as f32 / 65535.0
        };
        // piecewise events on an irregular grid: returns (segment index, phase seconds into it)
        let segment = |t: f32, min: f32, max: f32, salt: u32| {
            let (mut i, mut s) = (0i32, 0.0f32);
            loop {
                let d = min + (max - min) * hash(i, salt);
                if s + d > t {
                    return (i, t - s, d);
                }
                s += d;
                i += 1;
            }
        };
        let get = |k: &str, v: f32| force.get(k).copied().unwrap_or(v);
        let rot = |axis: V3, deg: f32| Quat::axis_angle(axis, deg.to_radians());
        let mut add = |m: &mut HashMap<usize, Quat>, name: &str, q: Quat| {
            if let Some(i) = self.bone(name) {
                let e = m.entry(i).or_insert(Quat::ID);
                *e = *e * q;
            }
        };
        // blink every 2-5 s, 160 ms close-open
        let (_, ph, _) = segment(t, 2.0, 5.0, 1);
        let blink = get("blink", if ph < 0.16 { (ph / 0.16 * std::f32::consts::PI).sin() } else { 0.0 });
        // eye darts (saccades): hold a gaze 0.4-1.8 s, snap to the next in ~60 ms
        let (si, ph, _) = segment(t, 0.4, 1.8, 2);
        let gaze = |i: i32| v3((hash(i, 3) - 0.5) * 14.0, (hash(i, 4) - 0.5) * 7.0, 0.0);
        let g = gaze(si - 1).lerp(gaze(si), smooth(0.0, 0.06, ph));
        // shouts ("hoy!"): jaw opens for ~0.5 s every few seconds; a smile otherwise
        let (_, ph, _) = segment(t, 2.0, 4.0, 5);
        let shout = get("jaw", if ph < 0.5 { (ph / 0.5 * std::f32::consts::PI).sin().powf(0.7) } else { 0.0 });
        let smile = get("smile", 0.6);
        for s in [".L", ".R"] {
            let sg = if s == ".L" { 1.0 } else { -1.0 };
            add(local, &format!("eye{s}"), rot(v3(0.0, 1.0, 0.0), g.x) * rot(v3(1.0, 0.0, 0.0), -g.y));
            add(local, &format!("orbicularis03{s}"), rot(v3(1.0, 0.0, 0.0), LID * blink));
            add(local, &format!("orbicularis04{s}"), rot(v3(1.0, 0.0, 0.0), -LID * 0.25 * blink));
            // smile: cheeks rise (risorius03), lip corners (oris03 upper, oris07 lower) swing up and back
            // from their unweighted parents (rotating the weighted bones barely moves verts sitting at the pivot)
            add(local, &format!("risorius03{s}"), rot(v3(0.0, 0.0, 1.0), sg * 18.0 * smile));
            for b in ["oris04", "oris06"] {
                add(local, &format!("{b}{s}"), rot(v3(0.0, 0.0, 1.0), sg * SMILE * smile) * rot(v3(0.0, 1.0, 0.0), sg * SMILE * 0.6 * smile));
            }
            add(local, &format!("levator06{s}"), rot(v3(1.0, 0.0, 0.0), -6.0 * smile));
        }
        add(local, "jaw", rot(v3(1.0, 0.0, 0.0), JAW * (0.08 + shout)));

        // hands: relaxed curl; a raised hand points the index finger up (classic bhangra gesture)
        let (_, skin) = self.fk(local);
        let head = |n: &str| self.bone(n).map(|i| skin[i].point(self.bones[i].head)).unwrap_or(V3::ZERO);
        let captured = self.motion.as_ref().and_then(|m| m.curl(t));
        for (hi, s) in [".L", ".R"].into_iter().enumerate() {
            let raised = smooth(0.0, 0.15, head(&format!("wrist{s}")).y - head(&format!("upperarm01{s}")).y);
            let point = get("point", raised);
            let curl = get("curl", 1.0);
            for f in 1..=5 {
                // flex per joint, degrees: relaxed vs fist
                let (relaxed, fist) = if f == 1 { (10.0, 25.0) } else { (12.0 + 4.0 * f as f32, 80.0) };
                let amt = match captured {
                    // video mocap: each finger's measured curl (thumb flexes less)
                    Some(c) => c[hi * 5 + f - 1] * if f == 1 { 40.0 } else { fist },
                    None if f == 2 => relaxed * (1.0 - point),
                    None => relaxed + (fist - relaxed) * point,
                };
                for k in 1..=3 {
                    let name = format!("finger{f}-{k}{s}");
                    let Some(bi) = self.bone(&name) else { continue };
                    let ax = self.curl_axis(bi, s);
                    add(local, &name, Quat::axis_angle(ax, (amt * curl * if k == 1 { 0.8 } else { 1.0 }).to_radians()));
                }
            }
        }
    }

    #[cfg(test)]
    pub fn finger_reach(&self, t: f32) -> Vec<(String, f32)> {
        let mut local = HashMap::new();
        self.face_and_hands(t, &mut local);
        let (_, skin) = self.fk(&local);
        let at = |n: &str| self.bone(n).map(|i| skin[i].point(self.bones[i].head)).unwrap();
        (1..=5).map(|f| (format!("finger{f}"), (at(&format!("finger{f}-3.L")) - at("wrist.L")).len())).collect()
    }

    /// Flexion axis of a finger bone in rest space: perpendicular to the finger and the palm normal.
    fn curl_axis(&self, bi: usize, side: &str) -> V3 {
        let b = &self.bones[bi];
        let child = self.bones.iter().find(|c| c.parent == Some(bi)).map(|c| c.head);
        let dir = match child {
            Some(c) => c - b.head,
            None => b.head - self.bones[b.parent.unwrap()].head,
        }
        .norm();
        let across = self.bone(&format!("metacarpal4{side}")).zip(self.bone(&format!("metacarpal1{side}"))).map(|(a, c)| self.bones[a].head - self.bones[c].head).unwrap_or(v3(0.0, 0.0, 1.0));
        let palm = dir.cross(across).norm();
        palm.cross(dir).norm() * CURL_SIGN
    }

    fn hop(&self, t: f32) -> f32 {
        if self.dance != "bhangra" {
            return 0.0;
        }
        let w = smooth(3.2, 3.8, t);
        let ph = t * BEAT * std::f32::consts::PI; // one hop per beat
        0.035 * w * ph.sin().abs().powf(1.5)
    }

    /// Procedural bhangra: dhamaal (arms up, shoulder bounce) then alternating knee lifts.
    pub fn bhangra(&self, t: f32) -> HashMap<usize, Quat> {
        use std::f32::consts::PI;
        let mut m: HashMap<usize, Quat> = HashMap::new();
        let mut set = |name: &str, q: Quat| {
            if let Some(&i) = self.idx.get(name) {
                let e = m.entry(i).or_insert(Quat::ID);
                *e = q * *e;
            }
        };
        let rx = |a: f32| Quat::axis_angle(v3(1.0, 0.0, 0.0), a.to_radians());
        let ry = |a: f32| Quat::axis_angle(v3(0.0, 1.0, 0.0), a.to_radians());
        let rz = |a: f32| Quat::axis_angle(v3(0.0, 0.0, 1.0), a.to_radians());
        let intro = smooth(0.0, 0.6, t);
        let b = (t * BEAT * 2.0 * PI).sin(); // beat oscillator
        let bounce = (t * BEAT * 2.0 * PI).cos() * 0.5 + 0.5; // 1 on beat, 0 off
        let part2 = smooth(3.2, 3.8, t);
        let part1 = 1.0 - part2;
        // which leg lifts (alternate each beat), smoothed
        let side = (t * BEAT * PI).sin(); // +1 left, -1 right, crosses each beat
        let lift_l = smooth(0.1, 0.9, side) * part2;
        let lift_r = smooth(0.1, 0.9, -side) * part2;

        // ---- legs: soft knees bouncing on the beat, plus knee lifts ----
        let knee = (12.0 + 14.0 * bounce) * intro;
        for (sfx, lift) in [(".L", lift_l), (".R", lift_r)] {
            set(&format!("upperleg01{sfx}"), rx(-(knee * 0.55 + 70.0 * lift)));
            set(&format!("lowerleg01{sfx}"), rx(knee + 85.0 * lift));
            set(&format!("foot{sfx}"), rx(-knee * 0.45 + 25.0 * lift));
        }
        // ---- torso: lean, twist toward lifted knee, chest pop on beat ----
        let twist = 9.0 * (lift_l - lift_r);
        set("spine04", rx(4.0 * intro) * ry(twist * 0.5));
        set("spine02", rx((3.0 + 4.0 * b * part1) * intro) * ry(twist * 0.5));
        set("neck01", rx(-4.0 * b * intro));
        set("head", rx((-3.0 + 5.0 * bounce) * intro) * rz(3.0 * (t * BEAT * PI).sin() * intro));

        // ---- arms ----
        // part 1 (dhamaal): both arms high, shoulders bouncing
        // part 2: arm opposite the lifted knee goes up, the other punches out to the side
        for (sfx, sgn, lift_other) in [(".L", 1.0f32, lift_r), (".R", -1.0f32, lift_l)] {
            let up = part1 + part2 * (0.35 + 0.65 * lift_other);
            let raise = (95.0 + 12.0 * b * part1) * up + 30.0 * (1.0 - up);
            let fwd = 25.0 * (1.0 - up);
            set(&format!("clavicle{sfx}"), rz(sgn * (6.0 + 8.0 * bounce) * intro));
            set(&format!("upperarm01{sfx}"), ry(-sgn * fwd * intro) * rz(sgn * raise * intro));
            set(&format!("lowerarm01{sfx}"), rz(sgn * (20.0 + 15.0 * (1.0 - up)) * intro));
            set(&format!("wrist{sfx}"), rx(-25.0 * intro) * rz(sgn * 10.0 * b * intro));
        }
        m
    }
}

// rig axis signs/scales for the face and fingers (degrees at full strength)
const LID: f32 = 30.0;
const SMILE: f32 = 15.0;
const JAW: f32 = 14.0;
const CURL_SIGN: f32 = 1.0;
const BEAT: f32 = 2.0; // beats per second (~120 bpm dhol)

pub fn vertex_normals(pos: &[V3], tri: &[[u32; 3]]) -> Vec<V3> {
    let mut n = vec![V3::ZERO; pos.len()];
    for t in tri {
        let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
        let f = (b - a).cross(c - a);
        for &i in t {
            n[i as usize] += f;
        }
    }
    n.iter().map(|v| if v.len() > 0.0 { v.norm() } else { v3(0.0, 1.0, 0.0) }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn index_points_when_raised() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("scenes/assets/makehuman");
        if !dir.exists() {
            return;
        }
        let h = Human::build(&dir, [0.3, 0.3, 0.4], 1.75, "", &[]).unwrap();
        std::env::set_var("CINE_EXPR", "curl=1,point=1");
        let r = h.finger_reach(0.0);
        std::env::remove_var("CINE_EXPR");
        eprintln!("{r:?}");
        assert!(r[1].1 > r[2].1 * 1.2, "index should reach further than the curled middle finger: {r:?}");
    }

    #[test]
    fn builds_and_poses() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scenes/assets/makehuman");
        if !dir.join("3dobjs/base.obj").exists() {
            return;
        }
        let h = Human::build(&dir, [0.25, 0.3, 0.45], 1.63, "bhangra", &[]).unwrap();
        let rest = h.pose(0.0);
        let (lo, hi) = rest.bounds();
        assert!((hi.y - lo.y - 1.63).abs() < 0.08, "height {}", hi.y - lo.y);
        let m = h.pose(5.1);
        assert!(m.pos.iter().all(|p| p.is_finite()));
        assert!(m.pos.iter().fold(f32::MAX, |a, p| a.min(p.y)) >= -1e-4);
    }
}
