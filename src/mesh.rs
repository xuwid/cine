// Triangle meshes: glTF-binary (.glb) loader (Sculta exports these) + primitive generators.
use crate::math::*;
use serde_json::Value;

#[derive(Clone, Default)]
pub struct Mesh {
    pub pos: Vec<V3>,
    pub nrm: Vec<V3>,
    pub uv: Vec<[f32; 2]>,
    pub tri: Vec<[u32; 3]>,
    pub mat: Vec<u32>, // material slot per triangle (index into the owner's slot list)
}

impl Mesh {
    pub fn bounds(&self) -> (V3, V3) {
        let mut lo = V3::splat(f32::MAX);
        let mut hi = V3::splat(f32::MIN);
        for p in &self.pos {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        (lo, hi)
    }
    fn append(&mut self, o: &Mesh, xf: &Xf, slot_map: &[u32]) {
        let base = self.pos.len() as u32;
        let inv = xf.inverse();
        self.pos.extend(o.pos.iter().map(|p| xf.point(*p)));
        self.nrm.extend(o.nrm.iter().map(|n| inv.normal_from_inv(*n)));
        self.uv.extend(o.uv.iter().copied());
        self.tri.extend(o.tri.iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
        self.mat.extend(o.mat.iter().map(|m| slot_map[*m as usize]));
    }
    /// Recompute smooth vertex normals when a file has none.
    fn fill_normals(&mut self) {
        if self.nrm.len() == self.pos.len() {
            return;
        }
        self.nrm = vec![V3::ZERO; self.pos.len()];
        for t in &self.tri {
            let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
            let n = (b - a).cross(c - a);
            for &i in t {
                self.nrm[i as usize] += n;
            }
        }
        for n in &mut self.nrm {
            *n = n.norm();
        }
    }
}

/// Material as authored in the glTF file (PBR metallic-roughness factors).
#[derive(Clone, Debug)]
pub struct GlbMat {
    pub name: String,
    pub base: V3,
    pub alpha: f32,
    pub metallic: f32,
    pub rough: f32,
    pub emission: V3,
    pub transmission: f32,
}

fn srgb_to_lin_noop(v: f32) -> f32 {
    v // glTF factors are already linear
}

pub fn load_glb(path: &str, only_nodes: &[String]) -> Result<(Mesh, Vec<GlbMat>), String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if data.len() < 20 || &data[0..4] != b"glTF" {
        return Err(format!("{path}: not a .glb file"));
    }
    let u32at = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as usize;
    let jlen = u32at(12);
    let json: Value = serde_json::from_slice(&data[20..20 + jlen]).map_err(|e| e.to_string())?;
    let bin: &[u8] = if data.len() > 20 + jlen + 8 { &data[28 + jlen..28 + jlen + u32at(20 + jlen)] } else { &[] };

    let mats: Vec<GlbMat> = json["materials"]
        .as_array()
        .map(|a| {
            a.iter()
                .enumerate()
                .map(|(i, m)| {
                    let p = &m["pbrMetallicRoughness"];
                    let bc = p["baseColorFactor"].as_array().map(|c| c.iter().map(|x| x.as_f64().unwrap_or(1.0) as f32).collect::<Vec<_>>()).unwrap_or(vec![1.0; 4]);
                    let em = m["emissiveFactor"].as_array().map(|c| c.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<_>>()).unwrap_or(vec![0.0; 3]);
                    GlbMat {
                        name: m["name"].as_str().map(String::from).unwrap_or(format!("mat{i}")),
                        base: v3(srgb_to_lin_noop(bc[0]), bc[1], bc[2]),
                        alpha: bc.get(3).copied().unwrap_or(1.0),
                        metallic: p["metallicFactor"].as_f64().unwrap_or(1.0) as f32,
                        rough: p["roughnessFactor"].as_f64().unwrap_or(1.0) as f32,
                        emission: v3(em[0], em[1], em[2]),
                        transmission: m["extensions"]["KHR_materials_transmission"]["transmissionFactor"].as_f64().unwrap_or(0.0) as f32,
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let mut mats = mats;
    let default_slot = mats.len() as u32;
    mats.push(GlbMat { name: "default".into(), base: V3::splat(0.6), alpha: 1.0, metallic: 0.0, rough: 0.6, emission: V3::ZERO, transmission: 0.0 });

    let accessor = |idx: usize| -> Result<(Vec<f32>, usize), String> {
        let a = &json["accessors"][idx];
        let bv = &json["bufferViews"][a["bufferView"].as_u64().ok_or("sparse accessors unsupported")? as usize];
        let count = a["count"].as_u64().unwrap_or(0) as usize;
        let ncomp = match a["type"].as_str().unwrap_or("SCALAR") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            t => return Err(format!("accessor type {t} unsupported")),
        };
        let ct = a["componentType"].as_u64().unwrap_or(5126);
        let csize = match ct {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            _ => 4,
        };
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let stride = bv["byteStride"].as_u64().map(|s| s as usize).unwrap_or(csize * ncomp);
        let mut out = Vec::with_capacity(count * ncomp);
        for i in 0..count {
            for c in 0..ncomp {
                let o = off + i * stride + c * csize;
                let b = &bin[o..o + csize];
                out.push(match ct {
                    5126 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                    5123 => u16::from_le_bytes([b[0], b[1]]) as f32,
                    5121 => b[0] as f32,
                    _ => return Err(format!("componentType {ct} unsupported")),
                });
            }
        }
        Ok((out, ncomp))
    };

    // Build each glTF mesh once.
    let mut gmeshes: Vec<Mesh> = Vec::new();
    for m in json["meshes"].as_array().cloned().unwrap_or_default() {
        let mut mesh = Mesh::default();
        for p in m["primitives"].as_array().cloned().unwrap_or_default() {
            if p["mode"].as_u64().unwrap_or(4) != 4 {
                continue;
            }
            let at = &p["attributes"];
            let (pos, _) = accessor(at["POSITION"].as_u64().ok_or("primitive without POSITION")? as usize)?;
            let mut prim = Mesh::default();
            prim.pos = pos.chunks(3).map(V3::from_slice).collect();
            if let Some(i) = at["NORMAL"].as_u64() {
                prim.nrm = accessor(i as usize)?.0.chunks(3).map(V3::from_slice).collect();
            }
            if let Some(i) = at["TEXCOORD_0"].as_u64() {
                prim.uv = accessor(i as usize)?.0.chunks(2).map(|c| [c[0], c[1]]).collect();
            } else {
                prim.uv = vec![[0.0, 0.0]; prim.pos.len()];
            }
            let idx: Vec<u32> = match p["indices"].as_u64() {
                Some(i) => accessor(i as usize)?.0.iter().map(|x| *x as u32).collect(),
                None => (0..prim.pos.len() as u32).collect(),
            };
            prim.tri = idx.chunks(3).filter(|c| c.len() == 3).map(|c| [c[0], c[1], c[2]]).collect();
            let slot = p["material"].as_u64().map(|x| x as u32).unwrap_or(default_slot);
            prim.mat = vec![slot; prim.tri.len()];
            prim.fill_normals();
            let ident: Vec<u32> = (0..mats.len() as u32).collect();
            mesh.append(&prim, &Xf::ID, &ident);
        }
        gmeshes.push(mesh);
    }

    // Walk the node graph, baking world transforms.
    let nodes = json["nodes"].as_array().cloned().unwrap_or_default();
    let scene = json["scene"].as_u64().unwrap_or(0) as usize;
    let roots: Vec<usize> = json["scenes"][scene]["nodes"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
        .unwrap_or_else(|| (0..nodes.len()).collect());
    let mut out = Mesh::default();
    let ident: Vec<u32> = (0..mats.len() as u32).collect();
    let mut stack: Vec<(usize, Xf, bool)> = roots.iter().map(|r| (*r, Xf::ID, only_nodes.is_empty())).collect();
    while let Some((ni, parent, included)) = stack.pop() {
        let n = &nodes[ni];
        let local = if let Some(m) = n["matrix"].as_array() {
            Xf::from_cols16(&m.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<_>>())
        } else {
            let f = |k: &str, d: &[f32]| n[k].as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<_>>()).unwrap_or(d.to_vec());
            let t = f("translation", &[0.0, 0.0, 0.0]);
            let r = f("rotation", &[0.0, 0.0, 0.0, 1.0]);
            let s = f("scale", &[1.0, 1.0, 1.0]);
            Xf::trs(V3::from_slice(&t), Quat { w: r[3], v: v3(r[0], r[1], r[2]) }, V3::from_slice(&s))
        };
        let world = parent.mul(&local);
        let name = n["name"].as_str().unwrap_or("");
        let inc = included || only_nodes.iter().any(|o| o == name);
        if inc {
            if let Some(mi) = n["mesh"].as_u64() {
                out.append(&gmeshes[mi as usize], &world, &ident);
            }
        }
        for c in n["children"].as_array().cloned().unwrap_or_default() {
            stack.push((c.as_u64().unwrap_or(0) as usize, world, inc));
        }
    }
    if out.tri.is_empty() {
        return Err(format!("{path}: no triangles (node filter {only_nodes:?})"));
    }
    Ok((out, mats))
}

// ---------------- primitives (all use material slot 0) ----------------
pub fn plane(sx: f32, sz: f32) -> Mesh {
    let (x, z) = (sx * 0.5, sz * 0.5);
    Mesh {
        pos: vec![v3(-x, 0.0, -z), v3(x, 0.0, -z), v3(x, 0.0, z), v3(-x, 0.0, z)],
        nrm: vec![v3(0.0, 1.0, 0.0); 4],
        uv: vec![[0.0, 0.0], [sx, 0.0], [sx, sz], [0.0, sz]],
        tri: vec![[0, 2, 1], [0, 3, 2]],
        mat: vec![0, 0],
    }
}

pub fn cuboid(h: V3) -> Mesh {
    let mut m = Mesh::default();
    let faces = [
        (v3(1.0, 0.0, 0.0), v3(0.0, 0.0, -1.0), v3(0.0, 1.0, 0.0)),
        (v3(-1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0), v3(0.0, 1.0, 0.0)),
        (v3(0.0, 1.0, 0.0), v3(1.0, 0.0, 0.0), v3(0.0, 0.0, -1.0)),
        (v3(0.0, -1.0, 0.0), v3(1.0, 0.0, 0.0), v3(0.0, 0.0, 1.0)),
        (v3(0.0, 0.0, 1.0), v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0)),
        (v3(0.0, 0.0, -1.0), v3(-1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0)),
    ];
    for (n, u, v) in faces {
        let b = m.pos.len() as u32;
        for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = n + u * su + v * sv;
            m.pos.push(p * h);
            m.nrm.push(n);
            m.uv.push([(su + 1.0) * 0.5, (sv + 1.0) * 0.5]);
        }
        m.tri.push([b, b + 1, b + 2]);
        m.tri.push([b, b + 2, b + 3]);
    }
    m.mat = vec![0; m.tri.len()];
    m
}

pub fn sphere(r: f32, seg: u32) -> Mesh {
    let mut m = Mesh::default();
    let rings = seg / 2;
    for i in 0..=rings {
        let th = std::f32::consts::PI * i as f32 / rings as f32;
        for j in 0..=seg {
            let ph = 2.0 * std::f32::consts::PI * j as f32 / seg as f32;
            let n = v3(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
            m.pos.push(n * r);
            m.nrm.push(n);
            m.uv.push([j as f32 / seg as f32, i as f32 / rings as f32]);
        }
    }
    for i in 0..rings {
        for j in 0..seg {
            let a = i * (seg + 1) + j;
            let b = a + seg + 1;
            m.tri.push([a, a + 1, b]);
            m.tri.push([a + 1, b + 1, b]);
        }
    }
    m.mat = vec![0; m.tri.len()];
    m
}
