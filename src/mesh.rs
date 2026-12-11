// Triangle meshes: model import (glTF 2.0 .glb/.gltf with full PBR textures, OBJ+MTL) + primitive generators.
use crate::material::Tex;
use crate::math::*;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Default)]
pub struct Mesh {
    pub pos: Vec<V3>,
    pub nrm: Vec<V3>,
    pub uv: Vec<[f32; 2]>,
    pub tri: Vec<[u32; 3]>,
    pub mat: Vec<u32>, // material slot per triangle (index into the owner's slot list)
    pub tan: Vec<[f32; 4]>, // optional per-vertex tangent (xyz) + bitangent sign (w); empty = none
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
        if o.tan.len() == o.pos.len() {
            self.tan.extend(o.tan.iter().map(|t| {
                let v = xf.vector(v3(t[0], t[1], t[2]));
                [v.x, v.y, v.z, t[3]]
            }));
        } else {
            self.tan.extend(std::iter::repeat([0.0; 4]).take(o.pos.len()));
        }
        self.tri.extend(o.tri.iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
        self.mat.extend(o.mat.iter().map(|m| slot_map[*m as usize]));
    }
    /// Per-vertex tangents from UVs (for normal maps), Gram-Schmidt against the normal.
    fn fill_tangents(&mut self) {
        if self.tan.len() == self.pos.len() || self.uv.len() != self.pos.len() {
            return;
        }
        let n = self.pos.len();
        let (mut t1, mut t2) = (vec![V3::ZERO; n], vec![V3::ZERO; n]);
        for t in &self.tri {
            let [a, b, c] = t.map(|i| i as usize);
            let (e1, e2) = (self.pos[b] - self.pos[a], self.pos[c] - self.pos[a]);
            let (du1, dv1) = (self.uv[b][0] - self.uv[a][0], self.uv[b][1] - self.uv[a][1]);
            let (du2, dv2) = (self.uv[c][0] - self.uv[a][0], self.uv[c][1] - self.uv[a][1]);
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() < 1e-12 {
                continue;
            }
            let r = 1.0 / det;
            // image v runs downward, so the bitangent points along -v
            let (sd, td) = ((e1 * dv2 - e2 * dv1) * r, (e2 * du1 - e1 * du2) * -r);
            for i in [a, b, c] {
                t1[i] += sd;
                t2[i] += td;
            }
        }
        self.tan = (0..n)
            .map(|i| {
                let nn = self.nrm[i];
                let t = t1[i] - nn * nn.dot(t1[i]);
                if t.len() < 1e-9 {
                    return [0.0; 4];
                }
                let t = t.norm();
                let w = if nn.cross(t).dot(t2[i]) < 0.0 { -1.0 } else { 1.0 };
                [t.x, t.y, t.z, w]
            })
            .collect();
    }
    /// Recompute smooth vertex normals when a file has none.
    /// Recompute normals and tangents after the vertices moved (skinning).
    pub fn refresh_frame(&mut self) {
        self.nrm.clear();
        self.tan.clear();
        self.fill_normals();
        self.fill_tangents();
    }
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

/// Material as authored in the model file (glTF metallic-roughness model; OBJ/MTL mapped onto it).
#[derive(Clone)]
pub struct GlbMat {
    pub name: String,
    pub base: V3,
    pub alpha: f32,
    pub metallic: f32,
    pub rough: f32,
    pub emission: V3,
    pub transmission: f32,
    pub albedo: Option<Arc<Tex>>,
    pub mr: Option<Arc<Tex>>,
    pub normal: Option<Arc<Tex>>,
    pub normal_scale: f32,
    pub emissive: Option<Arc<Tex>>,
    pub alpha_cutoff: f32,
}

impl GlbMat {
    pub fn plain(name: &str, base: V3, metallic: f32, rough: f32) -> GlbMat {
        GlbMat { name: name.into(), base, alpha: 1.0, metallic, rough, emission: V3::ZERO, transmission: 0.0, albedo: None, mr: None, normal: None, normal_scale: 1.0, emissive: None, alpha_cutoff: 0.0 }
    }
}

/// Load any supported model: .glb, .gltf, .obj (by extension).
pub fn load_model(path: &str, only_nodes: &[String]) -> Result<(Mesh, Vec<GlbMat>), String> {
    let ext = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "obj" => load_obj(path),
        "gltf" | "glb" => load_gltf(path, only_nodes),
        e => Err(format!("{path}: unsupported model format .{e} (use .glb, .gltf or .obj; convert FBX/USD with Blender or assimp)")),
    }
}

fn b64(s: &str) -> Vec<u8> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    };
    let (mut out, mut acc, mut bits) = (Vec::new(), 0u32, 0);
    for v in s.bytes().filter_map(val) {
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

fn read_uri(uri: &str, dir: &Path) -> Result<Vec<u8>, String> {
    if let Some(i) = uri.strip_prefix("data:").and_then(|r| r.find(";base64,").map(|i| i + 5 + 8)) {
        return Ok(b64(&uri[i..]));
    }
    let p = dir.join(uri.replace("%20", " "));
    std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
}

pub fn load_gltf(path: &str, only_nodes: &[String]) -> Result<(Mesh, Vec<GlbMat>), String> {
    load_gltf_rig(path, only_nodes).map(|(m, mats, _)| (m, mats))
}

/// Skeleton + skin of a glTF file, in the vertex order of the mesh `load_gltf_rig` returns.
/// Every vertex is bound: skinned primitives via JOINTS_0/WEIGHTS_0 and the skin's inverse bind matrices,
/// unskinned meshes rigidly to their own node (eyes, hats, props parented to a bone).
pub struct GltfRig {
    pub names: Vec<String>,
    pub parent: Vec<Option<usize>>,
    pub local: Vec<Xf>,      // rest local transform per node
    pub world: Vec<Xf>,      // rest world transform per node
    pub binds: Vec<(usize, Xf)>, // (node, bind matrix: mesh space -> node space)
    pub vert: Vec<[(u32, f32); 4]>, // per vertex: (bind index, weight)
}

pub fn load_gltf_rig(path: &str, only_nodes: &[String]) -> Result<(Mesh, Vec<GlbMat>, Option<GltfRig>), String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let dir = Path::new(path).parent().unwrap_or(Path::new(".")).to_path_buf();
    let u32at = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as usize;
    let (json, glb_bin): (Value, Option<Vec<u8>>) = if data.len() >= 20 && &data[0..4] == b"glTF" {
        let jlen = u32at(12);
        let j = serde_json::from_slice(&data[20..20 + jlen]).map_err(|e| e.to_string())?;
        let bin = (data.len() > 20 + jlen + 8).then(|| data[28 + jlen..28 + jlen + u32at(20 + jlen)].to_vec());
        (j, bin)
    } else {
        (serde_json::from_slice(&data).map_err(|e| format!("{path}: {e}"))?, None)
    };
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for (i, b) in json["buffers"].as_array().cloned().unwrap_or_default().iter().enumerate() {
        buffers.push(match b["uri"].as_str() {
            Some(u) => read_uri(u, &dir)?,
            None if i == 0 => glb_bin.clone().unwrap_or_default(),
            None => Vec::new(),
        });
    }
    let view = |bvi: usize| -> Result<&[u8], String> {
        let bv = &json["bufferViews"][bvi];
        let buf = buffers.get(bv["buffer"].as_u64().unwrap_or(0) as usize).ok_or("bad buffer index")?;
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = bv["byteLength"].as_u64().unwrap_or(0) as usize;
        buf.get(off..off + len).ok_or_else(|| "bufferView out of range".to_string())
    };

    // textures, decoded once each (sRGB-ness depends on use)
    let mut tex_cache: HashMap<(usize, bool), Arc<Tex>> = HashMap::new();
    let mut texture = |info: &Value, srgb: bool| -> Result<Option<Arc<Tex>>, String> {
        let Some(ti) = info["index"].as_u64() else { return Ok(None) };
        let Some(ii) = json["textures"][ti as usize]["source"].as_u64() else { return Ok(None) };
        let ii = ii as usize;
        if let Some(t) = tex_cache.get(&(ii, srgb)) {
            return Ok(Some(t.clone()));
        }
        let img = &json["images"][ii];
        let bytes = match (img["bufferView"].as_u64(), img["uri"].as_str()) {
            (Some(bv), _) => view(bv as usize)?.to_vec(),
            (None, Some(u)) => read_uri(u, &dir)?,
            _ => return Ok(None),
        };
        let t = Arc::new(Tex::from_bytes(&bytes, srgb)?);
        tex_cache.insert((ii, srgb), t.clone());
        Ok(Some(t))
    };
    let fv = |v: &Value, d: &[f32]| v.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<_>>()).unwrap_or(d.to_vec());
    let mut mats: Vec<GlbMat> = Vec::new();
    for (i, m) in json["materials"].as_array().cloned().unwrap_or_default().iter().enumerate() {
        let p = &m["pbrMetallicRoughness"];
        let bc = fv(&p["baseColorFactor"], &[1.0; 4]);
        let em = fv(&m["emissiveFactor"], &[0.0; 3]);
        let ems = m["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64().unwrap_or(1.0) as f32;
        let mode = m["alphaMode"].as_str().unwrap_or("OPAQUE");
        mats.push(GlbMat {
            name: m["name"].as_str().map(String::from).unwrap_or(format!("mat{i}")),
            base: v3(bc[0], bc[1], bc[2]),
            alpha: bc.get(3).copied().unwrap_or(1.0),
            metallic: p["metallicFactor"].as_f64().unwrap_or(1.0) as f32,
            rough: p["roughnessFactor"].as_f64().unwrap_or(1.0) as f32,
            emission: v3(em[0], em[1], em[2]) * ems,
            transmission: m["extensions"]["KHR_materials_transmission"]["transmissionFactor"].as_f64().unwrap_or(0.0) as f32,
            albedo: texture(&p["baseColorTexture"], true)?,
            mr: texture(&p["metallicRoughnessTexture"], false)?,
            normal: texture(&m["normalTexture"], false)?,
            normal_scale: m["normalTexture"]["scale"].as_f64().unwrap_or(1.0) as f32,
            emissive: texture(&m["emissiveTexture"], true)?,
            // ponytail: BLEND is treated as a 0.5 cutout (no partial transparency)
            alpha_cutoff: match mode {
                "MASK" => m["alphaCutoff"].as_f64().unwrap_or(0.5) as f32,
                "BLEND" => 0.5,
                _ => 0.0,
            },
        });
    }
    let default_slot = mats.len() as u32;
    mats.push(GlbMat::plain("default", V3::splat(0.6), 0.0, 0.6));

    let accessor = |idx: usize| -> Result<(Vec<f32>, usize), String> {
        let a = &json["accessors"][idx];
        let bvi = a["bufferView"].as_u64().ok_or("sparse accessors unsupported")? as usize;
        let bin = view(bvi)?;
        let count = a["count"].as_u64().unwrap_or(0) as usize;
        let ncomp = match a["type"].as_str().unwrap_or("SCALAR") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            t => return Err(format!("accessor type {t} unsupported")),
        };
        let ct = a["componentType"].as_u64().unwrap_or(5126);
        let norm = a["normalized"].as_bool().unwrap_or(false);
        let csize = match ct {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            _ => 4,
        };
        let off = a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let stride = json["bufferViews"][bvi]["byteStride"].as_u64().map(|s| s as usize).unwrap_or(csize * ncomp);
        let mut out = Vec::with_capacity(count * ncomp);
        for i in 0..count {
            for c in 0..ncomp {
                let o = off + i * stride + c * csize;
                let b = bin.get(o..o + csize).ok_or("accessor out of range")?;
                let (v, scale) = match ct {
                    5126 => (f32::from_le_bytes([b[0], b[1], b[2], b[3]]), 1.0),
                    5125 => (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32, 1.0),
                    5123 => (u16::from_le_bytes([b[0], b[1]]) as f32, 65535.0),
                    5122 => (i16::from_le_bytes([b[0], b[1]]) as f32, 32767.0),
                    5121 => (b[0] as f32, 255.0),
                    5120 => (b[0] as i8 as f32, 127.0),
                    _ => return Err(format!("componentType {ct} unsupported")),
                };
                out.push(if norm { (v / scale).max(-1.0) } else { v });
            }
        }
        Ok((out, ncomp))
    };

    // Build each glTF mesh once.
    let mut gmeshes: Vec<Mesh> = Vec::new();
    let mut gskin: Vec<Vec<[(u32, f32); 4]>> = Vec::new(); // per mesh vertex: (joint index within the skin, weight)
    let ident: Vec<u32> = (0..mats.len() as u32).collect();
    for m in json["meshes"].as_array().cloned().unwrap_or_default() {
        let mut mesh = Mesh::default();
        let mut jw: Vec<[(u32, f32); 4]> = Vec::new();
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
            prim.uv = match at["TEXCOORD_0"].as_u64() {
                Some(i) => accessor(i as usize)?.0.chunks(2).map(|c| [c[0], c[1]]).collect(),
                None => vec![[0.0, 0.0]; prim.pos.len()],
            };
            if let Some(i) = at["TANGENT"].as_u64() {
                prim.tan = accessor(i as usize)?.0.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
            }
            let idx: Vec<u32> = match p["indices"].as_u64() {
                Some(i) => accessor(i as usize)?.0.iter().map(|x| *x as u32).collect(),
                None => (0..prim.pos.len() as u32).collect(),
            };
            prim.tri = idx.chunks(3).filter(|c| c.len() == 3).map(|c| [c[0], c[1], c[2]]).collect();
            let slot = p["material"].as_u64().map(|x| x as u32).unwrap_or(default_slot);
            prim.mat = vec![slot; prim.tri.len()];
            prim.fill_normals();
            prim.fill_tangents();
            match (at["JOINTS_0"].as_u64(), at["WEIGHTS_0"].as_u64()) {
                (Some(j), Some(w)) => {
                    let (jj, _) = accessor(j as usize)?;
                    let (ww, _) = accessor(w as usize)?;
                    for (jc, wc) in jj.chunks(4).zip(ww.chunks(4)) {
                        let sum: f32 = wc.iter().sum::<f32>().max(1e-6);
                        jw.push([0, 1, 2, 3].map(|k| (jc[k] as u32, wc[k] / sum)));
                    }
                }
                _ => jw.extend(std::iter::repeat([(u32::MAX, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)]).take(prim.pos.len())),
            }
            mesh.append(&prim, &Xf::ID, &ident);
        }
        gmeshes.push(mesh);
        gskin.push(jw);
    }

    // Walk the node graph, baking world transforms.
    let nodes = json["nodes"].as_array().cloned().unwrap_or_default();
    let scene = json["scene"].as_u64().unwrap_or(0) as usize;
    let roots: Vec<usize> = json["scenes"][scene]["nodes"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
        .unwrap_or_else(|| (0..nodes.len()).collect());
    let mut out = Mesh::default();
    let nn = nodes.len();
    let mut rig = GltfRig { names: Vec::new(), parent: vec![None; nn], local: vec![Xf::ID; nn], world: vec![Xf::ID; nn], binds: Vec::new(), vert: Vec::new() };
    rig.names = nodes.iter().enumerate().map(|(i, n)| n["name"].as_str().map(String::from).unwrap_or(format!("node{i}"))).collect();
    for (i, n) in nodes.iter().enumerate() {
        for c in n["children"].as_array().cloned().unwrap_or_default() {
            if let Some(c) = c.as_u64() {
                rig.parent[c as usize] = Some(i);
            }
        }
    }
    let mut skinned = false;
    let mut pending: Vec<(usize, usize, usize)> = Vec::new(); // (mesh, skin, first output vertex): resolved after all worlds are known
    let mut stack: Vec<(usize, Xf, bool)> = roots.iter().map(|r| (*r, Xf::ID, only_nodes.is_empty())).collect();
    while let Some((ni, parent, included)) = stack.pop() {
        let n = &nodes[ni];
        let local = if let Some(m) = n["matrix"].as_array() {
            Xf::from_cols16(&m.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<_>>())
        } else {
            let t = fv(&n["translation"], &[0.0, 0.0, 0.0]);
            let r = fv(&n["rotation"], &[0.0, 0.0, 0.0, 1.0]);
            let s = fv(&n["scale"], &[1.0, 1.0, 1.0]);
            Xf::trs(V3::from_slice(&t), Quat { w: r[3], v: v3(r[0], r[1], r[2]) }, V3::from_slice(&s))
        };
        let world = parent.mul(&local);
        rig.local[ni] = local;
        rig.world[ni] = world;
        let name = n["name"].as_str().unwrap_or("");
        let inc = included || only_nodes.iter().any(|o| o == name);
        if inc {
            if let Some(mi) = n["mesh"].as_u64() {
                let mi = mi as usize;
                let first = out.pos.len();
                rig.vert.resize(first, [(0, 0.0); 4]);
                match n["skin"].as_u64() {
                    // skinned: vertices stay in bind space (the node's own transform is ignored, per the glTF spec)
                    Some(si) => {
                        out.append(&gmeshes[mi], &Xf::ID, &ident);
                        pending.push((mi, si as usize, first));
                        rig.vert.resize(first + gmeshes[mi].pos.len(), [(0, 0.0); 4]);
                        skinned = true;
                    }
                    None => {
                        out.append(&gmeshes[mi], &world, &ident);
                        let b = rig.binds.len() as u32;
                        rig.binds.push((ni, world.inverse()));
                        rig.vert.extend(std::iter::repeat([(b, 1.0), (b, 0.0), (b, 0.0), (b, 0.0)]).take(gmeshes[mi].pos.len()));
                    }
                }
            }
        }
        for c in n["children"].as_array().cloned().unwrap_or_default() {
            stack.push((c.as_u64().unwrap_or(0) as usize, world, inc));
        }
    }
    if out.tri.is_empty() {
        return Err(format!("{path}: no triangles (node filter {only_nodes:?})"));
    }
    if !skinned {
        return Ok((out, mats, None));
    }
    // resolve skins: one bind entry per joint, vertices pointing at them
    rig.vert.resize(out.pos.len(), [(0, 0.0); 4]);
    for (mi, si, first) in pending {
        let skin = &json["skins"][si];
        let joints: Vec<usize> = skin["joints"].as_array().ok_or("skin without joints")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        let ibm: Vec<Xf> = match skin["inverseBindMatrices"].as_u64() {
            Some(a) => accessor(a as usize)?.0.chunks(16).map(Xf::from_cols16).collect(),
            None => vec![Xf::ID; joints.len()],
        };
        let b0 = rig.binds.len() as u32;
        rig.binds.extend(joints.iter().zip(&ibm).map(|(j, m)| (*j, *m)));
        for (k, jw) in gskin[mi].iter().enumerate() {
            rig.vert[first + k] = jw.map(|(j, w)| if j == u32::MAX { (b0, 0.0) } else { (b0 + j.min(joints.len() as u32 - 1), w) });
        }
    }
    Ok((out, mats, Some(rig)))
}

/// Kept for callers that only know .glb.
pub fn load_glb(path: &str, only_nodes: &[String]) -> Result<(Mesh, Vec<GlbMat>), String> {
    load_gltf(path, only_nodes)
}

/// Wavefront OBJ + MTL (Kd/Ks/Ns/d/Ke, map_Kd, map_Bump/norm, map_Pr, map_Pm, map_Ke, PBR Pr/Pm).
pub fn load_obj(path: &str) -> Result<(Mesh, Vec<GlbMat>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let dir: PathBuf = Path::new(path).parent().unwrap_or(Path::new(".")).to_path_buf();
    let (mut vp, mut vt, mut vn): (Vec<V3>, Vec<[f32; 2]>, Vec<V3>) = (Vec::new(), Vec::new(), Vec::new());
    let mut mats: Vec<GlbMat> = Vec::new();
    let mut mat_ids: HashMap<String, u32> = HashMap::new();
    let mut tex_cache: HashMap<(String, bool), Arc<Tex>> = HashMap::new();
    let mut load_tex = |rest: &str, srgb: bool| -> Option<Arc<Tex>> {
        // map statements may carry options (-bm 1.0 ...): the file is the last token
        let file = rest.split_whitespace().last()?.to_string();
        let key = (file.clone(), srgb);
        if let Some(t) = tex_cache.get(&key) {
            return Some(t.clone());
        }
        match Tex::load(dir.join(&file).to_str()?, srgb) {
            Ok(t) => {
                let t = Arc::new(t);
                tex_cache.insert(key, t.clone());
                Some(t)
            }
            Err(e) => {
                eprintln!("  warning: {e}");
                None
            }
        }
    };
    let mut mesh = Mesh::default();
    let mut vmap: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut cur = 0u32;
    let idx = |s: &str, n: usize| -> i64 {
        match s.parse::<i64>() {
            Ok(i) if i < 0 => n as i64 + i,
            Ok(i) => i - 1,
            Err(_) => -1,
        }
    };
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(tag) = it.next() else { continue };
        let rest: Vec<&str> = it.collect();
        let nums = || rest.iter().filter_map(|x| x.parse::<f32>().ok()).collect::<Vec<_>>();
        match tag {
            "v" => vp.push(V3::from_slice(&nums()[..3])),
            "vt" => {
                let c = nums();
                vt.push([c[0], 1.0 - c.get(1).copied().unwrap_or(0.0)]); // OBJ v=0 is the bottom
            }
            "vn" => vn.push(V3::from_slice(&nums()[..3])),
            "mtllib" => {
                let mtl = std::fs::read_to_string(dir.join(rest.join(" "))).unwrap_or_default();
                let mut m: Option<GlbMat> = None;
                let mut ns = -1.0f32;
                let mut flush = |m: &mut Option<GlbMat>, ns: f32, mats: &mut Vec<GlbMat>, ids: &mut HashMap<String, u32>| {
                    if let Some(mut g) = m.take() {
                        if ns >= 0.0 && g.mr.is_none() && g.rough == 0.6 {
                            g.rough = (2.0 / (ns + 2.0)).sqrt().clamp(0.05, 1.0); // Blinn-Phong exponent -> roughness
                        }
                        ids.insert(g.name.clone(), mats.len() as u32);
                        mats.push(g);
                    }
                };
                for l in mtl.lines() {
                    let mut it = l.trim().splitn(2, char::is_whitespace);
                    let k = it.next().unwrap_or("");
                    let v = it.next().unwrap_or("").trim();
                    let f3 = || V3::from_slice(&v.split_whitespace().filter_map(|x| x.parse::<f32>().ok()).chain([0.0; 3]).take(3).collect::<Vec<_>>());
                    match (k, m.as_mut()) {
                        ("newmtl", _) => {
                            flush(&mut m, ns, &mut mats, &mut mat_ids);
                            ns = -1.0;
                            m = Some(GlbMat::plain(v, V3::splat(0.8), 0.0, 0.6));
                        }
                        ("Kd", Some(g)) => g.base = f3(),
                        ("Ke", Some(g)) => g.emission = f3(),
                        ("Ns", Some(_)) => ns = v.parse().unwrap_or(-1.0),
                        ("Pr", Some(g)) => g.rough = v.parse().unwrap_or(0.6),
                        ("Pm", Some(g)) => g.metallic = v.parse().unwrap_or(0.0),
                        ("d", Some(g)) => g.alpha = v.parse().unwrap_or(1.0),
                        ("Tr", Some(g)) => g.alpha = 1.0 - v.parse().unwrap_or(0.0),
                        ("map_Kd", Some(g)) => {
                            g.albedo = load_tex(v, true);
                            if g.albedo.is_some() {
                                g.base = V3::ONE;
                            }
                        }
                        ("map_Bump" | "bump" | "norm" | "map_bump", Some(g)) => g.normal = load_tex(v, false),
                        ("map_Ke", Some(g)) => {
                            g.emissive = load_tex(v, true);
                            if g.emission.max_comp() == 0.0 {
                                g.emission = V3::ONE;
                            }
                        }
                        ("map_d", Some(g)) => g.alpha_cutoff = 0.5,
                        ("map_Pr", Some(g)) => {
                            // roughness-only map: store in G of an "mr" texture-like slot by reusing the map (G=R=B for greyscale)
                            g.mr = load_tex(v, false);
                            g.rough = 1.0;
                            if g.metallic == 0.0 {
                                g.metallic = 0.0;
                            }
                        }
                        _ => {}
                    }
                }
                flush(&mut m, ns, &mut mats, &mut mat_ids);
            }
            "usemtl" => {
                let name = rest.join(" ");
                cur = *mat_ids.entry(name.clone()).or_insert_with(|| {
                    mats.push(GlbMat::plain(&name, V3::splat(0.6), 0.0, 0.6));
                    mats.len() as u32 - 1
                });
            }
            "f" => {
                let mut poly: Vec<u32> = Vec::new();
                for c in &rest {
                    let mut parts = c.split('/');
                    let p = idx(parts.next().unwrap_or(""), vp.len());
                    let t = idx(parts.next().unwrap_or(""), vt.len());
                    let n = idx(parts.next().unwrap_or(""), vn.len());
                    if p < 0 || p as usize >= vp.len() {
                        continue;
                    }
                    let id = *vmap.entry((p, t, n)).or_insert_with(|| {
                        mesh.pos.push(vp[p as usize]);
                        mesh.uv.push(if t >= 0 && (t as usize) < vt.len() { vt[t as usize] } else { [0.0, 0.0] });
                        mesh.nrm.push(if n >= 0 && (n as usize) < vn.len() { vn[n as usize].norm() } else { V3::ZERO });
                        mesh.pos.len() as u32 - 1
                    });
                    poly.push(id);
                }
                for i in 1..poly.len().saturating_sub(1) {
                    mesh.tri.push([poly[0], poly[i], poly[i + 1]]);
                    mesh.mat.push(cur);
                }
            }
            _ => {}
        }
    }
    if mesh.tri.is_empty() {
        return Err(format!("{path}: no faces"));
    }
    if mesh.nrm.iter().any(|n| n.len() < 0.5) {
        mesh.nrm.clear();
    }
    mesh.fill_normals();
    mesh.fill_tangents();
    if mats.is_empty() {
        mats.push(GlbMat::plain("default", V3::splat(0.6), 0.0, 0.6));
    }
    Ok((mesh, mats))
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
        tan: Vec::new(),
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn obj_with_mtl_quads_and_negative_indices() {
        let dir = std::env::temp_dir().join("cine_obj_test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("m.mtl"), "newmtl red\nKd 0.8 0.1 0.1\nNs 100\nnewmtl blue\nKd 0.1 0.1 0.8\n").unwrap();
        std::fs::write(
            dir.join("m.obj"),
            "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl red\nf 1/1 2/2 3/3 4/4\nusemtl blue\nf -4/-4 -2/-2 -1/-1\n",
        )
        .unwrap();
        let (m, mats) = load_model(dir.join("m.obj").to_str().unwrap(), &[]).unwrap();
        assert_eq!(m.tri.len(), 3);
        assert_eq!(mats[m.mat[0] as usize].name, "red");
        assert_eq!(mats[m.mat[2] as usize].name, "blue");
        assert!(mats[0].rough < 0.3, "Ns 100 should give a fairly glossy roughness");
        assert_eq!(m.tan.len(), m.pos.len());
        assert!((m.uv[0][1] - 1.0).abs() < 1e-6, "OBJ v is flipped to image convention");
    }
    #[test]
    fn base64_roundtrip() {
        assert_eq!(b64("aGVsbG8gd29ybGQ="), b"hello world");
    }
}
