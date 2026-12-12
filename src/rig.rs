// Rigged characters (glTF skins: scans, Mixamo, Unreal-style rigs) driven by cine's motion.
// Motion is solved on the internal MakeHuman skeleton (procedural dance or video mocap) and
// retargeted bone by bone: each target bone gets the source bone's rotation from rest, then a swing
// so it points where the source limb points. Bone lengths stay the target's, root travel is scaled
// to its leg length, and the feet are planted on the floor.
use crate::human::Human;
use crate::math::*;
use crate::mesh::{GltfRig, Mesh};
use std::collections::HashMap;

/// Things re-posed every frame.
pub trait Pose: Send + Sync {
    fn pose(&self, t: f32) -> Mesh;
}

impl Pose for Human {
    fn pose(&self, t: f32) -> Mesh {
        Human::pose(self, t)
    }
}

// role: (source MakeHuman bone, source child bone for aiming, name keywords)
const ROLES: [(&str, &str, &str, &[&str]); 18] = [
    ("hips", "root", "", &["hips", "hip", "pelvis"]),
    ("spine", "spine04", "", &["spine"]),
    ("chest", "spine02", "", &["chest", "spine"]),
    ("neck", "neck01", "head", &["neck"]),
    ("head", "head", "", &["head"]),
    ("clavicle.L", "clavicle.L", "", &["clavicle", "shoulder", "collar"]),
    ("clavicle.R", "clavicle.R", "", &["clavicle", "shoulder", "collar"]),
    ("upperarm.L", "upperarm01.L", "lowerarm01.L", &["upperarm", "arm"]),
    ("upperarm.R", "upperarm01.R", "lowerarm01.R", &["upperarm", "arm"]),
    ("forearm.L", "lowerarm01.L", "wrist.L", &["forearm", "lowerarm", "elbow"]),
    ("forearm.R", "lowerarm01.R", "wrist.R", &["forearm", "lowerarm", "elbow"]),
    ("hand.L", "wrist.L", "", &["hand", "wrist"]),
    ("hand.R", "wrist.R", "", &["hand", "wrist"]),
    ("thigh.L", "upperleg01.L", "lowerleg01.L", &["upleg", "thigh", "upperleg"]),
    ("thigh.R", "upperleg01.R", "lowerleg01.R", &["upleg", "thigh", "upperleg"]),
    ("calf.L", "lowerleg01.L", "foot.L", &["calf", "lowerleg", "shin", "knee", "leg"]),
    ("calf.R", "lowerleg01.R", "foot.R", &["calf", "lowerleg", "shin", "knee", "leg"]),
    ("foot.L", "foot.L", "", &["foot", "ankle"]),
];
const FOOT_R: (&str, &str, &str, &[&str]) = ("foot.R", "foot.R", "", &["foot", "ankle"]);

/// Split a bone name into (side, base): "mixamorig:LeftForeArm" -> (L, "forearm"), "Bip01 R Calf" -> (R, "calf").
fn side_base(name: &str) -> (char, String) {
    let n = name.rsplit(':').next().unwrap_or(name).to_lowercase();
    // VRoid exports prefix humanoid joints with J_Bip and use C for the centre.
    let n = n.strip_prefix("j_bip_").map(|bone| bone.strip_prefix("c_").unwrap_or(bone)).unwrap_or(&n);
    let toks: Vec<&str> = n.split(|c: char| !c.is_ascii_alphanumeric()).filter(|t| !t.is_empty()).collect();
    let mut side = ' ';
    let mut base = String::new();
    for t in &toks {
        match *t {
            "l" | "left" => side = 'L',
            "r" | "right" => side = 'R',
            "bip01" | "bip001" | "mixamorig" | "cc" | "rp" | "def" => {}
            _ => {
                let t = if let Some(x) = t.strip_prefix("left") { side = 'L'; x } else if let Some(x) = t.strip_prefix("right") { side = 'R'; x } else { t };
                base.push_str(t);
            }
        }
    }
    (side, base)
}

fn resolve(rig: &GltfRig) -> HashMap<&'static str, usize> {
    let used: std::collections::HashSet<usize> = rig.binds.iter().map(|b| b.0).collect();
    let info: Vec<(char, String)> = rig.names.iter().map(|n| side_base(n)).collect();
    let depth = |mut i: usize| {
        let mut d = 0;
        while let Some(p) = rig.parent[i] {
            i = p;
            d += 1;
        }
        d
    };
    let mut out = HashMap::new();
    let roles: Vec<_> = ROLES.iter().chain(std::iter::once(&FOOT_R)).collect();
    for (role, _, _, keys) in roles {
        let want = role.chars().last().filter(|c| *c == 'L' || *c == 'R').unwrap_or(' ');
        let mut cands: Vec<usize> = (0..rig.names.len())
            .filter(|&i| used.contains(&i) && info[i].0 == want)
            .filter(|&i| {
                let b = &info[i].1;
                let b = b.trim_end_matches(|c: char| c.is_ascii_digit());
                // first keyword that matches wins; "arm" must not grab forearm/lowerarm, "leg" not upleg/upperleg
                keys.iter().any(|k| b == *k || (b.starts_with(k) && !b.ends_with("end") && !b.contains("twist") && !b.contains("top")))
                    && !(keys.contains(&"arm") && (b.contains("fore") || b.contains("lower")))
                    && !(keys.contains(&"leg") && (b.contains("up") || b.contains("upper")))
            })
            .collect();
        cands.sort_by_key(|&i| depth(i));
        let pick = match *role {
            "chest" => cands.iter().copied().filter(|i| info[*i].1.starts_with("spine") || info[*i].1.starts_with("chest")).max_by_key(|&i| depth(i)),
            _ => cands.first().copied(),
        };
        if let Some(i) = pick {
            out.insert(*role, i);
        }
    }
    if out.get("spine") == out.get("chest") {
        out.remove("chest");
    }
    out
}

fn mat_quat(x: &Xf) -> (Quat, f32) {
    let m = &x.m;
    let s = v3(m[0][0], m[1][0], m[2][0]).len();
    let r = |i: usize, j: usize| m[i][j] / s;
    let tr = r(0, 0) + r(1, 1) + r(2, 2);
    let q = if tr > 0.0 {
        let k = (tr + 1.0).sqrt() * 2.0;
        Quat { w: 0.25 * k, v: v3((r(2, 1) - r(1, 2)) / k, (r(0, 2) - r(2, 0)) / k, (r(1, 0) - r(0, 1)) / k) }
    } else if r(0, 0) > r(1, 1) && r(0, 0) > r(2, 2) {
        let k = (1.0 + r(0, 0) - r(1, 1) - r(2, 2)).sqrt() * 2.0;
        Quat { w: (r(2, 1) - r(1, 2)) / k, v: v3(0.25 * k, (r(0, 1) + r(1, 0)) / k, (r(0, 2) + r(2, 0)) / k) }
    } else if r(1, 1) > r(2, 2) {
        let k = (1.0 + r(1, 1) - r(0, 0) - r(2, 2)).sqrt() * 2.0;
        Quat { w: (r(0, 2) - r(2, 0)) / k, v: v3((r(0, 1) + r(1, 0)) / k, 0.25 * k, (r(1, 2) + r(2, 1)) / k) }
    } else {
        let k = (1.0 + r(2, 2) - r(0, 0) - r(1, 1)).sqrt() * 2.0;
        Quat { w: (r(1, 0) - r(0, 1)) / k, v: v3((r(0, 2) + r(2, 0)) / k, (r(1, 2) + r(2, 1)) / k, 0.25 * k) }
    };
    (q.norm(), s)
}

/// Shortest rotation taking direction a to direction b.
fn swing(a: V3, b: V3) -> Quat {
    let c = a.cross(b);
    let d = a.dot(b);
    if d < -0.9999 {
        let axis = if a.x.abs() < 0.9 { a.cross(v3(1.0, 0.0, 0.0)) } else { a.cross(v3(0.0, 1.0, 0.0)) };
        return Quat::axis_angle(axis, std::f32::consts::PI);
    }
    Quat { w: 1.0 + d, v: c }.norm()
}

fn pos(x: &Xf) -> V3 {
    v3(x.m[0][3], x.m[1][3], x.m[2][3])
}

pub struct Rigged {
    mesh: Mesh,
    rig: GltfRig,
    order: Vec<usize>,
    // target node -> (source bone, source aim child)
    map: HashMap<usize, (usize, Option<usize>, Option<usize>)>, // (src bone, src child, target child node)
    hips: usize,
    src: Human,
    src_hips_rest: V3,
    scale: f32,
    twists: Vec<(usize, usize, usize)>, // (twist node, its parent limb node, the limb's end node)
}

/// Fingers, eyes, eyelids and jaw: target node -> source MakeHuman bone name.
fn detail_roles(rig: &GltfRig) -> Vec<(usize, String)> {
    let used: std::collections::HashSet<usize> = rig.binds.iter().map(|b| b.0).collect();
    let mut out = Vec::new();
    for (i, name) in rig.names.iter().enumerate() {
        if !used.contains(&i) {
            continue;
        }
        let (side, base) = side_base(name);
        let sfx = match side {
            'L' => ".L",
            'R' => ".R",
            _ => "",
        };
        let low = name.rsplit(':').next().unwrap_or(name).to_lowercase();
        let finger = [("thumb", 1), ("index", 2), ("middle", 3), ("ring", 4), ("pinky", 5), ("little", 5)].iter().find_map(|(w, f)| low.find(w).map(|p| (*f, p + w.len())));
        if let (Some((f, at)), false) = (finger, sfx.is_empty()) {
            // segment = first number after the finger word: index_01_l, LeftHandIndex1
            let digits: String = low[at..].chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(seg @ 1..=3) = digits.parse::<u32>() {
                out.push((i, format!("finger{f}-{seg}{sfx}")));
            }
            continue;
        }
        let b = base.trim_end_matches(|c: char| c.is_ascii_digit());
        match (b, sfx) {
            ("eye", s) if !s.is_empty() => out.push((i, format!("eye{s}"))),
            ("eyelid" | "uppereyelid" | "eyelidupper", s) if !s.is_empty() => out.push((i, format!("orbicularis03{s}"))),
            ("jaw", "") => out.push((i, "jaw".into())),
            _ => {}
        }
    }
    out
}

/// The part of rotation q that turns about axis a.
fn twist(q: Quat, a: V3) -> Quat {
    let t = Quat { w: q.w, v: a * q.v.dot(a) };
    let n = (t.w * t.w + t.v.dot(t.v)).sqrt();
    if n < 1e-6 { Quat::ID } else { t.norm() }
}

impl Rigged {
    pub fn new(mesh: Mesh, rig: GltfRig, src: Human) -> Result<Rigged, String> {
        let roles = resolve(&rig);
        let hips = *roles.get("hips").ok_or_else(|| format!("rig: no hips/pelvis bone among {:?}", rig.names))?;
        let mut map = HashMap::new();
        let mut report = Vec::new();
        for (role, sb, sc, _) in ROLES.iter().chain(std::iter::once(&FOOT_R)) {
            let Some(&ti) = roles.get(role) else { continue };
            let sbi = src.bone(sb).ok_or(format!("source bone {sb}"))?;
            let sci = (!sc.is_empty()).then(|| src.bone(sc)).flatten();
            // target child for aiming: the mapped node for the source child role, else the nearest child node
            let child_role = ROLES.iter().chain(std::iter::once(&FOOT_R)).find(|r| r.1 == *sc).map(|r| r.0);
            let tc = child_role.and_then(|r| roles.get(r).copied());
            map.insert(ti, (sbi, sci, tc));
            report.push(format!("{role}={}", rig.names[ti]));
        }
        let detail = detail_roles(&rig);
        for (ti, sb) in &detail {
            if let (Some(sbi), false) = (src.bone(sb), map.contains_key(ti)) {
                map.insert(*ti, (sbi, None, None));
            }
        }
        // twist bones share the turn between a limb and its end (forearm/hand, shin/foot) so the skin doesn't pinch
        let twists: Vec<(usize, usize, usize)> = (0..rig.names.len())
            .filter(|&i| rig.names[i].to_lowercase().contains("twist") && !map.contains_key(&i))
            .filter_map(|i| {
                let p = rig.parent[i]?;
                map.get(&p).and_then(|m| m.2).map(|end| (i, p, end))
            })
            .collect();
        eprintln!("  rig: {} bones mapped ({} fingers/face, {} twist): {}", map.len(), detail.len(), twists.len(), report.join(", "));
        // parents before children
        let mut order: Vec<usize> = Vec::new();
        let mut seen = vec![false; rig.names.len()];
        fn visit(i: usize, rig: &GltfRig, seen: &mut Vec<bool>, order: &mut Vec<usize>) {
            if seen[i] {
                return;
            }
            if let Some(p) = rig.parent[i] {
                visit(p, rig, seen, order);
            }
            seen[i] = true;
            order.push(i);
        }
        for i in 0..rig.names.len() {
            visit(i, &rig, &mut seen, &mut order);
        }
        // leg length ratio for root travel
        let leg = |a: V3, b: V3| (a - b).len().max(1e-3);
        let (_, sskin) = src.fk(&HashMap::new());
        let sp = |n: &str| src.bone(n).map(|i| sskin[i].point(src.bones[i].head)).unwrap_or(V3::ZERO);
        let src_leg = leg(sp("upperleg01.L"), sp("foot.L"));
        let tgt_leg = match (roles.get("thigh.L"), roles.get("foot.L")) {
            (Some(&a), Some(&b)) => leg(pos(&rig.world[a]), pos(&rig.world[b])),
            _ => src_leg,
        };
        let src_hips_rest = sp("root");
        Ok(Rigged { mesh, rig, order, map, hips, src, src_hips_rest, scale: tgt_leg / src_leg, twists })
    }
}

impl Pose for Rigged {
    fn pose(&self, t: f32) -> Mesh {
        let (local, root) = match &self.src.motion {
            Some(m) => m.sample(t),
            None => (if self.src.dance == "bhangra" { self.src.bhangra(t) } else { HashMap::new() }, V3::ZERO),
        };
        let mut local = local;
        self.src.face_and_hands(t, &mut local); // blinks, eye darts, jaw, captured finger curl
        let (gr, skin) = self.src.fk(&local);
        let sp = |i: usize| skin[i].point(self.src.bones[i].head);
        let rig = &self.rig;
        let mut w: Vec<Xf> = vec![Xf::ID; rig.names.len()];
        for &i in &self.order {
            let pw = rig.parent[i].map(|p| w[p]).unwrap_or(Xf::ID);
            let follow = pw.mul(&rig.local[i]);
            w[i] = match self.map.get(&i) {
                None => follow,
                Some(&(sb, sc, tc)) => {
                    let (r0, s0) = mat_quat(&rig.world[i]);
                    let mut q = gr[sb] * r0;
                    if let (Some(sc), Some(tc)) = (sc, tc) {
                        let rest_dir = (pos(&rig.world[tc]) - pos(&rig.world[i])).norm();
                        let cur = gr[sb].rotate(rest_dir);
                        let want = (sp(sc) - sp(sb)).norm();
                        q = swing(cur, want) * q;
                    }
                    let p = if i == self.hips { pos(&rig.world[i]) + (sp(sb) - self.src_hips_rest) * self.scale } else { pos(&follow) };
                    Xf::trs(p, q, V3::splat(s0))
                }
            };
        }
        // ponytail: twist bones are treated as leaves (none of the rigs tried have children under them)
        let delta = |n: usize, w: &[Xf]| mat_quat(&w[n]).0 * mat_quat(&rig.world[n]).0.conj();
        for &(i, p, end) in &self.twists {
            let e = delta(end, &w) * delta(p, &w).conj();
            let axis = (pos(&w[end]) - pos(&w[p])).norm();
            let half = Quat::ID.slerp(twist(e, axis), 0.5);
            let (r0, s0) = mat_quat(&rig.world[i]);
            w[i] = Xf::trs(pos(&w[i]), half * delta(p, &w) * r0, V3::splat(s0));
        }
        if std::env::var_os("CINE_DEBUG").is_some() {
            for (side, ball, toe) in [("L", "ball_l", "toe1-1.L"), ("R", "ball_r", "toe1-1.R")] {
                let bi = rig.names.iter().position(|n| n.starts_with(ball));
                let fi = bi.and_then(|b| rig.parent[b]);
                if let (Some(b), Some(f)) = (bi, fi) {
                    let d = (pos(&w[b]) - pos(&w[f])).norm();
                    let d0 = (pos(&rig.world[b]) - pos(&rig.world[f])).norm();
                    let (sf, st) = (self.src.bone(&format!("foot.{side}")).unwrap(), self.src.bone(toe).unwrap());
                    let sd = (sp(st) - sp(sf)).norm();
                    let sd0 = (self.src.bones[st].head - self.src.bones[sf].head).norm();
                    eprintln!("  t={t:.2} foot {side}: target dir y {:.2} (rest {:.2})  source dir y {:.2} (rest {:.2})", d.y, d0.y, sd.y, sd0.y);
                }
            }
            for (role, sb) in [("foot.L", "foot.L"), ("foot.R", "foot.R"), ("calf.L", "lowerleg01.L"), ("thigh.L", "upperleg01.L")] {
                let ti = self.map.iter().find(|(_, v)| Some(v.0) == self.src.bone(sb)).map(|x| *x.0);
                let si = self.src.bone(sb).unwrap();
                if let Some(ti) = ti {
                    eprintln!("  t={t:.2} {role}: src {:?}  tgt {:?} (x{:.3})", sp(si), pos(&w[ti]), self.scale);
                }
            }
        }
        let mats: Vec<Xf> = rig.binds.iter().map(|(n, b)| w[*n].mul(b)).collect();
        let mut m = self.mesh.clone();
        for (k, p) in m.pos.iter_mut().enumerate() {
            let src = self.mesh.pos[k];
            let mut acc = V3::ZERO;
            let mut ws = 0.0;
            for &(b, wt) in &rig.vert[k] {
                if wt > 0.0 {
                    acc = acc + mats[b as usize].point(src) * wt;
                    ws += wt;
                }
            }
            *p = if ws > 0.0 { acc / ws } else { src };
        }
        // plant the feet, then add jump height and foot-lock travel (scaled to this character)
        let lo = m.pos.iter().fold(f32::MAX, |a, p| a.min(p.y));
        let shift = v3(root.x * self.scale, root.y * self.scale - lo, root.z * self.scale);
        m.pos.iter_mut().for_each(|p| *p = *p + shift);
        m.refresh_frame();
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_vroid_joint_names_from_skinned_gltf() {
        let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/vroid-joints.gltf");
        let (_, _, rig) = crate::mesh::load_gltf_rig(fixture, &[]).unwrap();
        let rig = rig.expect("fixture must import as a skinned mesh");
        let roles = resolve(&rig);
        for (role, name) in [
            ("hips", "J_Bip_C_Hips"),
            ("spine", "J_Bip_C_Spine"),
            ("chest", "J_Bip_C_Chest"),
            ("neck", "J_Bip_C_Neck"),
            ("head", "J_Bip_C_Head"),
            ("upperarm.L", "J_Bip_L_UpperArm"),
            ("forearm.L", "J_Bip_L_LowerArm"),
            ("hand.L", "J_Bip_L_Hand"),
            ("thigh.R", "J_Bip_R_UpperLeg"),
            ("calf.R", "J_Bip_R_LowerLeg"),
            ("foot.R", "J_Bip_R_Foot"),
        ] {
            let node = roles.get(role).unwrap_or_else(|| panic!("unmapped role: {role}"));
            assert_eq!(rig.names[*node], name, "{role}");
        }

        let details = detail_roles(&rig);
        assert!(details.iter().any(|(index, source)| rig.names[*index] == "J_Bip_L_Index1" && source == "finger2-1.L"));
    }

    #[test]
    fn preserves_existing_joint_name_conventions() {
        assert_eq!(side_base("mixamorig:LeftForeArm"), ('L', "forearm".to_string()));
        assert_eq!(side_base("Bip01 R Calf"), ('R', "calf".to_string()));
        assert_eq!(side_base("upperarm_l"), ('L', "upperarm".to_string()));
    }
}
