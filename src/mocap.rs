// Markerless motion capture: 2D body keypoints from a video (tools/mocap.py, YOLO pose) are fitted
// to the MakeHuman skeleton in 3D with Levenberg-Marquardt:
//   reprojection (weak-perspective camera) + joint-limit priors (knee/elbow hinges, no hyperextension)
//   + temporal smoothness, warm-started from the previous frame.
// Then: Gaussian smoothing, foot locking (stance foot pinned, root slides instead) and jump detection.
use crate::human::Human;
use crate::math::*;
use serde_json::Value;
use std::collections::HashMap;

/// Driven bones, 3 rotation-vector params each, then camera (scale, tx, ty).
const DOF: [&str; 15] = ["root", "spine03", "neck01", "upperarm01.L", "lowerarm01.L", "upperarm01.R", "lowerarm01.R", "upperleg01.L", "lowerleg01.L", "upperleg01.R", "lowerleg01.R", "wrist.L", "wrist.R", "foot.L", "foot.R"];
const NP: usize = DOF.len() * 3 + 3;
// COCO-17 joint -> skeleton point (bone head) or a face point carried by the head bone
// whole-body extras (COCO-WholeBody index): big toe, heel, and index/middle/pinky knuckles orient feet and hands
const EXT: [usize; 10] = [17, 19, 20, 22, 96, 100, 108, 117, 121, 129];
const NJ: usize = 17 + EXT.len();
const BODY: [(usize, &str); 12] = [(5, "upperarm01.L"), (6, "upperarm01.R"), (7, "lowerarm01.L"), (8, "lowerarm01.R"), (9, "wrist.L"), (10, "wrist.R"), (11, "upperleg01.L"), (12, "upperleg01.R"), (13, "lowerleg01.L"), (14, "lowerleg01.R"), (15, "foot.L"), (16, "foot.R")];

pub struct MFrame {
    pub rots: Vec<(usize, Quat)>,
    pub root: V3, // x,z: foot-lock shift; y: jump height
}

pub struct Motion {
    pub fps: f32,
    pub frames: Vec<MFrame>,
    pub curl: Vec<[f32; 10]>, // per frame finger curl 0..1 (L thumb..pinky, R thumb..pinky); empty = not captured
}

impl Motion {
    pub fn sample(&self, t: f32) -> (HashMap<usize, Quat>, V3) {
        let f = (t * self.fps).clamp(0.0, (self.frames.len() - 1) as f32);
        let (i, a) = (f.floor() as usize, f.fract());
        let (f0, f1) = (&self.frames[i], &self.frames[(i + 1).min(self.frames.len() - 1)]);
        let rots = f0.rots.iter().zip(&f1.rots).map(|(x, y)| (x.0, x.1.slerp(y.1, a))).collect();
        (rots, f0.root.lerp(f1.root, a))
    }
    pub fn curl(&self, t: f32) -> Option<[f32; 10]> {
        if self.curl.is_empty() {
            return None;
        }
        let f = (t * self.fps).clamp(0.0, (self.curl.len() - 1) as f32);
        let (i, a) = (f.floor() as usize, f.fract());
        let (c0, c1) = (self.curl[i], self.curl[(i + 1).min(self.curl.len() - 1)]);
        Some(std::array::from_fn(|k| c0[k] + (c1[k] - c0[k]) * a))
    }
}

fn rotvec(v: V3) -> Quat {
    let a = v.len();
    if a < 1e-7 { Quat::ID } else { Quat::axis_angle(v / a, a) }
}

struct Rig {
    dof: Vec<usize>,
    body: Vec<(usize, usize)>,
    head: usize,
    face: [V3; 5], // rest nose, l_eye, r_eye, l_ear, r_ear
    elbow_axis: [V3; 2],
    arm_axis: [V3; 2], // upper-arm long axis (rest), for twist limits
    ext: Vec<(usize, V3)>, // carrying bone, rest point (EXT order)
    rest_foot_dy: Option<f32>, // toe minus heel height at rest (set once ext exists)
}

impl Rig {
    fn new(h: &Human) -> Result<Rig, String> {
        let b = |n: &str| h.bone(n).ok_or(format!("skeleton has no bone {n}"));
        let (le, re) = h.eyes;
        let mid = (le + re) * 0.5;
        let face = [mid + v3(0.0, -0.035, 0.03), le, re, le + v3(0.045, -0.01, -0.085), re + v3(-0.045, -0.01, -0.085)];
        let head_of = |n: &str| -> Result<V3, String> { Ok(h.bones[b(n)?].head) };
        let mut elbow_axis = [V3::ZERO; 2];
        let mut arm_axis = [V3::ZERO; 2];
        for (k, s) in [".L", ".R"].iter().enumerate() {
            let d = (head_of(&format!("wrist{s}"))? - head_of(&format!("lowerarm01{s}"))?).norm();
            elbow_axis[k] = d.cross(v3(0.0, 0.0, 1.0)).norm(); // flexion brings the forearm forward
            arm_axis[k] = (head_of(&format!("lowerarm01{s}"))? - head_of(&format!("upperarm01{s}"))?).norm();
        }
        let floor = h.rest.iter().fold(f32::MAX, |a, p| a.min(p.y));
        let mut ext = Vec::new();
        for s in [".L", ".R"] {
            let a = head_of(&format!("foot{s}"))?;
            let (t1, t2) = (head_of(&format!("toe1-1{s}"))?, head_of(&format!("toe1-2{s}"))?);
            ext.push((b(&format!("foot{s}"))?, t2 + (t2 - t1) * 0.8)); // big toe tip
            ext.push((b(&format!("foot{s}"))?, v3(a.x, floor + 0.02, a.z - 0.045))); // heel
        }
        for s in [".L", ".R"] {
            for f in [2, 3, 5] {
                ext.push((b(&format!("wrist{s}"))?, head_of(&format!("finger{f}-1{s}"))?));
            }
        }
        let rest_foot_dy = Some(ext[0].1.y - ext[1].1.y);
        Ok(Rig {
            rest_foot_dy,
            ext,
            dof: DOF.iter().map(|n| b(n)).collect::<Result<_, _>>()?,
            body: BODY.iter().map(|(j, n)| Ok((*j, b(n)?))).collect::<Result<_, String>>()?,
            head: b("head")?,
            face,
            elbow_axis,
            arm_axis,
        })
    }

    fn local(&self, p: &[f32]) -> HashMap<usize, Quat> {
        self.dof.iter().enumerate().map(|(k, &bi)| (bi, rotvec(v3(p[3 * k], p[3 * k + 1], p[3 * k + 2])))).collect()
    }

    /// 17 body joints + EXT points in model space (root at its rest place).
    fn joints(&self, h: &Human, p: &[f32]) -> [V3; NJ] {
        let (_, skin) = h.fk(&self.local(p));
        let mut j = [V3::ZERO; NJ];
        for (k, (bi, r)) in self.ext.iter().enumerate() {
            j[17 + k] = skin[*bi].point(*r);
        }
        for (k, f) in self.face.iter().enumerate() {
            j[k] = skin[self.head].point(*f);
        }
        for &(ji, bi) in &self.body {
            j[ji] = skin[bi].point(h.bones[bi].head);
        }
        j
    }
}

struct Obs {
    kp: Vec<[f32; 3]>,    // x, y, conf (NJ entries)
    unit: f32,            // pixels per "residual unit" (5% of torso length)
    tw: f32,              // temporal-prior weight: low during fast moves so hits stay sharp
    ik: Vec<(usize, V3, f32)>, // planted feet: (joint, model-space target, weight)
}

const W_PRIOR: [f32; 15] = [0.0, 0.8, 0.8, 0.12, 0.2, 0.12, 0.2, 0.15, 0.2, 0.15, 0.2, 0.35, 0.35, 0.5, 0.5];

fn residuals(rig: &Rig, h: &Human, p: &[f32], prev: Option<&[f32]>, o: &Obs, out: &mut Vec<f32>) {
    out.clear();
    let (s, tx, ty) = (p[NP - 3], p[NP - 2], p[NP - 1]);
    let j = rig.joints(h, p);
    for (i, k) in o.kp.iter().enumerate() {
        let c = if k[2] > 0.3 { k[2].sqrt() } else { 0.0 };
        out.push(c * (s * j[i].x + tx - k[0]) / o.unit);
        // toe/heel heights: a camera looking down puts toes lower in the image than heels even on a flat foot,
        // which a level camera model reads as pointed toes. Use them for foot turn (x) only; pitch comes from the
        // level-foot prior below.
        let cy = if (17..21).contains(&i) { 0.0 } else { c };
        out.push(cy * (-s * j[i].y + ty - k[1]) / o.unit);
    }
    for &(a, t, w) in &o.ik {
        let d = (j[a] - t) * w;
        out.extend([d.x, d.y, d.z]);
    }
    for k in 0..DOF.len() {
        for a in 0..3 {
            out.push(W_PRIOR[k] * p[3 * k + a]);
        }
    }
    // feet and knees stay roughly under the hips in depth: a camera looking down makes legs look short, and
    // the cheapest single-view explanation would otherwise be legs scissored front-to-back
    for (a, h, w) in [(15, 11, 2.0), (16, 12, 2.0), (13, 11, 1.0), (14, 12, 1.0)] {
        out.push(w * (j[a].z - j[h].z));
    }
    // feet stay level (toe and heel at their rest height difference): foot pitch is depth, which a front
    // camera can't see, and a foot that just follows a tilted shin looks like tiptoeing
    if let Some(r) = rig.rest_foot_dy {
        for (toe, heel) in [(17, 18), (19, 20)] {
            out.push(15.0 * ((j[toe].y - j[heel].y) - r));
        }
    }
    // hands stay in front of the body: in a front view a fist 20 cm before the belly and one 20 cm behind the
    // hip land on the same pixels, and dancers rarely reach behind themselves
    let fwd = (j[5] - j[6]).cross(v3(0.0, 1.0, 0.0)).norm();
    let chest = (j[5] + j[6] + j[11] + j[12]) * 0.25;
    for w in [9, 10, 7, 8] {
        out.push(12.0 * (-0.03 - (j[w] - chest).dot(fwd)).max(0.0));
    }
    // wrists and ankles: soft wall past ~70 / ~45 degrees (a lone hand or foot can otherwise flip inside out)
    for (k, lim) in [(11, 1.2), (12, 1.2), (13, 0.8), (14, 0.8)] {
        out.push(4.0 * (v3(p[3 * k], p[3 * k + 1], p[3 * k + 2]).len() - lim).max(0.0));
    }
    // spine twist is rare and invisible in 2D: arm placement must not be "explained" by twisting the chest
    out.push(2.5 * p[3 + 1]);
    // body stays roughly upright (pitch/roll); yaw (facing) is free
    out.push(0.6 * p[0]);
    out.push(0.6 * p[2]);
    // no twisting about limb long axes: invisible in 2D, but it flips which way knees/elbows bend
    for k in [7, 9] {
        out.push(2.0 * p[3 * k + 1]);
    }
    for (n, k) in [3usize, 5].iter().enumerate() {
        out.push(1.2 * v3(p[3 * k], p[3 * k + 1], p[3 * k + 2]).dot(rig.arm_axis[n]));
    }
    // thighs rarely swing far backward while dancing; from the front that looks the same as a forward bend,
    // so without this the knee can end up behind the hip (forward lift is negative X)
    for k in [7, 9] {
        out.push(3.0 * (p[3 * k] - 0.25).max(0.0));
    }
    // knees: hinge about X, bend one way only
    for k in [8, 10] {
        out.push(3.0 * p[3 * k + 1]);
        out.push(3.0 * p[3 * k + 2]);
        out.push(4.0 * p[3 * k].min(0.0));
    }
    // elbows: hinge about the flexion axis, no hyperextension
    for (n, k) in [4usize, 6].iter().enumerate() {
        let v = v3(p[3 * k], p[3 * k + 1], p[3 * k + 2]);
        let e = rig.elbow_axis[n];
        let along = v.dot(e);
        let off = v - e * along;
        out.extend([1.5 * off.x, 1.5 * off.y, 1.5 * off.z, 4.0 * along.min(0.0)]);
    }
    if let Some(q) = prev {
        for i in 0..NP - 3 {
            out.push(o.tw * (p[i] - q[i]));
        }
        out.push(4.0 * (p[NP - 3] - q[NP - 3]) / q[NP - 3].max(1e-3));
        out.push(1.0 * (p[NP - 2] - q[NP - 2]) / o.unit);
        out.push(1.0 * (p[NP - 1] - q[NP - 1]) / o.unit);
    }
}

/// Solve A x = b (A symmetric positive definite, n x n) by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs())).unwrap();
        if piv != c {
            for k in 0..n {
                a.swap(c * n + k, piv * n + k);
            }
            b.swap(c, piv);
        }
        let d = a[c * n + c];
        if d.abs() < 1e-12 {
            continue;
        }
        for r in c + 1..n {
            let f = a[r * n + c] / d;
            if f != 0.0 {
                for k in c..n {
                    a[r * n + k] -= f * a[c * n + k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r * n + k] * x[k]).sum();
        let d = a[r * n + r];
        x[r] = if d.abs() < 1e-12 { 0.0 } else { (b[r] - s) / d };
    }
    x
}

fn fit_frame(rig: &Rig, h: &Human, mut p: Vec<f32>, prev: Option<&[f32]>, o: &Obs, iters: usize) -> (Vec<f32>, f32) {
    let mut r = Vec::new();
    let mut r2 = Vec::new();
    residuals(rig, h, &p, prev, o, &mut r);
    let cost = |r: &[f32]| r.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>();
    let mut c0 = cost(&r);
    let mut lambda = 1e-2f64;
    for _ in 0..iters {
        // numeric Jacobian (forward differences)
        let m = r.len();
        let mut jac = vec![0f64; m * NP];
        for i in 0..NP {
            let eps = if i == NP - 3 { 1e-3 * p[i].abs().max(1.0) } else if i >= NP - 2 { 0.5 } else { 1e-3 };
            let mut q = p.clone();
            q[i] += eps;
            residuals(rig, h, &q, prev, o, &mut r2);
            for k in 0..m {
                jac[k * NP + i] = ((r2[k] - r[k]) / eps) as f64;
            }
        }
        let mut jtj = vec![0f64; NP * NP];
        let mut jtr = vec![0f64; NP];
        for k in 0..m {
            let row = &jac[k * NP..(k + 1) * NP];
            for i in 0..NP {
                if row[i] == 0.0 {
                    continue;
                }
                jtr[i] -= row[i] * r[k] as f64;
                for jj in i..NP {
                    jtj[i * NP + jj] += row[i] * row[jj];
                }
            }
        }
        for i in 0..NP {
            for jj in 0..i {
                jtj[i * NP + jj] = jtj[jj * NP + i];
            }
        }
        let mut improved = false;
        for _ in 0..6 {
            let mut a = jtj.clone();
            for i in 0..NP {
                a[i * NP + i] += lambda * (1.0 + jtj[i * NP + i]);
            }
            let dx = solve(a, jtr.clone(), NP);
            let q: Vec<f32> = p.iter().zip(&dx).map(|(x, d)| x + *d as f32).collect();
            residuals(rig, h, &q, prev, o, &mut r2);
            let c1 = cost(&r2);
            if c1 < c0 {
                p = q;
                std::mem::swap(&mut r, &mut r2);
                c0 = c1;
                lambda = (lambda * 0.3).max(1e-6);
                improved = true;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    // RMS reprojection error in pixels over confident joints
    let j = rig.joints(h, &p);
    let (s, tx, ty) = (p[NP - 3], p[NP - 2], p[NP - 1]);
    let (mut e, mut n) = (0.0f32, 0.0f32);
    for (i, k) in o.kp.iter().enumerate().take(17) {
        if k[2] > 0.3 {
            e += (s * j[i].x + tx - k[0]).powi(2) + (-s * j[i].y + ty - k[1]).powi(2);
            n += 1.0;
        }
    }
    (p, (e / n.max(1.0)).sqrt())
}

/// The performer's limbs rarely match the rig's proportions, and in a single view any length mismatch
/// is "explained" by tilting the limb in depth (5% short -> ~18 degrees). Measure each segment from the
/// clip (95th percentile of its 2D length relative to the torso: the moments it faces the camera), then
/// rescale the keypoint chains outward from shoulders/hips so the rig's proportions are matched.
fn retarget_proportions(mut frames: Vec<Option<Vec<[f32; 3]>>>, rest: &[V3; NJ], torso3: f32) -> Vec<Option<Vec<[f32; 3]>>> {
    const SEGS: [(usize, usize, usize, usize); 4] = [(11, 13, 12, 14), (13, 15, 14, 16), (5, 7, 6, 8), (7, 9, 8, 10)]; // thigh, shin, upper arm, forearm (L, R)
    let d2 = |k: &[[f32; 3]], a: usize, b: usize| ((k[a][0] - k[b][0]).powi(2) + (k[a][1] - k[b][1]).powi(2)).sqrt();
    let mut ratio = [1.0f32; 4];
    for (si, &(a, b, c, d)) in SEGS.iter().enumerate() {
        let mut rel: Vec<f32> = Vec::new();
        for k in frames.iter().flatten() {
            let torso = (((k[5][0] + k[6][0]) - (k[11][0] + k[12][0])).powi(2) + ((k[5][1] + k[6][1]) - (k[11][1] + k[12][1])).powi(2)).sqrt() * 0.5;
            if torso < 5.0 {
                continue;
            }
            for (x, y) in [(a, b), (c, d)] {
                if k[x][2] > 0.5 && k[y][2] > 0.5 {
                    rel.push(d2(k, x, y) / torso);
                }
            }
        }
        if rel.len() < 10 {
            continue;
        }
        rel.sort_by(f32::total_cmp);
        let subject = rel[(rel.len() as f32 * 0.95) as usize - 1];
        let model = ((rest[a] - rest[b]).len() + (rest[c] - rest[d]).len()) * 0.5 / torso3;
        ratio[si] = (model / subject).clamp(0.7, 1.5);
    }
    // shoulder and hip width: a narrower-looking body would otherwise be "explained" by turning it sideways
    let mut width = [1.0f32; 2];
    for (wi, &(a, b)) in [(5usize, 6usize), (11, 12)].iter().enumerate() {
        let mut rel: Vec<f32> = frames
            .iter()
            .flatten()
            .filter(|k| k[a][2] > 0.5 && k[b][2] > 0.5)
            .filter_map(|k| {
                let torso = (((k[5][0] + k[6][0]) - (k[11][0] + k[12][0])).powi(2) + ((k[5][1] + k[6][1]) - (k[11][1] + k[12][1])).powi(2)).sqrt() * 0.5;
                (torso > 5.0).then(|| d2(k, a, b) / torso)
            })
            .collect();
        if rel.len() >= 10 {
            rel.sort_by(f32::total_cmp);
            let subject = rel[(rel.len() as f32 * 0.95) as usize - 1];
            width[wi] = ((rest[a] - rest[b]).len() / torso3 / subject).clamp(0.6, 1.6);
        }
    }
    if std::env::var_os("CINE_DEBUG").is_some() {
        eprintln!("  width correction shoulders {:.3} hips {:.3}", width[0], width[1]);
    }
    for k in frames.iter_mut().flatten() {
        for (wi, (a, b)) in [(5usize, 6usize), (11, 12)].into_iter().enumerate() {
            let m = [(k[a][0] + k[b][0]) * 0.5, (k[a][1] + k[b][1]) * 0.5];
            // move each shoulder/hip and the whole limb hanging from it by the same offset
            let chains: [(usize, [usize; 2]); 2] = if wi == 0 { [(5, [7, 9]), (6, [8, 10])] } else { [(11, [13, 15]), (12, [14, 16])] };
            for (j, kids) in chains {
                for c in 0..2 {
                    let off = (k[j][c] - m[c]) * (width[wi] - 1.0);
                    k[j][c] += off;
                    for kid in kids {
                        k[kid][c] += off;
                    }
                }
            }
        }
    }
    if std::env::var_os("CINE_DEBUG").is_some() {
        eprintln!("  proportion correction thigh {:.3} shin {:.3} upper arm {:.3} forearm {:.3}", ratio[0], ratio[1], ratio[2], ratio[3]);
    }
    for k in frames.iter_mut().flatten() {
        // walk each chain outward, keeping each segment's 2D direction and rescaling its length
        let orig = k.clone();
        let mut set = |child: usize, parent: usize, si: usize, k: &mut Vec<[f32; 3]>| {
            let dir = [orig[child][0] - orig[parent][0], orig[child][1] - orig[parent][1]];
            k[child][0] = k[parent][0] + dir[0] * ratio[si];
            k[child][1] = k[parent][1] + dir[1] * ratio[si];
        };
        for (c, p, si) in [(13, 11, 0), (15, 13, 1), (14, 12, 0), (16, 14, 1), (7, 5, 2), (9, 7, 3), (8, 6, 2), (10, 8, 3)] {
            set(c, p, si, k);
        }
    }
    frames
}

pub struct FitReport {
    pub frames: usize,
    pub tracked: usize,
    pub rms_px: f32,
}

/// Finger curl 0..1 from one hand's 21 whole-body points (straight finger: tip as far from the knuckle as the
/// chain is long; fist: tip folded back near it). Foreshortening shrinks both, so the ratio survives it.
fn finger_curl(hand: &[[f32; 3]]) -> [Option<f32>; 5] {
    std::array::from_fn(|f| {
        let ids = [1 + 4 * f, 2 + 4 * f, 3 + 4 * f, 4 + 4 * f];
        if ids.iter().any(|&i| hand[i][2] < 0.35) {
            return None;
        }
        let d = |a: usize, b: usize| ((hand[a][0] - hand[b][0]).powi(2) + (hand[a][1] - hand[b][1]).powi(2)).sqrt();
        let chain = d(ids[0], ids[1]) + d(ids[1], ids[2]) + d(ids[2], ids[3]);
        (chain > 1.0).then(|| ((1.0 - d(ids[0], ids[3]) / chain) / 0.6).clamp(0.0, 1.0))
    })
}

/// Gaussian smoothing with a per-frame width (frames).
fn smooth_series<const N: usize>(x: &[[f32; N]], sigma: &[f32]) -> Vec<[f32; N]> {
    let n = x.len() as i32;
    (0..n)
        .map(|i| {
            let s = sigma[i as usize].max(0.2);
            let r = (s * 2.5).ceil() as i32;
            let mut acc = [0.0; N];
            let mut wsum = 0.0;
            for d in -r..=r {
                let k = (i + d).clamp(0, n - 1) as usize;
                let w = (-(d * d) as f32 / (2.0 * s * s)).exp();
                for (a, v) in acc.iter_mut().zip(&x[k]) {
                    *a += w * v;
                }
                wsum += w;
            }
            acc.map(|v| v / wsum)
        })
        .collect()
}

/// Fit a keypoint file (tools/mocap.py output) to the human. Frames without a person reuse the last pose.
pub fn fit(h: &Human, path: &str) -> Result<(Motion, FitReport), String> {
    let j: Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
    let fps = j["fps"].as_f64().unwrap_or(30.0) as f32;
    let full: Vec<Option<Vec<[f32; 3]>>> = j["frames"]
        .as_array()
        .ok_or("keypoint file has no frames")?
        .iter()
        .map(|f| f.as_array().map(|a| a.iter().map(|k| [0, 1, 2].map(|i| k[i].as_f64().unwrap_or(0.0) as f32)).collect()))
        .collect();
    if full.iter().all(|f| f.is_none()) {
        return Err("no person found in any frame".into());
    }
    let whole = full.iter().flatten().any(|k| k.len() >= 133);
    // body 17 + EXT points (confidence 0 when the file has body points only)
    let pick = |k: &Vec<[f32; 3]>| -> Vec<[f32; 3]> { (0..17).chain(EXT).map(|i| k.get(i).copied().unwrap_or([0.0, 0.0, 0.0])).collect() };
    let frames: Vec<Option<Vec<[f32; 3]>>> = full.iter().map(|f| f.as_ref().map(pick)).collect();
    let rig = Rig::new(h)?;
    let rest = rig.joints(h, &[0.0; NP]);
    let torso3 = ((rest[5] + rest[6]) * 0.5 - (rest[11] + rest[12]) * 0.5).len();
    // proportion retargeting moves wrists and ankles; hand and foot points ride along with them
    const ANCHOR: [usize; 10] = [15, 15, 16, 16, 9, 9, 9, 10, 10, 10];
    let before = frames.clone();
    let mut frames = retarget_proportions(frames, &rest, torso3);
    for (f, b) in frames.iter_mut().zip(&before) {
        if let (Some(k), Some(b)) = (f, b) {
            for (e, &an) in ANCHOR.iter().enumerate() {
                for c in 0..2 {
                    k[17 + e][c] += k[an][c] - b[an][c];
                }
            }
        }
    }
    // 2D speed per frame (fastest limb joint, in residual units): drives how much smoothing each moment gets
    let unit_of = |kp: &Vec<[f32; 3]>| {
        let mid = |a: usize, b: usize| v3((kp[a][0] + kp[b][0]) * 0.5, (kp[a][1] + kp[b][1]) * 0.5, 0.0);
        (mid(5, 6) - mid(11, 12)).len().max(10.0) * 0.05
    };
    let n = frames.len();
    let speed: Vec<f32> = (0..n)
        .map(|i| match (i.checked_sub(1).and_then(|p| frames[p].as_ref()), frames[i].as_ref()) {
            (Some(a), Some(b)) => (5..17).map(|k| ((a[k][0] - b[k][0]).powi(2) + (a[k][1] - b[k][1]).powi(2)).sqrt()).fold(0.0, f32::max) / unit_of(b),
            _ => 0.0,
        })
        .collect();

    let mut params: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut prev: Option<Vec<f32>> = None;
    let (mut err_sum, mut tracked) = (0.0, 0);
    for (fi, f) in frames.iter().enumerate() {
        let Some(kp) = f else {
            params.push(prev.clone().unwrap_or(vec![0.0; NP]));
            continue;
        };
        let mid = |a: usize, b: usize| v3((kp[a][0] + kp[b][0]) * 0.5, (kp[a][1] + kp[b][1]) * 0.5, 0.0);
        let torso_px = (mid(5, 6) - mid(11, 12)).len().max(10.0);
        let o = Obs { kp: kp.clone(), unit: torso_px * 0.05, tw: 1.2 / (1.0 + speed[fi] / 3.0), ik: Vec::new() };
        let init = prev.clone().unwrap_or_else(|| {
            let mut p = vec![0.0; NP];
            let s = torso_px / torso3;
            let hip3 = (rest[11] + rest[12]) * 0.5;
            let hip2 = mid(11, 12);
            p[NP - 3] = s;
            p[NP - 2] = hip2.x - s * hip3.x;
            p[NP - 1] = hip2.y + s * hip3.y;
            p
        });
        let iters = if prev.is_none() { 60 } else { 20 };
        let (mut p, mut e) = fit_frame(&rig, h, init.clone(), prev.as_deref(), &o, iters);
        if prev.is_none() {
            // first frame: also try facing away; keep whichever fits best
            let mut back = init.clone();
            back[1] = std::f32::consts::PI;
            let (pb, eb) = fit_frame(&rig, h, back, None, &o, iters);
            if eb < e {
                (p, e) = (pb, eb);
            }
        }
        if std::env::var_os("CINE_DEBUG").is_some() && tracked % 48 == 0 {
            let deg = |k: usize| format!("({:.0},{:.0},{:.0})", p[3 * k].to_degrees(), p[3 * k + 1].to_degrees(), p[3 * k + 2].to_degrees());
            eprintln!("  frame {tracked}: err {e:.1}px speed {:.1} root {} spine {} wrist L {} foot L {}", speed[fi], deg(0), deg(1), deg(11), deg(13));
        }
        err_sum += e;
        tracked += 1;
        prev = Some(p.clone());
        params.push(p);
    }

    // speed-adaptive smoothing: held poses get ~1.2 frames of blur, fast hits almost none
    let sigma: Vec<f32> = speed.iter().map(|v| (1.2 / (1.0 + v / 3.0)).clamp(0.35, 1.2)).collect();
    let arr: Vec<[f32; NP]> = params.iter().map(|p| std::array::from_fn(|i| p[i])).collect();
    let mut smoothed: Vec<Vec<f32>> = smooth_series(&arr, &sigma).into_iter().map(|a| a.to_vec()).collect();

    // foot locking + jumps: pin the stance ankle in world xz, shift the root instead
    let mut shift_v = Vec::with_capacity(n);
    let mut jump_v = Vec::with_capacity(n);
    let mut shift = V3::ZERO;
    let mut stance: Option<(usize, V3)> = None; // (ankle joint, locked world xz)
    let lowest_img: Vec<f32> = frames.iter().map(|f| f.as_ref().map(|k| k[15][1].max(k[16][1])).unwrap_or(f32::NAN)).collect();
    let win = (fps * 0.75) as i32;
    let mut ground_img = vec![f32::NAN; n];
    let mut ankles = Vec::with_capacity(n);
    for i in 0..n {
        let p = &smoothed[i];
        let jt = rig.joints(h, p);
        let (la, ra) = (jt[15], jt[16]);
        ankles.push((la, ra));
        let lower = if (la.y - ra.y).abs() < 0.03 { stance.map(|s| s.0).unwrap_or(15) } else if la.y < ra.y { 15 } else { 16 };
        let a = if lower == 15 { la } else { ra };
        let a_xz = v3(a.x, 0.0, a.z);
        match stance {
            Some((jid, lock)) if jid == lower => shift = lock - a_xz,
            _ => stance = Some((lower, a_xz + shift)),
        }
        // jump: lowest ankle above the local ground line (running max over +-0.75 s, image y grows downward)
        let mut ground = f32::MIN;
        for d in -win..=win {
            let k = (i as i32 + d).clamp(0, n as i32 - 1) as usize;
            if lowest_img[k].is_finite() {
                ground = ground.max(lowest_img[k]);
            }
        }
        ground_img[i] = ground;
        let jump = if lowest_img[i].is_finite() { ((ground - lowest_img[i]) / p[NP - 3]).max(0.0) } else { 0.0 };
        let jump = if jump > 0.015 { jump } else { 0.0 }; // ignore tracking noise
        if std::env::var_os("CINE_DEBUG").is_some() && i % 40 == 0 {
            eprintln!("  frame {i}: foot-lock shift ({:.2}, {:.2}) jump {jump:.2}", shift.x, shift.z);
        }
        shift_v.push(shift);
        jump_v.push(jump);
    }

    // planted feet: a foot near the ground line and barely moving in the image is in contact. Pin it where
    // the contact began (world xz) and level both planted feet, then re-solve the legs to reach the pins.
    let mut contact = vec![[false; 2]; n];
    for i in 0..n {
        let Some(k) = &frames[i] else { continue };
        let u = unit_of(k);
        for (s, a) in [15usize, 16].iter().enumerate() {
            let v = match i.checked_sub(1).and_then(|p| frames[p].as_ref()) {
                Some(pk) => ((pk[*a][0] - k[*a][0]).powi(2) + (pk[*a][1] - k[*a][1]).powi(2)).sqrt() / u,
                None => 0.0,
            };
            contact[i][s] = jump_v[i] == 0.0 && ground_img[i] - k[*a][1] < 3.0 * u && v < 0.8;
        }
    }
    let mut ik: Vec<Vec<(usize, V3, f32)>> = vec![Vec::new(); n];
    for s in 0..2 {
        let a = 15 + s;
        let mut i = 0;
        while i < n {
            if !contact[i][s] {
                i += 1;
                continue;
            }
            let start = i;
            while i < n && contact[i][s] {
                i += 1;
            }
            let end = i; // exclusive
            if end - start < 3 {
                continue;
            }
            let anc = if s == 0 { ankles[start].0 } else { ankles[start].1 };
            let lock = v3(anc.x, 0.0, anc.z) + shift_v[start];
            for k in start..end {
                let edge = (k - start).min(end - 1 - k) as f32;
                let w = 40.0 * ((edge + 1.0) / 3.0).min(1.0); // ease in/out so the release doesn't pop
                let (la, ra) = ankles[k];
                let y = if contact[k][0] && contact[k][1] { la.y.min(ra.y) } else if s == 0 { la.y } else { ra.y };
                let t = lock - shift_v[k];
                ik[k].push((a, v3(t.x, y, t.z), w));
            }
        }
    }
    let mut pinned = 0;
    for i in 0..n {
        let Some(kp) = &frames[i] else { continue };
        if ik[i].is_empty() {
            continue;
        }
        let o = Obs { kp: kp.clone(), unit: unit_of(kp), tw: 1.5, ik: std::mem::take(&mut ik[i]) };
        smoothed[i] = fit_frame(&rig, h, smoothed[i].clone(), Some(&smoothed[i]), &o, 8).0;
        pinned += 1;
    }

    // finger curl from the hand points, smoothed; unseen fingers hold their last value
    let mut curl: Vec<[f32; 10]> = Vec::new();
    if whole {
        let mut last = [0.3f32; 10];
        let raw: Vec<[f32; 10]> = full
            .iter()
            .map(|f| {
                if let Some(k) = f.as_ref().filter(|k| k.len() >= 133) {
                    for (hand, base) in [(0, 91), (1, 112)] {
                        for (fi, c) in finger_curl(&k[base..base + 21]).into_iter().enumerate() {
                            if let Some(c) = c {
                                last[hand * 5 + fi] = c;
                            }
                        }
                    }
                }
                last
            })
            .collect();
        curl = smooth_series(&raw, &vec![1.5; n]);
    }
    if std::env::var_os("CINE_DEBUG").is_some() {
        eprintln!("  whole-body points: {whole}; feet pinned in {pinned}/{n} frames");
    }

    let mut out: Vec<MFrame> = (0..n).map(|i| MFrame { rots: rig.local(&smoothed[i]).into_iter().collect(), root: v3(shift_v[i].x, jump_v[i], shift_v[i].z) }).collect();
    // keep the bone order identical across frames for slerp pairing
    for f in &mut out {
        f.rots.sort_by_key(|x| x.0);
    }
    Ok((Motion { fps, frames: out, curl }, FitReport { frames: n, tracked, rms_px: err_sum / tracked.max(1) as f32 }))
}

/// Ground-truth check: model-space joint error (cm) between two poses after removing global rotation (yaw)
/// and translation, i.e. MPJPE on the body joints.
pub fn mpjpe_vs(h: &Human, m: &Motion, truth: &dyn Fn(f32) -> HashMap<usize, Quat>) -> Result<f32, String> {
    let rig = Rig::new(h)?;
    let pts = |local: &HashMap<usize, Quat>| -> Vec<V3> {
        let (_, skin) = h.fk(local);
        rig.body.iter().map(|&(_, bi)| skin[bi].point(h.bones[bi].head)).collect()
    };
    let (mut tot, mut cnt) = (0.0, 0.0);
    for (i, _) in m.frames.iter().enumerate() {
        let t = i as f32 / m.fps;
        let a = pts(&m.sample(t).0);
        let b = pts(&truth(t));
        // best yaw alignment (search) after centring
        let ca = a.iter().fold(V3::ZERO, |s, p| s + *p) / a.len() as f32;
        let cb = b.iter().fold(V3::ZERO, |s, p| s + *p) / b.len() as f32;
        let mut best = (f32::MAX, Quat::ID);
        for k in 0..72 {
            let q = Quat::axis_angle(v3(0.0, 1.0, 0.0), k as f32 * 5f32.to_radians());
            let e: f32 = a.iter().zip(&b).map(|(x, y)| (q.rotate(*x - ca) - (*y - cb)).len()).sum::<f32>() / a.len() as f32;
            if e < best.0 {
                best = (e, q);
            }
        }
        if std::env::var_os("CINE_DEBUG").is_some() && i % 24 == 0 {
            let per: Vec<String> = a.iter().zip(&b).map(|(x, y)| format!("{:.0}", (best.1.rotate(*x - ca) - (*y - cb)).len() * 100.0)).collect();
            eprintln!("  t={t:.1}s err {:.1}cm  per-joint [sh L R, el L R, wr L R, hip L R, kn L R, an L R] {}", best.0 * 100.0, per.join(" "));
        }
        tot += best.0;
        cnt += 1.0;
    }
    Ok(tot / cnt * 100.0)
}
