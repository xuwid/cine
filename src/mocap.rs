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
const DOF: [&str; 11] = ["root", "spine03", "neck01", "upperarm01.L", "lowerarm01.L", "upperarm01.R", "lowerarm01.R", "upperleg01.L", "lowerleg01.L", "upperleg01.R", "lowerleg01.R"];
const NP: usize = DOF.len() * 3 + 3;
// COCO-17 joint -> skeleton point (bone head) or a face point carried by the head bone
const BODY: [(usize, &str); 12] = [(5, "upperarm01.L"), (6, "upperarm01.R"), (7, "lowerarm01.L"), (8, "lowerarm01.R"), (9, "wrist.L"), (10, "wrist.R"), (11, "upperleg01.L"), (12, "upperleg01.R"), (13, "lowerleg01.L"), (14, "lowerleg01.R"), (15, "foot.L"), (16, "foot.R")];

pub struct MFrame {
    pub rots: Vec<(usize, Quat)>,
    pub root: V3, // x,z: foot-lock shift; y: jump height
}

pub struct Motion {
    pub fps: f32,
    pub frames: Vec<MFrame>,
}

impl Motion {
    pub fn sample(&self, t: f32) -> (HashMap<usize, Quat>, V3) {
        let f = (t * self.fps).clamp(0.0, (self.frames.len() - 1) as f32);
        let (i, a) = (f.floor() as usize, f.fract());
        let (f0, f1) = (&self.frames[i], &self.frames[(i + 1).min(self.frames.len() - 1)]);
        let rots = f0.rots.iter().zip(&f1.rots).map(|(x, y)| (x.0, x.1.slerp(y.1, a))).collect();
        (rots, f0.root.lerp(f1.root, a))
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
        Ok(Rig {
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

    /// 17 joint positions in model space (root at its rest place).
    fn joints(&self, h: &Human, p: &[f32]) -> [V3; 17] {
        let (_, skin) = h.fk(&self.local(p));
        let mut j = [V3::ZERO; 17];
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
    kp: Vec<[f32; 3]>, // x, y, conf
    unit: f32,         // pixels per "residual unit" (5% of torso length)
}

const W_PRIOR: [f32; 11] = [0.0, 0.8, 0.8, 0.12, 0.2, 0.12, 0.2, 0.15, 0.2, 0.15, 0.2];

fn residuals(rig: &Rig, h: &Human, p: &[f32], prev: Option<&[f32]>, o: &Obs, out: &mut Vec<f32>) {
    out.clear();
    let (s, tx, ty) = (p[NP - 3], p[NP - 2], p[NP - 1]);
    let j = rig.joints(h, p);
    for (i, k) in o.kp.iter().enumerate() {
        let c = if k[2] > 0.3 { k[2].sqrt() } else { 0.0 };
        out.push(c * (s * j[i].x + tx - k[0]) / o.unit);
        out.push(c * (-s * j[i].y + ty - k[1]) / o.unit);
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
            out.push(1.2 * (p[i] - q[i]));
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
    for (i, k) in o.kp.iter().enumerate() {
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
fn retarget_proportions(mut frames: Vec<Option<Vec<[f32; 3]>>>, rest: &[V3; 17], torso3: f32) -> Vec<Option<Vec<[f32; 3]>>> {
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

/// Fit a keypoint file (tools/mocap.py output) to the human. Frames without a person reuse the last pose.
pub fn fit(h: &Human, path: &str) -> Result<(Motion, FitReport), String> {
    let j: Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
    let fps = j["fps"].as_f64().unwrap_or(30.0) as f32;
    let frames: Vec<Option<Vec<[f32; 3]>>> = j["frames"]
        .as_array()
        .ok_or("keypoint file has no frames")?
        .iter()
        .map(|f| f.as_array().map(|a| a.iter().map(|k| [0, 1, 2].map(|i| k[i].as_f64().unwrap_or(0.0) as f32)).collect()))
        .collect();
    if frames.iter().all(|f| f.is_none()) {
        return Err("no person found in any frame".into());
    }
    let rig = Rig::new(h)?;
    let rest = rig.joints(h, &[0.0; NP]);
    let torso3 = ((rest[5] + rest[6]) * 0.5 - (rest[11] + rest[12]) * 0.5).len();
    let frames = retarget_proportions(frames, &rest, torso3);

    let mut params: Vec<Vec<f32>> = Vec::with_capacity(frames.len());
    let mut prev: Option<Vec<f32>> = None;
    let (mut err_sum, mut tracked) = (0.0, 0);
    for f in &frames {
        let Some(kp) = f else {
            params.push(prev.clone().unwrap_or(vec![0.0; NP]));
            continue;
        };
        let mid = |a: usize, b: usize| v3((kp[a][0] + kp[b][0]) * 0.5, (kp[a][1] + kp[b][1]) * 0.5, 0.0);
        let torso_px = (mid(5, 6) - mid(11, 12)).len().max(10.0);
        let o = Obs { kp: kp.clone(), unit: torso_px * 0.05 };
        let init = prev.clone().unwrap_or_else(|| {
            let mut p = vec![0.0; NP];
            let s = torso_px / torso3;
            let hip3 = (rest[11] + rest[12]) * 0.5;
            let hip2 = mid(11, 12);
            p[NP - 3] = s;
            p[NP - 2] = hip2.x - s * hip3.x;
            p[NP - 1] = hip2.y + s * hip3.y;
            // first frame: also try facing away; keep whichever fits best
            p
        });
        let iters = if prev.is_none() { 60 } else { 20 };
        let (mut p, mut e) = fit_frame(&rig, h, init.clone(), prev.as_deref(), &o, iters);
        if prev.is_none() {
            let mut back = init.clone();
            back[1] = std::f32::consts::PI; // root yaw 180
            let (pb, eb) = fit_frame(&rig, h, back, None, &o, iters);
            if eb < e {
                (p, e) = (pb, eb);
            }
        }
        if std::env::var_os("CINE_DEBUG").is_some() && tracked % 48 == 0 {
            let deg = |k: usize| format!("({:.0},{:.0},{:.0})", p[3 * k].to_degrees(), p[3 * k + 1].to_degrees(), p[3 * k + 2].to_degrees());
            eprintln!("  frame {tracked}: err {e:.1}px root {} spine {} upleg L {} R {} knee L {} R {} s {:.0}", deg(0), deg(1), deg(7), deg(9), deg(8), deg(10), p[NP - 3]);
        }
        err_sum += e;
        tracked += 1;
        prev = Some(p.clone());
        params.push(p);
    }

    // temporal Gaussian smoothing of the joint parameters (sigma = 1 frame)
    let n = params.len();
    let smoothed: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            let mut acc = vec![0.0; NP];
            let mut wsum = 0.0;
            for d in -2i32..=2 {
                let k = (i as i32 + d).clamp(0, n as i32 - 1) as usize;
                let w = (-(d * d) as f32 / 2.0).exp();
                for (a, x) in acc.iter_mut().zip(&params[k]) {
                    *a += w * x;
                }
                wsum += w;
            }
            acc.iter().map(|x| x / wsum).collect()
        })
        .collect();

    // foot locking + jumps: pin the stance ankle in world xz, shift the root instead
    let mut out = Vec::with_capacity(n);
    let mut shift = V3::ZERO;
    let mut stance: Option<(usize, V3)> = None; // (ankle joint, locked world xz)
    let lowest_img: Vec<f32> = frames.iter().map(|f| f.as_ref().map(|k| k[15][1].max(k[16][1])).unwrap_or(f32::NAN)).collect();
    let win = (fps * 0.75) as i32;
    for i in 0..n {
        let p = &smoothed[i];
        let jt = rig.joints(h, p);
        let (la, ra) = (jt[15], jt[16]);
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
        let jump = if lowest_img[i].is_finite() { ((ground - lowest_img[i]) / p[NP - 3]).max(0.0) } else { 0.0 };
        let jump = if jump > 0.015 { jump } else { 0.0 }; // ignore tracking noise
        if std::env::var_os("CINE_DEBUG").is_some() && i % 40 == 0 {
            eprintln!("  frame {i}: foot-lock shift ({:.2}, {:.2}) jump {jump:.2}", shift.x, shift.z);
        }
        out.push(MFrame { rots: rig.local(p).into_iter().collect(), root: v3(shift.x, jump, shift.z) });
    }
    // keep the bone order identical across frames for slerp pairing
    for f in &mut out {
        f.rots.sort_by_key(|x| x.0);
    }
    Ok((Motion { fps, frames: out }, FitReport { frames: n, tracked, rms_px: err_sum / tracked.max(1) as f32 }))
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
