// Unidirectional path tracer: GGX/Lambert PBR + smooth dielectrics, HDRI + sun + point lights with
// next-event estimation and MIS, thin-lens depth of field, shutter-time motion blur.
use crate::anim::Focus;
use crate::math::*;
use crate::scene::Scene;
use rayon::prelude::*;
use std::f32::consts::PI;

const TIME_SAMPLES: usize = 8; // discrete shutter sub-frames for motion blur

pub struct Frame {
    pub w: usize,
    pub h: usize,
    pub color: Vec<V3>,
    pub albedo: Vec<V3>,
    pub normal: Vec<V3>,
    pub depth: Vec<f32>,
}

struct Inst {
    xf: Xf,
    inv: Xf,
    lo: V3,
    hi: V3,
}

struct Cam {
    pos: V3,
    fwd: V3,
    right: V3,
    up: V3,
    tan_half: f32,
    aperture: f32,
    focus: f32,
}

struct Ctx<'a> {
    sc: &'a Scene,
    inst: Vec<Vec<Inst>>, // [time][object]
    cams: Vec<Cam>,
}

struct Isect {
    obj: usize,
    p_smooth: V3, // hit point lifted onto the smooth (vertex-normal) surface: shadow-terminator fix
    nspec: V3,
    sss: V3,
    t: f32,
    p: V3,
    ng: V3,
    ns: V3,
    base: V3,
    metallic: f32,
    rough: f32,
    transmission: f32,
    ior: f32,
    emission: V3,
}

impl<'a> Ctx<'a> {
    fn new(sc: &'a Scene, t: f32) -> Ctx<'a> {
        let shutter = sc.camera.shutter_deg / 360.0 / sc.out.fps;
        let times: Vec<f32> = (0..TIME_SAMPLES).map(|k| t + (k as f32 + 0.5) / TIME_SAMPLES as f32 * shutter).collect();
        let inst = times
            .iter()
            .map(|&tt| {
                sc.objects
                    .iter()
                    .map(|o| {
                        let xf = o.anim.at(tt);
                        let (blo, bhi) = (sc.meshes[o.mesh].1.lo, sc.meshes[o.mesh].1.hi);
                        let mut lo = V3::splat(f32::MAX);
                        let mut hi = V3::splat(f32::MIN);
                        for i in 0..8 {
                            let c = v3(if i & 1 == 0 { blo.x } else { bhi.x }, if i & 2 == 0 { blo.y } else { bhi.y }, if i & 4 == 0 { blo.z } else { bhi.z });
                            let w = xf.point(c);
                            lo = lo.min(w);
                            hi = hi.max(w);
                        }
                        Inst { inv: xf.inverse(), xf, lo, hi }
                    })
                    .collect()
            })
            .collect::<Vec<Vec<Inst>>>();
        let cams = times
            .iter()
            .enumerate()
            .map(|(k, &tt)| {
                let c = sc.camera.at(tt);
                let focus = match &sc.camera.focus {
                    Focus::Distance(tr) => tr.at(tt),
                    Focus::Target => (c.target - c.pos).dot(c.fwd),
                    Focus::Object(name) => sc
                        .objects
                        .iter()
                        .position(|o| &o.name == name)
                        .map(|i| (inst[k][i].xf.point(sc.objects[i].center) - c.pos).dot(c.fwd))
                        .unwrap_or((c.target - c.pos).dot(c.fwd)),
                }
                .max(0.05);
                Cam {
                    pos: c.pos,
                    fwd: c.fwd,
                    right: c.right,
                    up: c.up,
                    tan_half: sc.camera.sensor_mm * 0.5 / c.lens_mm,
                    aperture: (c.lens_mm / 1000.0) / c.fstop.max(0.5) * 0.5,
                    focus,
                }
            })
            .collect();
        Ctx { sc, inst, cams }
    }

    /// Closest/any hit, skipping alpha-cutout texels (leaves, fences): re-traces past them.
    fn trace(&self, o: V3, d: V3, tmax: f32, k: usize, any: bool) -> Option<(usize, crate::bvh::Hit)> {
        if !self.sc.has_cutouts {
            return self.trace_raw(o, d, tmax, k, any);
        }
        let mut skipped = 0.0f32;
        for _ in 0..32 {
            // any-hit could return a cut-out texel behind a real occluder, so use closest-hit here
            let (oi, mut h) = self.trace_raw(o + d * skipped, d, tmax - skipped, k, false)?;
            if !self.cut_out(oi, &h) {
                h.t += skipped;
                return Some((oi, h));
            }
            skipped += h.t + 1e-4;
        }
        None
    }

    fn cut_out(&self, oi: usize, h: &crate::bvh::Hit) -> bool {
        let mat = self.mat_of(oi, h.tri);
        let Some(t) = (mat.alpha_cutoff > 0.0).then_some(()).and(mat.albedo.as_ref()) else { return false };
        let m = &self.sc.meshes[self.sc.objects[oi].mesh].0;
        let [a, b, c] = m.tri[h.tri as usize].map(|i| i as usize);
        let w = 1.0 - h.u - h.v;
        let (u, v) = (m.uv[a][0] * w + m.uv[b][0] * h.u + m.uv[c][0] * h.v, m.uv[a][1] * w + m.uv[b][1] * h.u + m.uv[c][1] * h.v);
        t.alpha(u, v) < mat.alpha_cutoff
    }

    fn trace_raw(&self, o: V3, d: V3, tmax: f32, k: usize, any: bool) -> Option<(usize, crate::bvh::Hit)> {
        let inv_d = v3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut best: Option<(usize, crate::bvh::Hit)> = None;
        let mut tmax = tmax;
        for (i, ins) in self.inst[k].iter().enumerate() {
            let t1 = (ins.lo - o) * inv_d;
            let t2 = (ins.hi - o) * inv_d;
            let tn = t1.min(t2).max_comp();
            let tf = t1.max(t2);
            if tn > tf.x.min(tf.y).min(tf.z) || tf.x.min(tf.y).min(tf.z) < 0.0 || tn > tmax {
                continue;
            }
            let (lo, ld) = (ins.inv.point(o), ins.inv.vector(d));
            if let Some(h) = self.sc.meshes[self.sc.objects[i].mesh].1.trace(lo, ld, tmax, any) {
                tmax = h.t;
                best = Some((i, h));
                if any {
                    return best;
                }
            }
        }
        best
    }

    fn mat_of(&self, oi: usize, tri: u32) -> &crate::material::Material {
        let obj = &self.sc.objects[oi];
        let m = &self.sc.meshes[obj.mesh].0;
        &self.sc.materials[obj.slots.get(m.mat[tri as usize] as usize).copied().unwrap_or(0)]
    }

    /// Light transmittance from o along d up to tmax: 0 if blocked by an opaque surface,
    /// tinted by any glass crossed (thin-glass approximation: no refraction offset).
    fn transmit(&self, mut o: V3, d: V3, mut tmax: f32, k: usize) -> V3 {
        let mut tr = V3::ONE;
        for _ in 0..8 {
            match self.trace(o, d, tmax, k, false) {
                None => return tr,
                Some((oi, h)) => {
                    let m = self.mat_of(oi, h.tri);
                    if m.transmission < 0.5 {
                        return V3::ZERO;
                    }
                    tr *= m.base * 0.92;
                    o = o + d * (h.t + 1e-4);
                    tmax -= h.t + 1e-4;
                }
            }
        }
        V3::ZERO
    }

    fn shade(&self, o: V3, d: V3, k: usize, (oi, h): (usize, crate::bvh::Hit)) -> Isect {
        let obj = &self.sc.objects[oi];
        let m = &self.sc.meshes[obj.mesh].0;
        let tri = m.tri[h.tri as usize];
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let w = 1.0 - h.u - h.v;
        let pl = m.pos[a] * w + m.pos[b] * h.u + m.pos[c] * h.v;
        let nl = (m.nrm[a] * w + m.nrm[b] * h.u + m.nrm[c] * h.v).norm();
        let uv = [m.uv[a][0] * w + m.uv[b][0] * h.u + m.uv[c][0] * h.v, m.uv[a][1] * w + m.uv[b][1] * h.u + m.uv[c][1] * h.v];
        let ngl = (m.pos[b] - m.pos[a]).cross(m.pos[c] - m.pos[a]);
        let mat = &self.sc.materials[obj.slots.get(m.mat[h.tri as usize] as usize).copied().unwrap_or(0)];
        let tan = (m.tan.len() == m.pos.len()).then(|| {
            let t = |i: usize| v3(m.tan[i][0], m.tan[i][1], m.tan[i][2]);
            (t(a) * w + t(b) * h.u + t(c) * h.v, if m.tan[a][3] < 0.0 { -1.0 } else { 1.0 })
        });
        let s = mat.eval(pl, nl, uv, tan);
        let inv = &self.inst[k][oi].inv;
        let ng = inv.normal_from_inv(ngl);
        // Hanika 2021: project onto each vertex's tangent plane and interpolate, so smooth-shaded
        // low-poly faces don't self-shadow in jagged patches near the terminator.
        let lift = |i: usize| pl - m.nrm[i] * (pl - m.pos[i]).dot(m.nrm[i]).min(0.0);
        let ps_local = lift(a) * w + lift(b) * h.u + lift(c) * h.v;
        let p_smooth = self.inst[k][oi].xf.point(ps_local);
        let mut ns = inv.normal_from_inv(s.n);
        let mut nspec = inv.normal_from_inv(s.n_spec);
        let ngf = if ng.dot(d) > 0.0 { -ng } else { ng };
        if ns.dot(ngf) < 0.0 {
            ns = -ns;
            nspec = -nspec;
        }
        Isect {
            p_smooth,
            obj: oi,
            nspec,
            sss: s.sss,
            t: h.t,
            p: o + d * h.t,
            ng,
            ns,
            base: s.base,
            metallic: s.metallic,
            rough: s.rough,
            transmission: s.transmission,
            ior: s.ior,
            emission: s.emission,
        }
    }
}

// ---------------- BSDF ----------------
fn schlick(f0: V3, c: f32) -> V3 {
    f0 + (V3::ONE - f0) * (1.0 - c).clamp(0.0, 1.0).powi(5)
}
fn ggx_d(noh: f32, a2: f32) -> f32 {
    let d = noh * noh * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}
fn g1(nox: f32, a2: f32) -> f32 {
    2.0 * nox / (nox + (a2 + (1.0 - a2) * nox * nox).sqrt())
}
fn spec_prob(s: &Isect, nov: f32) -> f32 {
    let f0 = V3::splat(0.04).lerp(s.base, s.metallic);
    let fs = schlick(f0, nov).lum();
    let fd = (s.base * (1.0 - s.metallic)).lum() * (1.0 - fs);
    (fs / (fs + fd).max(1e-6)).clamp(0.08, 0.98)
}
/// Returns (f * cos, pdf) for wo (towards viewer) and wi (towards light).
fn bsdf_eval(s: &Isect, wo: V3, wi: V3) -> (V3, f32) {
    let n = s.ns;
    let (nol, nov) = (n.dot(wi), n.dot(wo));
    if nol <= 0.0 || nov <= 0.0 {
        return (V3::ZERO, 0.0);
    }
    let h = (wo + wi).norm();
    let (noh, voh) = (n.dot(h).max(0.0), wo.dot(h).max(1e-4));
    let a = s.rough * s.rough;
    let a2 = (a * a).max(1e-6);
    let f0 = V3::splat(0.04).lerp(s.base, s.metallic);
    let fr = schlick(f0, voh);
    let d = ggx_d(noh, a2);
    // specular uses the pore-detailed normal (same lobe, so the pdf below stays close)
    let ns = s.nspec;
    let (nsh, nsl, nsv) = (ns.dot(h).max(0.0), ns.dot(wi).max(1e-4), ns.dot(wo).max(1e-4));
    let spec = fr * (ggx_d(nsh, a2) * g1(nsv, a2) * g1(nsl, a2) / (4.0 * nsv * nsl)) * (nsl / nol);
    let kd = s.base * ((1.0 - s.metallic) / PI) * (V3::ONE - fr);
    let diff = if s.sss.max_comp() > 0.0 {
        // subsurface look: per-channel energy-conserving wrap lighting -> soft, red-tinted terminator
        let wrap = |w: f32| ((nol + w) / (1.0 + w)).max(0.0) / (1.0 + w) / nol;
        let w = s.sss;
        kd * v3(wrap(w.x), wrap(w.y), wrap(w.z))
    } else {
        kd
    };
    let ps = spec_prob(s, nov);
    let pdf = ps * d * noh / (4.0 * voh) + (1.0 - ps) * nol / PI;
    ((diff + spec) * nol, pdf)
}
fn bsdf_sample(s: &Isect, wo: V3, rng: &mut Rng) -> Option<(V3, V3, f32)> {
    let n = s.ns;
    let nov = n.dot(wo);
    if nov <= 0.0 {
        return None;
    }
    let (t, b) = onb(n);
    let (u1, u2) = (rng.f(), rng.f());
    let wi = if rng.f() < spec_prob(s, nov) {
        let a = s.rough * s.rough;
        let a2 = (a * a).max(1e-6);
        let ph = 2.0 * PI * u1;
        let ct = ((1.0 - u2) / (1.0 + (a2 - 1.0) * u2)).sqrt();
        let st = (1.0 - ct * ct).max(0.0).sqrt();
        let h = t * (st * ph.cos()) + b * (st * ph.sin()) + n * ct;
        h * (2.0 * wo.dot(h)) - wo
    } else {
        let r = u1.sqrt();
        let ph = 2.0 * PI * u2;
        t * (r * ph.cos()) + b * (r * ph.sin()) + n * (1.0 - u1).max(0.0).sqrt()
    };
    let (f, pdf) = bsdf_eval(s, wo, wi);
    if pdf <= 1e-8 || f.max_comp() <= 0.0 {
        return None;
    }
    Some((wi, f / pdf, pdf))
}
fn fresnel_dielectric(cosi: f32, eta: f32) -> f32 {
    let sint2 = eta * eta * (1.0 - cosi * cosi);
    if sint2 >= 1.0 {
        return 1.0;
    }
    let cost = (1.0 - sint2).sqrt();
    let rs = (eta * cosi - cost) / (eta * cosi + cost);
    let rp = (cosi - eta * cost) / (cosi + eta * cost);
    0.5 * (rs * rs + rp * rp)
}

fn mis(a: f32, b: f32) -> f32 {
    let (a2, b2) = (a * a, b * b);
    a2 / (a2 + b2).max(1e-12)
}

impl<'a> Ctx<'a> {
    fn sun_hit(&self, d: V3) -> V3 {
        match &self.sc.sun {
            Some(s) if d.dot(s.dir) >= s.cos_max => s.irradiance / (2.0 * PI * (1.0 - s.cos_max)),
            _ => V3::ZERO,
        }
    }

    /// Radiance along a camera ray. Returns (L, first-hit albedo, normal, depth).
    fn radiance(&self, mut o: V3, mut d: V3, k: usize, rng: &mut Rng) -> (V3, V3, V3, f32) {
        let out = &self.sc.out;
        let (mut l, mut beta) = (V3::ZERO, V3::ONE);
        let (mut aov_a, mut aov_n, mut aov_z) = (V3::ONE, V3::ZERO, f32::MAX);
        let mut aov_done = false;
        let mut delta = true;
        let mut last_pdf = 0.0f32;
        let mut travel = 0.0f32; // distance along the primary path (through glass)
        for depth in 0..=out.max_bounces {
            let first = self.trace(o, d, f32::MAX, k, false);
            if depth == 0 {
                if let (Some(vol), Some(sun)) = (out.volume, &self.sc.sun) {
                    // single scattering of sunlight in a homogeneous medium along the camera ray (god rays):
                    // jittered march, one shadow ray per step; the surface behind is dimmed by transmittance
                    let (sigma, g, steps, dmax) = vol;
                    let seg = first.as_ref().map(|h| h.1.t).unwrap_or(dmax).min(dmax);
                    let dt = seg / steps as f32;
                    let ct = d.dot(sun.dir);
                    let phase = (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * ct).max(1e-4).powf(1.5));
                    let jit = rng.f();
                    for i in 0..steps {
                        let t = (i as f32 + jit) * dt;
                        let vis = self.transmit(o + d * t, sun.dir, f32::MAX, k);
                        l += sun.irradiance * vis * (sigma * phase * (-sigma * t).exp() * dt);
                    }
                    if first.is_some() {
                        beta = beta * (-sigma * seg).exp(); // the sky stays clear: the medium is local to the set
                    }
                }
            }
            let Some(hit) = first else {
                let env = self.sc.env.eval(d);
                let sun = self.sun_hit(d);
                let add = if delta {
                    env + sun
                } else {
                    let ws = self.sc.sun.as_ref().map(|s| mis(last_pdf, 1.0 / (2.0 * PI * (1.0 - s.cos_max)))).unwrap_or(1.0);
                    env * mis(last_pdf, self.sc.env.pdf(d)) + sun * ws
                };
                let c = beta * add;
                l += if depth > 0 { clamp_lum(c, out.clamp) } else { c };
                if !aov_done {
                    aov_a = V3::ONE;
                    aov_n = V3::ZERO;
                }
                break;
            };
            let s = self.shade(o, d, k, hit);
            if !aov_done && s.transmission < 0.5 {
                aov_a = s.base.max(V3::splat(0.02));
                aov_n = s.nspec; // keeps pore detail through the denoiser
                aov_z = travel + s.t;
                aov_done = true;
            }
            if s.emission.max_comp() > 0.0 {
                l += beta * s.emission;
            }
            if depth == out.max_bounces {
                break;
            }
            let wo = -d;
            let front = s.ng.dot(d) < 0.0;
            let ngf = if front { s.ng } else { -s.ng };
            if s.transmission >= 0.5 {
                // smooth glass: Fresnel-weighted reflect / refract
                let n = s.ns; // already oriented towards the incoming side
                let eta = if front { 1.0 / s.ior } else { s.ior };
                let cosi = n.dot(wo).clamp(0.0, 1.0);
                let fr = fresnel_dielectric(cosi, eta);
                if rng.f() < fr {
                    d = n * (2.0 * cosi) - wo;
                    o = s.p + ngf * 1e-4;
                } else {
                    let k2 = 1.0 - eta * eta * (1.0 - cosi * cosi);
                    d = (-wo * eta + n * (eta * cosi - k2.max(0.0).sqrt())).norm();
                    o = s.p - ngf * 1e-4;
                    beta *= s.base;
                }
                delta = true;
                travel += s.t;
                continue;
            }
            let eps = ngf * (1e-4 * (1.0 + s.t * 1e-3));
            // use the smooth-surface point only on the side the shading normal faces
            let po = if front { s.p_smooth + eps } else { s.p + eps };
            let mut direct = V3::ZERO;
            // environment NEE
            {
                let (wi, le, pl) = self.sc.env.sample(rng.f(), rng.f());
                if wi.dot(ngf) > 0.0 && pl > 0.0 {
                    let (f, pb) = bsdf_eval(&s, wo, wi);
                    if f.max_comp() > 0.0 {
                        direct += f * le * self.transmit(po, wi, f32::MAX, k) * (mis(pl, pb) / pl);
                    }
                }
            }
            // sun NEE (uniform cone sampling)
            if let Some(sun) = &self.sc.sun {
                let ct = 1.0 - rng.f() * (1.0 - sun.cos_max);
                let st = (1.0 - ct * ct).max(0.0).sqrt();
                let ph = 2.0 * PI * rng.f();
                let (t1, t2) = onb(sun.dir);
                let wi = t1 * (st * ph.cos()) + t2 * (st * ph.sin()) + sun.dir * ct;
                if wi.dot(ngf) > 0.0 {
                    let (f, pb) = bsdf_eval(&s, wo, wi);
                    if f.max_comp() > 0.0 {
                        let pl = 1.0 / (2.0 * PI * (1.0 - sun.cos_max));
                        direct += f * sun.irradiance * self.transmit(po, wi, f32::MAX, k) * mis(pl, pb);
                    }
                }
            }
            // point / sphere lights (soft shadows via jittered surface point)
            for pl in &self.sc.lights {
                let z = 1.0 - 2.0 * rng.f();
                let r = (1.0 - z * z).max(0.0).sqrt();
                let ph = 2.0 * PI * rng.f();
                let lp = pl.pos + v3(r * ph.cos(), z, r * ph.sin()) * pl.radius;
                let to = lp - po;
                let dist2 = to.dot(to).max(1e-4);
                let dist = dist2.sqrt();
                let wi = to / dist;
                if wi.dot(ngf) > 0.0 {
                    let (f, _) = bsdf_eval(&s, wo, wi);
                    if f.max_comp() > 0.0 {
                        direct += f * pl.intensity * self.transmit(po, wi, dist - 1e-3, k) / dist2;
                    }
                }
            }
            let c = beta * direct;
            l += if depth > 0 { clamp_lum(c, out.clamp) } else { c };
            // continue the path
            let Some((wi, w, pdf)) = bsdf_sample(&s, wo, rng) else { break };
            if wi.dot(ngf) <= 0.0 {
                break;
            }
            beta *= w;
            last_pdf = pdf;
            delta = false;
            o = po;
            d = wi;
            if depth >= 3 {
                let q = beta.max_comp().clamp(0.05, 0.95);
                if rng.f() > q {
                    break;
                }
                beta = beta / q;
            }
            if !beta.is_finite() {
                break;
            }
        }
        (l, aov_a, aov_n, aov_z)
    }
}

fn clamp_lum(c: V3, max: f32) -> V3 {
    let y = c.lum();
    if y > max && max > 0.0 { c * (max / y) } else { c }
}

/// Render one frame at `frame` number with `spp` samples per pixel.
pub fn render_frame(sc: &Scene, frame: i32, spp: u32, w: usize, h: usize) -> Frame {
    let t = frame as f32 / sc.out.fps;
    let ctx = Ctx::new(sc, t);
    let mut color = vec![V3::ZERO; w * h];
    let mut albedo = vec![V3::ZERO; w * h];
    let mut normal = vec![V3::ZERO; w * h];
    let mut depth = vec![0f32; w * h];
    let aspect = h as f32 / w as f32;
    color
        .par_chunks_mut(w)
        .zip(albedo.par_chunks_mut(w))
        .zip(normal.par_chunks_mut(w))
        .zip(depth.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (((crow, arow), nrow), drow))| {
            let mut rng = Rng::new((frame as u64) << 40 ^ (y as u64) << 20 ^ 0x9e37);
            for x in 0..w {
                let (mut c, mut a, mut n, mut z) = (V3::ZERO, V3::ZERO, V3::ZERO, f32::MAX);
                for s in 0..spp {
                    let k = ((s as usize) + x * 3 + y * 5) % TIME_SAMPLES;
                    let cam = &ctx.cams[k];
                    let sx = ((x as f32 + rng.f()) / w as f32 * 2.0 - 1.0) * cam.tan_half;
                    let sy = (1.0 - (y as f32 + rng.f()) / h as f32 * 2.0) * cam.tan_half * aspect;
                    let dir = (cam.fwd + cam.right * sx + cam.up * sy).norm();
                    let (mut o, mut d) = (cam.pos, dir);
                    if cam.aperture > 0.0 {
                        let fp = cam.pos + dir * (cam.focus / dir.dot(cam.fwd));
                        let r = rng.f().sqrt() * cam.aperture;
                        let ph = 2.0 * PI * rng.f();
                        o = cam.pos + cam.right * (r * ph.cos()) + cam.up * (r * ph.sin());
                        d = (fp - o).norm();
                    }
                    let (l, aa, nn, zz) = ctx.radiance(o, d, k, &mut rng);
                    if l.is_finite() {
                        c += l;
                    }
                    a += aa;
                    n += nn;
                    z = z.min(zz);
                }
                let inv = 1.0 / spp as f32;
                crow[x] = c * inv;
                arow[x] = a * inv;
                nrow[x] = if n.len() > 0.0 { n.norm() } else { V3::ZERO };
                drow[x] = z;
            }
        });
    Frame { w, h, color, albedo, normal, depth }
}
