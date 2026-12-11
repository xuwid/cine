// Keyframe tracks, easing, transform animation and cinematic camera rigs.
use crate::math::*;

#[derive(Clone, Copy, Debug)]
pub enum Ease {
    Linear,
    In,
    Out,
    InOut,
    Hold,
}

impl Ease {
    pub fn parse(s: &str) -> Ease {
        match s {
            "linear" => Ease::Linear,
            "in" | "ease_in" => Ease::In,
            "out" | "ease_out" => Ease::Out,
            "hold" | "step" => Ease::Hold,
            _ => Ease::InOut,
        }
    }
    pub fn apply(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Ease::Linear => t,
            Ease::In => t * t * t,
            Ease::Out => 1.0 - (1.0 - t).powi(3),
            Ease::InOut => {
                if t < 0.5 { 4.0 * t * t * t } else { 1.0 - (-2.0 * t + 2.0).powi(3) * 0.5 }
            }
            Ease::Hold => 0.0,
        }
    }
}

pub trait Interp: Copy {
    fn interp(a: Self, b: Self, t: f32) -> Self;
    /// Catmull-Rom through p1..p2 (default: plain interp).
    fn spline(_p0: Self, p1: Self, p2: Self, _p3: Self, t: f32) -> Self {
        Self::interp(p1, p2, t)
    }
}
impl Interp for f32 {
    fn interp(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }
}
impl Interp for V3 {
    fn interp(a: V3, b: V3, t: f32) -> V3 {
        a.lerp(b, t)
    }
    fn spline(p0: V3, p1: V3, p2: V3, p3: V3, t: f32) -> V3 {
        let (t2, t3) = (t * t, t * t * t);
        (p1 * 2.0 + (p2 - p0) * t + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2 + (p1 * 3.0 - p0 - p2 * 3.0 + p3) * t3) * 0.5
    }
}
impl Interp for Quat {
    fn interp(a: Quat, b: Quat, t: f32) -> Quat {
        a.slerp(b, t)
    }
}

#[derive(Clone)]
pub struct Key<T> {
    pub t: f32,
    pub v: T,
    pub ease: Ease, // easing of the segment that STARTS at this key
}

#[derive(Clone)]
pub struct Track<T: Interp> {
    pub keys: Vec<Key<T>>,
    pub smooth: bool,
}

impl<T: Interp> Track<T> {
    pub fn constant(v: T) -> Track<T> {
        Track { keys: vec![Key { t: 0.0, v, ease: Ease::Linear }], smooth: false }
    }
    pub fn at(&self, t: f32) -> T {
        let k = &self.keys;
        if t <= k[0].t || k.len() == 1 {
            return k[0].v;
        }
        let last = k.len() - 1;
        if t >= k[last].t {
            return k[last].v;
        }
        let i = k.iter().rposition(|key| key.t <= t).unwrap_or(0);
        let (a, b) = (&k[i], &k[i + 1]);
        let u = a.ease.apply((t - a.t) / (b.t - a.t).max(1e-6));
        if self.smooth {
            let p0 = if i > 0 { k[i - 1].v } else { a.v };
            let p3 = if i + 2 <= last { k[i + 2].v } else { b.v };
            T::spline(p0, a.v, b.v, p3, u)
        } else {
            T::interp(a.v, b.v, u)
        }
    }
}

/// Object transform over time: base TRS, optional keyframe tracks, optional baked simulation.
#[derive(Clone)]
pub struct TrsAnim {
    pub pos: Track<V3>,
    pub rot: Track<Quat>,
    pub scl: Track<V3>,
    /// Baked physics: (start_time, dt, samples of (position, rotation)). Overrides pos/rot.
    pub baked: Option<(f32, f32, Vec<(V3, Quat)>)>,
}

impl TrsAnim {
    pub fn fixed(p: V3, r: Quat, s: V3) -> TrsAnim {
        TrsAnim { pos: Track::constant(p), rot: Track::constant(r), scl: Track::constant(s), baked: None }
    }
    pub fn at(&self, t: f32) -> Xf {
        let s = self.scl.at(t);
        if let Some((t0, dt, smp)) = &self.baked {
            let f = ((t - t0) / dt).max(0.0);
            let i = (f.floor() as usize).min(smp.len() - 1);
            let j = (i + 1).min(smp.len() - 1);
            let u = f - f.floor();
            let (p, r) = (smp[i].0.lerp(smp[j].0, u), smp[i].1.slerp(smp[j].1, u));
            return Xf::trs(p, r, s);
        }
        Xf::trs(self.pos.at(t), self.rot.at(t), s)
    }
}

// ---------------- camera ----------------
#[derive(Clone)]
pub enum CamPath {
    Keys { pos: Track<V3>, target: Track<V3> },
    /// Orbit (optionally spiralling in/out) around a centre.
    Orbit { center: V3, r0: f32, r1: f32, h0: f32, h1: f32, a0: f32, a1: f32, t0: f32, t1: f32, ease: Ease, target: Track<V3> },
}

#[derive(Clone)]
pub enum Focus {
    Distance(Track<f32>),
    Target,         // distance to the look-at point
    Object(String), // distance to a named object's centre
}

#[derive(Clone)]
pub struct CameraAnim {
    pub path: CamPath,
    pub lens_mm: Track<f32>,
    pub fstop: Track<f32>,
    pub roll: Track<f32>,
    pub focus: Focus,
    pub handheld: f32, // amplitude in degrees (0 = locked off)
    pub handheld_freq: f32,
    pub sensor_mm: f32,
    pub shutter_deg: f32,
}

pub struct CamState {
    pub pos: V3,
    pub fwd: V3,
    pub right: V3,
    pub up: V3,
    pub lens_mm: f32,
    pub fstop: f32,
    pub target: V3,
}

impl CameraAnim {
    pub fn at(&self, t: f32) -> CamState {
        let (pos, target) = match &self.path {
            CamPath::Keys { pos, target } => (pos.at(t), target.at(t)),
            CamPath::Orbit { center, r0, r1, h0, h1, a0, a1, t0, t1, ease, target } => {
                let u = ease.apply((t - t0) / (t1 - t0).max(1e-6));
                let a = (a0 + (a1 - a0) * u).to_radians();
                let r = r0 + (r1 - r0) * u;
                let h = h0 + (h1 - h0) * u;
                (*center + v3(r * a.sin(), h, r * a.cos()), target.at(t))
            }
        };
        let mut fwd = (target - pos).norm();
        let mut roll = self.roll.at(t);
        if self.handheld > 0.0 {
            // low-frequency, layered noise: breathing + operator sway
            let f = self.handheld_freq;
            let n = |seed: f32| (fbm(v3(t * f, seed, 0.37), 3) - 0.5) * 2.0;
            let (yaw, pitch) = (n(1.7) * self.handheld, n(5.3) * self.handheld * 0.7);
            roll += n(9.1) * self.handheld * 0.5;
            let up0 = v3(0.0, 1.0, 0.0);
            fwd = Quat::axis_angle(up0, yaw.to_radians()).rotate(fwd);
            let right = fwd.cross(up0).norm();
            fwd = Quat::axis_angle(right, pitch.to_radians()).rotate(fwd);
        }
        let mut right = fwd.cross(v3(0.0, 1.0, 0.0)).norm();
        let mut up = right.cross(fwd);
        if roll != 0.0 {
            let q = Quat::axis_angle(fwd, roll.to_radians());
            right = q.rotate(right);
            up = q.rotate(up);
        }
        CamState { pos, fwd, right, up, lens_mm: self.lens_mm.at(t), fstop: self.fstop.at(t), target }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn track_easing_and_ends() {
        let tr = Track {
            keys: vec![Key { t: 0.0, v: 0.0f32, ease: Ease::InOut }, Key { t: 2.0, v: 10.0, ease: Ease::Linear }],
            smooth: false,
        };
        assert_eq!(tr.at(-1.0), 0.0);
        assert_eq!(tr.at(5.0), 10.0);
        assert!((tr.at(1.0) - 5.0).abs() < 1e-4);
        assert!(tr.at(0.5) < 2.5); // ease-in at the start
    }
}
