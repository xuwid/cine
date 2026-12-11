// Small vector / transform / rng toolkit. Y-up, right-handed (glTF convention).
use std::ops::{Add, AddAssign, Div, Index, Mul, MulAssign, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

pub const fn v3(x: f32, y: f32, z: f32) -> V3 {
    V3 { x, y, z }
}

impl V3 {
    pub const ZERO: V3 = v3(0.0, 0.0, 0.0);
    pub const ONE: V3 = v3(1.0, 1.0, 1.0);
    pub fn splat(s: f32) -> V3 {
        v3(s, s, s)
    }
    pub fn dot(self, o: V3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: V3) -> V3 {
        v3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    pub fn len(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn norm(self) -> V3 {
        let l = self.len();
        if l > 0.0 { self / l } else { v3(0.0, 1.0, 0.0) }
    }
    pub fn min(self, o: V3) -> V3 {
        v3(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    pub fn max(self, o: V3) -> V3 {
        v3(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
    pub fn abs(self) -> V3 {
        v3(self.x.abs(), self.y.abs(), self.z.abs())
    }
    pub fn max_comp(self) -> f32 {
        self.x.max(self.y).max(self.z)
    }
    pub fn lum(self) -> f32 {
        0.2126 * self.x + 0.7152 * self.y + 0.0722 * self.z
    }
    pub fn lerp(self, o: V3, t: f32) -> V3 {
        self + (o - self) * t
    }
    pub fn exp(self) -> V3 {
        v3(self.x.exp(), self.y.exp(), self.z.exp())
    }
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
    pub fn from_slice(a: &[f32]) -> V3 {
        v3(a[0], a[1], a[2])
    }
}

impl Index<usize> for V3 {
    type Output = f32;
    fn index(&self, i: usize) -> &f32 {
        match i {
            0 => &self.x,
            1 => &self.y,
            _ => &self.z,
        }
    }
}
impl Add for V3 {
    type Output = V3;
    fn add(self, o: V3) -> V3 {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl AddAssign for V3 {
    fn add_assign(&mut self, o: V3) {
        *self = *self + o;
    }
}
impl Sub for V3 {
    type Output = V3;
    fn sub(self, o: V3) -> V3 {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f32> for V3 {
    type Output = V3;
    fn mul(self, s: f32) -> V3 {
        v3(self.x * s, self.y * s, self.z * s)
    }
}
impl Mul<V3> for V3 {
    type Output = V3;
    fn mul(self, o: V3) -> V3 {
        v3(self.x * o.x, self.y * o.y, self.z * o.z)
    }
}
impl MulAssign<V3> for V3 {
    fn mul_assign(&mut self, o: V3) {
        *self = *self * o;
    }
}
impl Div<f32> for V3 {
    type Output = V3;
    fn div(self, s: f32) -> V3 {
        self * (1.0 / s)
    }
}
impl Neg for V3 {
    type Output = V3;
    fn neg(self) -> V3 {
        v3(-self.x, -self.y, -self.z)
    }
}

/// Orthonormal basis around n (Duff et al. 2017).
pub fn onb(n: V3) -> (V3, V3) {
    let s = 1f32.copysign(n.z);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    (v3(1.0 + s * n.x * n.x * a, s * b, -s * n.x), v3(b, s + n.y * n.y * a, -n.y))
}

// ---------------- quaternion ----------------
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub w: f32,
    pub v: V3,
}

impl Quat {
    pub const ID: Quat = Quat { w: 1.0, v: V3::ZERO };
    pub fn axis_angle(axis: V3, rad: f32) -> Quat {
        let (s, c) = (rad * 0.5).sin_cos();
        Quat { w: c, v: axis.norm() * s }
    }
    /// Euler degrees applied X then Y then Z (intrinsic Z*Y*X).
    pub fn euler_deg(e: V3) -> Quat {
        let r = std::f32::consts::PI / 180.0;
        Quat::axis_angle(v3(0.0, 0.0, 1.0), e.z * r)
            * Quat::axis_angle(v3(0.0, 1.0, 0.0), e.y * r)
            * Quat::axis_angle(v3(1.0, 0.0, 0.0), e.x * r)
    }
    pub fn rotate(self, p: V3) -> V3 {
        let t = self.v.cross(p) * 2.0;
        p + t * self.w + self.v.cross(t)
    }
    pub fn norm(self) -> Quat {
        let l = (self.w * self.w + self.v.dot(self.v)).sqrt();
        Quat { w: self.w / l, v: self.v / l }
    }
    pub fn conj(self) -> Quat {
        Quat { w: self.w, v: -self.v }
    }
    pub fn slerp(self, mut o: Quat, t: f32) -> Quat {
        let mut d = self.w * o.w + self.v.dot(o.v);
        if d < 0.0 {
            o = Quat { w: -o.w, v: -o.v };
            d = -d;
        }
        if d > 0.9995 {
            return Quat { w: self.w + (o.w - self.w) * t, v: self.v.lerp(o.v, t) }.norm();
        }
        let th = d.acos();
        let s = th.sin();
        let (a, b) = (((1.0 - t) * th).sin() / s, (t * th).sin() / s);
        Quat { w: self.w * a + o.w * b, v: self.v * a + o.v * b }
    }
}

impl Mul for Quat {
    type Output = Quat;
    fn mul(self, o: Quat) -> Quat {
        Quat { w: self.w * o.w - self.v.dot(o.v), v: o.v * self.w + self.v * o.w + self.v.cross(o.v) }
    }
}

// ---------------- affine transform (3x4) ----------------
#[derive(Clone, Copy, Debug)]
pub struct Xf {
    pub m: [[f32; 4]; 3],
}

impl Xf {
    pub const ID: Xf = Xf { m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]] };

    pub fn trs(t: V3, r: Quat, s: V3) -> Xf {
        let cx = r.rotate(v3(s.x, 0.0, 0.0));
        let cy = r.rotate(v3(0.0, s.y, 0.0));
        let cz = r.rotate(v3(0.0, 0.0, s.z));
        Xf { m: [[cx.x, cy.x, cz.x, t.x], [cx.y, cy.y, cz.y, t.y], [cx.z, cy.z, cz.z, t.z]] }
    }
    pub fn from_cols16(c: &[f32]) -> Xf {
        // glTF column-major 4x4
        Xf { m: [[c[0], c[4], c[8], c[12]], [c[1], c[5], c[9], c[13]], [c[2], c[6], c[10], c[14]]] }
    }
    pub fn point(&self, p: V3) -> V3 {
        let m = &self.m;
        v3(
            m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
            m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
            m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
        )
    }
    pub fn vector(&self, d: V3) -> V3 {
        let m = &self.m;
        v3(
            m[0][0] * d.x + m[0][1] * d.y + m[0][2] * d.z,
            m[1][0] * d.x + m[1][1] * d.y + m[1][2] * d.z,
            m[2][0] * d.x + m[2][1] * d.y + m[2][2] * d.z,
        )
    }
    /// Transform a normal given THIS matrix is the inverse of the object->world matrix.
    pub fn normal_from_inv(&self, n: V3) -> V3 {
        let m = &self.m;
        v3(
            m[0][0] * n.x + m[1][0] * n.y + m[2][0] * n.z,
            m[0][1] * n.x + m[1][1] * n.y + m[2][1] * n.z,
            m[0][2] * n.x + m[1][2] * n.y + m[2][2] * n.z,
        )
        .norm()
    }
    pub fn mul(&self, o: &Xf) -> Xf {
        let mut r = [[0f32; 4]; 3];
        for i in 0..3 {
            for j in 0..4 {
                r[i][j] = self.m[i][0] * o.m[0][j] + self.m[i][1] * o.m[1][j] + self.m[i][2] * o.m[2][j]
                    + if j == 3 { self.m[i][3] } else { 0.0 };
            }
        }
        Xf { m: r }
    }
    pub fn inverse(&self) -> Xf {
        let m = &self.m;
        let (a, b, c) = (m[0][0], m[0][1], m[0][2]);
        let (d, e, f) = (m[1][0], m[1][1], m[1][2]);
        let (g, h, i) = (m[2][0], m[2][1], m[2][2]);
        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        let id = 1.0 / det;
        let inv = [
            [(e * i - f * h) * id, (c * h - b * i) * id, (b * f - c * e) * id],
            [(f * g - d * i) * id, (a * i - c * g) * id, (c * d - a * f) * id],
            [(d * h - e * g) * id, (b * g - a * h) * id, (a * e - b * d) * id],
        ];
        let t = v3(m[0][3], m[1][3], m[2][3]);
        let mut r = [[0f32; 4]; 3];
        for k in 0..3 {
            r[k][0] = inv[k][0];
            r[k][1] = inv[k][1];
            r[k][2] = inv[k][2];
            r[k][3] = -(inv[k][0] * t.x + inv[k][1] * t.y + inv[k][2] * t.z);
        }
        Xf { m: r }
    }
}

// ---------------- RNG (PCG32) ----------------
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut r = Rng(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
        r.next_u32();
        r
    }
    pub fn next_u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        x.rotate_right(rot)
    }
    pub fn f(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16777216.0)
    }
}

pub fn hash3(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6b343) ^ (y as u32).wrapping_mul(0xd8163841) ^ (z as u32).wrapping_mul(0xcb1ab31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1e995);
    h ^= h >> 15;
    (h & 0xffffff) as f32 / 16777215.0
}

/// Smooth 3D value noise in [0,1].
pub fn noise3(p: V3) -> f32 {
    let (fx, fy, fz) = (p.x.floor(), p.y.floor(), p.z.floor());
    let (ix, iy, iz) = (fx as i32, fy as i32, fz as i32);
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (u, v, w) = (s(p.x - fx), s(p.y - fy), s(p.z - fz));
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c = |dx, dy, dz| hash3(ix + dx, iy + dy, iz + dz);
    l(
        l(l(c(0, 0, 0), c(1, 0, 0), u), l(c(0, 1, 0), c(1, 1, 0), u), v),
        l(l(c(0, 0, 1), c(1, 0, 1), u), l(c(0, 1, 1), c(1, 1, 1), u), v),
        w,
    )
}

pub fn fbm(p: V3, oct: u32) -> f32 {
    let (mut a, mut f, mut s, mut n) = (0.5, 1.0, 0.0, 0.0);
    for _ in 0..oct {
        s += a * noise3(p * f);
        n += a;
        a *= 0.5;
        f *= 2.03;
    }
    s / n
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn xf_inverse_roundtrip() {
        let x = Xf::trs(v3(1.0, 2.0, 3.0), Quat::euler_deg(v3(10.0, 40.0, -20.0)), v3(2.0, 0.5, 1.5));
        let p = v3(0.3, -1.2, 4.0);
        let q = x.inverse().point(x.point(p));
        assert!((q - p).len() < 1e-4);
        let r = Quat::euler_deg(v3(0.0, 90.0, 0.0)).rotate(v3(1.0, 0.0, 0.0));
        assert!((r - v3(0.0, 0.0, -1.0)).len() < 1e-5);
    }
}
