// Binned-SAH bounding volume hierarchy over one mesh's triangles (object space).
use crate::math::*;
use crate::mesh::Mesh;

#[derive(Clone, Copy)]
struct Node {
    lo: V3,
    hi: V3,
    first: u32, // leaf: first prim index; inner: left child (right = left+1)
    count: u32, // 0 => inner
}

#[derive(Clone, Copy)]
struct TriP {
    v0: V3,
    e1: V3,
    e2: V3,
}

pub struct Bvh {
    nodes: Vec<Node>,
    idx: Vec<u32>,
    tris: Vec<TriP>,
    pub lo: V3,
    pub hi: V3,
}

#[derive(Clone, Copy)]
pub struct Hit {
    pub t: f32,
    pub tri: u32,
    pub u: f32,
    pub v: f32,
}

const BINS: usize = 12;

impl Bvh {
    pub fn build(m: &Mesh) -> Bvh {
        let tris: Vec<TriP> = m
            .tri
            .iter()
            .map(|t| {
                let (a, b, c) = (m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
                TriP { v0: a, e1: b - a, e2: c - a }
            })
            .collect();
        let n = tris.len();
        let cent: Vec<V3> = tris.iter().map(|t| t.v0 + (t.e1 + t.e2) * (1.0 / 3.0)).collect();
        let tlo: Vec<V3> = tris.iter().map(|t| t.v0.min(t.v0 + t.e1).min(t.v0 + t.e2)).collect();
        let thi: Vec<V3> = tris.iter().map(|t| t.v0.max(t.v0 + t.e1).max(t.v0 + t.e2)).collect();
        let mut b = Bvh { nodes: Vec::with_capacity(2 * n), idx: (0..n as u32).collect(), tris, lo: V3::ZERO, hi: V3::ZERO };
        b.nodes.push(Node { lo: V3::ZERO, hi: V3::ZERO, first: 0, count: n as u32 });
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let (first, count) = (b.nodes[ni].first as usize, b.nodes[ni].count as usize);
            let (mut lo, mut hi, mut clo, mut chi) = (V3::splat(f32::MAX), V3::splat(f32::MIN), V3::splat(f32::MAX), V3::splat(f32::MIN));
            for &i in &b.idx[first..first + count] {
                lo = lo.min(tlo[i as usize]);
                hi = hi.max(thi[i as usize]);
                clo = clo.min(cent[i as usize]);
                chi = chi.max(cent[i as usize]);
            }
            b.nodes[ni].lo = lo;
            b.nodes[ni].hi = hi;
            if count <= 4 {
                continue;
            }
            // pick split by SAH over binned centroids
            let area = |lo: V3, hi: V3| {
                let d = (hi - lo).max(V3::ZERO);
                d.x * d.y + d.y * d.z + d.z * d.x
            };
            let mut best = (f32::MAX, 0usize, 0usize);
            for axis in 0..3 {
                let ext = chi[axis] - clo[axis];
                if ext <= 1e-9 {
                    continue;
                }
                let mut cnt = [0u32; BINS];
                let mut blo = [V3::splat(f32::MAX); BINS];
                let mut bhi = [V3::splat(f32::MIN); BINS];
                for &i in &b.idx[first..first + count] {
                    let k = (((cent[i as usize][axis] - clo[axis]) / ext * BINS as f32) as usize).min(BINS - 1);
                    cnt[k] += 1;
                    blo[k] = blo[k].min(tlo[i as usize]);
                    bhi[k] = bhi[k].max(thi[i as usize]);
                }
                for split in 1..BINS {
                    let (mut l, mut ln, mut llo, mut lhi) = (0.0, 0u32, V3::splat(f32::MAX), V3::splat(f32::MIN));
                    for k in 0..split {
                        ln += cnt[k];
                        llo = llo.min(blo[k]);
                        lhi = lhi.max(bhi[k]);
                    }
                    let (mut rn, mut rlo, mut rhi) = (0u32, V3::splat(f32::MAX), V3::splat(f32::MIN));
                    for k in split..BINS {
                        rn += cnt[k];
                        rlo = rlo.min(blo[k]);
                        rhi = rhi.max(bhi[k]);
                    }
                    if ln == 0 || rn == 0 {
                        continue;
                    }
                    l += ln as f32 * area(llo, lhi) + rn as f32 * area(rlo, rhi);
                    if l < best.0 {
                        best = (l, axis, split);
                    }
                }
            }
            if best.0 == f32::MAX || best.0 >= count as f32 * area(lo, hi) {
                continue; // splitting doesn't pay off: keep as leaf
            }
            let (_, axis, split) = best;
            let ext = chi[axis] - clo[axis];
            let slice = &mut b.idx[first..first + count];
            let mut i = 0;
            let mut j = slice.len();
            while i < j {
                let k = (((cent[slice[i] as usize][axis] - clo[axis]) / ext * BINS as f32) as usize).min(BINS - 1);
                if k < split {
                    i += 1;
                } else {
                    j -= 1;
                    slice.swap(i, j);
                }
            }
            let left = b.nodes.len();
            b.nodes.push(Node { lo: V3::ZERO, hi: V3::ZERO, first: first as u32, count: i as u32 });
            b.nodes.push(Node { lo: V3::ZERO, hi: V3::ZERO, first: (first + i) as u32, count: (count - i) as u32 });
            b.nodes[ni].first = left as u32;
            b.nodes[ni].count = 0;
            stack.push(left);
            stack.push(left + 1);
        }
        b.lo = b.nodes[0].lo;
        b.hi = b.nodes[0].hi;
        b
    }

    #[inline]
    fn slab(n: &Node, o: V3, inv: V3, tmax: f32) -> f32 {
        let t1 = (n.lo - o) * inv;
        let t2 = (n.hi - o) * inv;
        let tn = t1.min(t2).max_comp();
        let tf = t1.max(t2);
        let tf = tf.x.min(tf.y).min(tf.z);
        if tn <= tf && tf > 0.0 && tn < tmax { tn.max(0.0) } else { f32::MAX }
    }

    #[inline]
    fn tri_hit(t: &TriP, o: V3, d: V3, tmax: f32) -> Option<(f32, f32, f32)> {
        let p = d.cross(t.e2);
        let det = t.e1.dot(p);
        if det.abs() < 1e-12 {
            return None;
        }
        let id = 1.0 / det;
        let s = o - t.v0;
        let u = s.dot(p) * id;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(t.e1);
        let v = d.dot(q) * id;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let tt = t.e2.dot(q) * id;
        if tt > 1e-5 && tt < tmax { Some((tt, u, v)) } else { None }
    }

    /// Closest hit (any_hit=true: stop at the first one, for shadow rays).
    pub fn trace(&self, o: V3, d: V3, mut tmax: f32, any_hit: bool) -> Option<Hit> {
        let inv = v3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut best: Option<Hit> = None;
        if Self::slab(&self.nodes[0], o, inv, tmax) == f32::MAX {
            return None;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp] as usize];
            if n.count > 0 {
                for &i in &self.idx[n.first as usize..(n.first + n.count) as usize] {
                    if let Some((t, u, v)) = Self::tri_hit(&self.tris[i as usize], o, d, tmax) {
                        tmax = t;
                        best = Some(Hit { t, tri: i, u, v });
                        if any_hit {
                            return best;
                        }
                    }
                }
                continue;
            }
            let (a, b) = (n.first as usize, n.first as usize + 1);
            let (ta, tb) = (Self::slab(&self.nodes[a], o, inv, tmax), Self::slab(&self.nodes[b], o, inv, tmax));
            // push far child first so the near one is processed next
            let (near, far, tn, tf) = if ta <= tb { (a, b, ta, tb) } else { (b, a, tb, ta) };
            if tf != f32::MAX && sp < 64 {
                stack[sp] = far as u32;
                sp += 1;
            }
            if tn != f32::MAX && sp < 64 {
                stack[sp] = near as u32;
                sp += 1;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh;
    #[test]
    fn hits_sphere_matches_brute_force() {
        let m = mesh::sphere(1.0, 48);
        let b = Bvh::build(&m);
        let mut rng = Rng::new(7);
        for _ in 0..500 {
            let o = v3(rng.f() * 4.0 - 2.0, rng.f() * 4.0 - 2.0, 5.0);
            let d = (v3(rng.f() - 0.5, rng.f() - 0.5, 0.0) * 0.6 - o.norm()).norm();
            let mut brute = f32::MAX;
            for t in &b.tris {
                if let Some((tt, _, _)) = Bvh::tri_hit(t, o, d, brute) {
                    brute = tt;
                }
            }
            let got = b.trace(o, d, f32::MAX, false).map(|h| h.t).unwrap_or(f32::MAX);
            assert!((got - brute).abs() < 1e-4, "{got} vs {brute}");
        }
    }
}
