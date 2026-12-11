// Rigid-body physics: boxes + spheres, sequential-impulse solver with friction & restitution.
// The ground is just a huge static box, so every contact goes through the same two routines.
use crate::math::*;

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Sphere(f32),
    Box(V3), // half extents
}

#[derive(Clone, Debug)]
pub struct Body {
    pub pos: V3,
    pub rot: Quat,
    pub v: V3,
    pub w: V3,
    pub inv_m: f32,
    pub inv_i: V3, // local diagonal inverse inertia
    pub shape: Shape,
    pub rest: f32,
    pub fric: f32,
    asleep: bool,
    still: f32,
}

impl Body {
    pub fn new(shape: Shape, mass: f32, pos: V3, rot: Quat) -> Body {
        let (inv_m, inv_i) = if mass <= 0.0 {
            (0.0, V3::ZERO)
        } else {
            let i = match shape {
                Shape::Sphere(r) => V3::splat(0.4 * mass * r * r),
                Shape::Box(h) => v3(h.y * h.y + h.z * h.z, h.x * h.x + h.z * h.z, h.x * h.x + h.y * h.y) * (mass / 3.0),
            };
            (1.0 / mass, v3(1.0 / i.x, 1.0 / i.y, 1.0 / i.z))
        };
        Body { pos, rot, v: V3::ZERO, w: V3::ZERO, inv_m, inv_i, shape, rest: 0.2, fric: 0.6, asleep: false, still: 0.0 }
    }
    fn dynamic(&self) -> bool {
        self.inv_m > 0.0 && !self.asleep
    }
    fn im(&self) -> f32 {
        if self.dynamic() { self.inv_m } else { 0.0 }
    }
    fn inv_i_world(&self, x: V3) -> V3 {
        if !self.dynamic() {
            return V3::ZERO;
        }
        self.rot.rotate(self.inv_i * self.rot.conj().rotate(x))
    }
    fn vel_at(&self, r: V3) -> V3 {
        self.v + self.w.cross(r)
    }
}

struct Contact {
    a: usize,
    b: usize,
    p: V3,
    n: V3, // from b towards a
    depth: f32,
    jn: f32,
    jt: (f32, f32),
    bias: f32,
}

fn box_points(h: V3) -> Vec<V3> {
    let mut pts = Vec::with_capacity(26);
    for x in [-1.0, 0.0, 1.0f32] {
        for y in [-1.0, 0.0, 1.0f32] {
            for z in [-1.0, 0.0, 1.0f32] {
                let zeros = (x == 0.0) as u8 + (y == 0.0) as u8 + (z == 0.0) as u8;
                if zeros <= 1 {
                    // 8 corners + 12 edge midpoints (catches most edge-edge cases)
                    pts.push(v3(x * h.x, y * h.y, z * h.z));
                }
            }
        }
    }
    pts
}

/// Points of `a`'s box that are inside `b`'s box -> contacts pushing a out of b.
fn box_in_box(bodies: &[Body], a: usize, b: usize, out: &mut Vec<Contact>) {
    let (ba, bb) = (&bodies[a], &bodies[b]);
    let (Shape::Box(ha), Shape::Box(hb)) = (ba.shape, bb.shape) else { return };
    for lp in box_points(ha) {
        let w = ba.pos + ba.rot.rotate(lp);
        let q = bb.rot.conj().rotate(w - bb.pos);
        let pen = hb - q.abs();
        if pen.x <= 0.0 || pen.y <= 0.0 || pen.z <= 0.0 {
            continue;
        }
        let (k, d) = if pen.x < pen.y && pen.x < pen.z { (0, pen.x) } else if pen.y < pen.z { (1, pen.y) } else { (2, pen.z) };
        let mut ax = V3::ZERO;
        match k {
            0 => ax.x = q.x.signum(),
            1 => ax.y = q.y.signum(),
            _ => ax.z = q.z.signum(),
        }
        out.push(Contact { a, b, p: w, n: bb.rot.rotate(ax), depth: d, jn: 0.0, jt: (0.0, 0.0), bias: 0.0 });
    }
}

fn collide(bodies: &[Body], a: usize, b: usize, out: &mut Vec<Contact>) {
    let (ba, bb) = (&bodies[a], &bodies[b]);
    match (ba.shape, bb.shape) {
        (Shape::Sphere(ra), Shape::Sphere(rb)) => {
            let d = ba.pos - bb.pos;
            let l = d.len();
            if l < ra + rb && l > 1e-6 {
                let n = d / l;
                out.push(Contact { a, b, p: bb.pos + n * rb, n, depth: ra + rb - l, jn: 0.0, jt: (0.0, 0.0), bias: 0.0 });
            }
        }
        (Shape::Sphere(r), Shape::Box(h)) | (Shape::Box(h), Shape::Sphere(r)) => {
            let (s, x) = if matches!(ba.shape, Shape::Sphere(_)) { (a, b) } else { (b, a) };
            let (bs, bx) = (&bodies[s], &bodies[x]);
            let q = bx.rot.conj().rotate(bs.pos - bx.pos);
            let c = q.max(-h).min(h);
            let (n_local, depth, cp) = if c == q {
                // centre inside the box: push out through the nearest face
                let pen = h - q.abs();
                let mut ax = V3::ZERO;
                let d = if pen.x < pen.y && pen.x < pen.z {
                    ax.x = q.x.signum();
                    pen.x
                } else if pen.y < pen.z {
                    ax.y = q.y.signum();
                    pen.y
                } else {
                    ax.z = q.z.signum();
                    pen.z
                };
                (ax, d + r, q)
            } else {
                let d = q - c;
                let l = d.len();
                if l >= r {
                    return;
                }
                (d / l, r - l, c)
            };
            let n = bx.rot.rotate(n_local); // from box towards sphere
            let p = bx.pos + bx.rot.rotate(cp);
            let n = if s == a { n } else { -n };
            out.push(Contact { a, b, p, n, depth, jn: 0.0, jt: (0.0, 0.0), bias: 0.0 });
        }
        (Shape::Box(_), Shape::Box(_)) => {
            box_in_box(bodies, a, b, out);
            let before = out.len();
            box_in_box(bodies, b, a, out);
            for c in &mut out[before..] {
                std::mem::swap(&mut c.a, &mut c.b);
                c.n = -c.n;
            }
        }
    }
}

fn bound_radius(b: &Body) -> f32 {
    match b.shape {
        Shape::Sphere(r) => r,
        Shape::Box(h) => h.len(),
    }
}

/// Run the simulation for `duration` seconds at `hz`; returns per-body (pos, rot) samples incl. t=0.
pub fn simulate(bodies: &mut Vec<Body>, gravity: V3, ground: Option<f32>, duration: f32, hz: f32) -> Vec<Vec<(V3, Quat)>> {
    let n_user = bodies.len();
    if let Some(gy) = ground {
        let mut g = Body::new(Shape::Box(v3(500.0, 1.0, 500.0)), 0.0, v3(0.0, gy - 1.0, 0.0), Quat::ID);
        g.fric = 0.8;
        g.rest = 0.3;
        bodies.push(g);
    }
    let dt = 1.0 / hz;
    let steps = (duration * hz).ceil() as usize;
    let mut rec: Vec<Vec<(V3, Quat)>> = (0..n_user).map(|i| vec![(bodies[i].pos, bodies[i].rot)]).collect();
    for _ in 0..steps {
        // 1) external forces
        for b in bodies.iter_mut().filter(|b| b.dynamic()) {
            b.v += gravity * dt;
            b.v = b.v * (1.0 - 0.01 * dt);
            b.w = b.w * (1.0 - 0.05 * dt);
        }
        // 2) contacts (broad phase: bounding spheres; ground box is always tested)
        let mut cs: Vec<Contact> = Vec::new();
        for i in 0..bodies.len() {
            for j in i + 1..bodies.len() {
                let (bi, bj) = (&bodies[i], &bodies[j]);
                if !bi.dynamic() && !bj.dynamic() {
                    continue;
                }
                let ground_pair = bi.inv_m == 0.0 && matches!(bi.shape, Shape::Box(h) if h.x > 100.0)
                    || bj.inv_m == 0.0 && matches!(bj.shape, Shape::Box(h) if h.x > 100.0);
                if !ground_pair && (bi.pos - bj.pos).len() > bound_radius(bi) + bound_radius(bj) {
                    continue;
                }
                let before = cs.len();
                collide(bodies, i, j, &mut cs);
                // wake sleepers hit by something moving
                if cs.len() > before {
                    let speed = |b: &Body| if b.asleep { 0.0 } else { b.v.len() + b.w.len() * 0.5 };
                    if speed(&bodies[i]).max(speed(&bodies[j])) > 0.5 {
                        for k in [i, j] {
                            if bodies[k].asleep {
                                bodies[k].asleep = false;
                                bodies[k].still = 0.0;
                            }
                        }
                    }
                }
            }
        }
        for c in &mut cs {
            let (ba, bb) = (&bodies[c.a], &bodies[c.b]);
            let vn = (ba.vel_at(c.p - ba.pos) - bb.vel_at(c.p - bb.pos)).dot(c.n);
            let e = ba.rest.max(bb.rest);
            let bounce = if vn < -1.0 { -e * vn } else { 0.0 };
            // ponytail: Baumgarte position fix (capped so deep impacts don't inject energy); split impulses if stacks jitter
            c.bias = bounce.max((0.1 / dt * (c.depth - 0.003).max(0.0)).min(0.8));
        }
        // 3) sequential impulses
        for _ in 0..16 {
            for c in &mut cs {
                let (ia, ib) = (c.a, c.b);
                let ra = c.p - bodies[ia].pos;
                let rb = c.p - bodies[ib].pos;
                let k_along = |dir: V3, bodies: &Vec<Body>| {
                    bodies[ia].im() + bodies[ib].im()
                        + dir.dot(bodies[ia].inv_i_world(ra.cross(dir)).cross(ra) + bodies[ib].inv_i_world(rb.cross(dir)).cross(rb))
                };
                let apply = |bodies: &mut Vec<Body>, j: V3| {
                    let (ma, mb) = (bodies[ia].im(), bodies[ib].im());
                    let wa = bodies[ia].inv_i_world(ra.cross(j));
                    let wb = bodies[ib].inv_i_world(rb.cross(j));
                    bodies[ia].v += j * ma;
                    bodies[ia].w += wa;
                    bodies[ib].v += -j * mb;
                    bodies[ib].w += -wb;
                };
                // normal
                let vrel = bodies[ia].vel_at(ra) - bodies[ib].vel_at(rb);
                let kn = k_along(c.n, bodies);
                if kn <= 0.0 {
                    continue;
                }
                let dj = (-vrel.dot(c.n) + c.bias) / kn;
                let old = c.jn;
                c.jn = (old + dj).max(0.0);
                apply(bodies, c.n * (c.jn - old));
                // friction (two tangents), Coulomb cone clamp
                let mu = (bodies[ia].fric * bodies[ib].fric).sqrt();
                let (t1, t2) = onb(c.n);
                for (k, t) in [t1, t2].into_iter().enumerate() {
                    let vrel = bodies[ia].vel_at(ra) - bodies[ib].vel_at(rb);
                    let kt = k_along(t, bodies);
                    let dj = -vrel.dot(t) / kt;
                    let acc = if k == 0 { &mut c.jt.0 } else { &mut c.jt.1 };
                    let old = *acc;
                    *acc = (old + dj).clamp(-mu * c.jn, mu * c.jn);
                    let d = *acc - old;
                    apply(bodies, t * d);
                }
            }
        }
        // 4) integrate + sleep
        for b in bodies.iter_mut().filter(|b| b.dynamic()) {
            b.pos += b.v * dt;
            let wq = Quat { w: 0.0, v: b.w };
            let dq = wq * b.rot;
            b.rot = Quat { w: b.rot.w + dq.w * 0.5 * dt, v: b.rot.v + dq.v * (0.5 * dt) }.norm();
            if b.v.len() < 0.06 && b.w.len() < 0.12 {
                b.still += dt;
                if b.still > 0.4 {
                    b.asleep = true;
                    b.v = V3::ZERO;
                    b.w = V3::ZERO;
                }
            } else {
                b.still = 0.0;
            }
        }
        for (i, r) in rec.iter_mut().enumerate() {
            r.push((bodies[i].pos, bodies[i].rot));
        }
    }
    bodies.truncate(n_user);
    rec
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn box_falls_and_rests_on_ground() {
        let mut bodies = vec![Body::new(Shape::Box(V3::splat(0.25)), 2.0, v3(0.0, 2.0, 0.0), Quat::euler_deg(v3(20.0, 10.0, 35.0)))];
        let rec = simulate(&mut bodies, v3(0.0, -9.81, 0.0), Some(0.0), 4.0, 240.0);
        let (p, _) = *rec[0].last().unwrap();
        assert!((p.y - 0.25).abs() < 0.02, "resting height {}", p.y);
        assert!(p.x.abs() < 2.0 && p.z.abs() < 2.0, "tumbled too far: {p:?}");
        // energy must never increase after the first impact (no solver energy injection)
        let e = |i: usize| {
            let v = (rec[0][i].0 - rec[0][i - 1].0) * 240.0;
            0.5 * v.dot(v) + 9.81 * rec[0][i].0.y
        };
        let before = e(130);
        assert!((150..rec[0].len()).all(|i| e(i) < before), "energy gain after impact");
    }
    #[test]
    fn sphere_stack_on_box() {
        let mut bodies = vec![
            Body::new(Shape::Box(v3(0.5, 0.25, 0.5)), 0.0, v3(0.0, 0.25, 0.0), Quat::ID),
            Body::new(Shape::Sphere(0.2), 1.0, v3(0.0, 1.5, 0.0), Quat::ID),
        ];
        let rec = simulate(&mut bodies, v3(0.0, -9.81, 0.0), Some(0.0), 3.0, 240.0);
        let (p, _) = *rec[1].last().unwrap();
        assert!((p.y - 0.7).abs() < 0.02, "sphere rests on box top, got {}", p.y);
    }
}
