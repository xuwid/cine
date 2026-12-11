// Post: edge-avoiding a-trous denoiser (albedo-demodulated), filmic tone mapping, bloom,
// vignette, film grain, letterbox. Produces 8-bit sRGB.
use crate::math::*;
use crate::render::Frame;
use crate::scene::Output;

pub fn denoise(fr: &Frame) -> Vec<V3> {
    let (w, h) = (fr.w, fr.h);
    let env = |i: usize| fr.depth[i] >= 1e30;
    // demodulate albedo so texture detail survives filtering
    let mut cur: Vec<V3> = (0..w * h).map(|i| if env(i) { fr.color[i] } else { v3(fr.color[i].x / fr.albedo[i].x, fr.color[i].y / fr.albedo[i].y, fr.color[i].z / fr.albedo[i].z) }).collect();
    let kern = [1.0 / 16.0, 0.25, 0.375, 0.25, 1.0 / 16.0];
    for it in 0..5 {
        let step = 1i32 << it;
        let src = cur.clone();
        let sigma_l = 0.6 / (1.0 + it as f32 * 0.5);
        cur = (0..w * h)
            .map(|i| {
                if env(i) {
                    return src[i];
                }
                let (x, y) = ((i % w) as i32, (i / w) as i32);
                let (np, zp, lp) = (fr.normal[i], fr.depth[i], src[i].lum());
                let (mut sum, mut ws) = (V3::ZERO, 0.0);
                for dy in -2..=2i32 {
                    for dx in -2..=2i32 {
                        let (qx, qy) = (x + dx * step, y + dy * step);
                        if qx < 0 || qy < 0 || qx >= w as i32 || qy >= h as i32 {
                            continue;
                        }
                        let j = qy as usize * w + qx as usize;
                        if env(j) {
                            continue;
                        }
                        let wn = fr.normal[j].dot(np).max(0.0).powi(32);
                        let wz = (-(fr.depth[j] - zp).abs() / (0.03 * zp * step as f32 + 1e-3)).exp();
                        let lq = src[j].lum();
                        let wl = (-(lp - lq).abs() / (sigma_l * (lp + lq) * 0.5 + 0.03)).exp();
                        let wk = kern[(dx + 2) as usize] * kern[(dy + 2) as usize] * wn * wz * wl;
                        sum += src[j] * wk;
                        ws += wk;
                    }
                }
                if ws > 0.0 { sum / ws } else { src[i] }
            })
            .collect();
    }
    (0..w * h).map(|i| if env(i) { cur[i] } else { cur[i] * fr.albedo[i] }).collect()
}

fn aces(c: V3) -> V3 {
    // Stephen Hill's fit of the ACES RRT+ODT (sRGB primaries)
    let i = v3(0.59719 * c.x + 0.35458 * c.y + 0.04823 * c.z, 0.07600 * c.x + 0.90834 * c.y + 0.01566 * c.z, 0.02840 * c.x + 0.13383 * c.y + 0.83777 * c.z);
    let f = |v: f32| (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
    let r = v3(f(i.x), f(i.y), f(i.z));
    v3(1.60475 * r.x - 0.53108 * r.y - 0.07367 * r.z, -0.10208 * r.x + 1.10813 * r.y - 0.00605 * r.z, -0.00327 * r.x - 0.07276 * r.y + 1.07602 * r.z)
}

fn to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

fn blur(src: &[V3], w: usize, h: usize, r: i32) -> Vec<V3> {
    // separable box blur, run 3x ~= gaussian
    let mut a = src.to_vec();
    for _ in 0..3 {
        let mut b = vec![V3::ZERO; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut s = V3::ZERO;
                let mut n = 0.0;
                for d in -r..=r {
                    let xx = x as i32 + d;
                    if xx >= 0 && xx < w as i32 {
                        s += a[y * w + xx as usize];
                        n += 1.0;
                    }
                }
                b[y * w + x] = s / n;
            }
        }
        for y in 0..h {
            for x in 0..w {
                let mut s = V3::ZERO;
                let mut n = 0.0;
                for d in -r..=r {
                    let yy = y as i32 + d;
                    if yy >= 0 && yy < h as i32 {
                        s += b[yy as usize * w + x];
                        n += 1.0;
                    }
                }
                a[y * w + x] = s / n;
            }
        }
    }
    a
}

/// HDR -> display RGB8 with the cinematic finishing stack.
pub fn finish(hdr: &[V3], depth: &[f32], w: usize, h: usize, o: &Output, frame: i32) -> Vec<u8> {
    let ex = 2f32.powf(o.exposure);
    let mut img: Vec<V3> = hdr
        .iter()
        .zip(depth)
        .map(|(c, z)| {
            if o.fog <= 0.0 {
                return *c * ex;
            }
            // aerial perspective / dusty-air haze: exponential fog by first-hit distance
            let d = if *z >= 1e30 { 8.0 } else { z.min(60.0) }; // HDRI backdrop treated as ~8 m away
            let t = (-o.fog * d).exp();
            (*c * t + o.fog_color * (1.0 - t)) * ex
        })
        .collect();
    if o.bloom > 0.0 {
        // bloom at quarter resolution from the bright part of the image
        let (bw, bh) = ((w / 4).max(1), (h / 4).max(1));
        let mut small = vec![V3::ZERO; bw * bh];
        for y in 0..bh {
            for x in 0..bw {
                let c = img[(y * 4).min(h - 1) * w + (x * 4).min(w - 1)];
                let excess = (c.lum() - 1.0).max(0.0);
                small[y * bw + x] = c * (excess / (c.lum() + 1e-4)).min(1.0);
            }
        }
        let bl = blur(&blur(&small, bw, bh, (bw / 80).max(2) as i32), bw, bh, (bw / 30).max(3) as i32);
        for y in 0..h {
            for x in 0..w {
                // bilinear upsample
                let (fx, fy) = ((x as f32 / 4.0 - 0.5).max(0.0), (y as f32 / 4.0 - 0.5).max(0.0));
                let (x0, y0) = ((fx as usize).min(bw - 1), (fy as usize).min(bh - 1));
                let (x1, y1) = ((x0 + 1).min(bw - 1), (y0 + 1).min(bh - 1));
                let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
                let c = bl[y0 * bw + x0].lerp(bl[y0 * bw + x1], tx).lerp(bl[y1 * bw + x0].lerp(bl[y1 * bw + x1], tx), ty);
                img[y * w + x] += c * o.bloom * 8.0;
            }
        }
    }
    let mut rng = Rng::new(0xC0FFEE ^ frame as u64);
    let bar = if o.letterbox > 0.0 { ((h as f32 - w as f32 / o.letterbox) * 0.5).max(0.0) as usize } else { 0 };
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            if y < bar || y >= h - bar {
                out.extend_from_slice(&[0, 0, 0]);
                continue;
            }
            let mut c = img[y * w + x];
            if o.vignette > 0.0 {
                let (u, v) = (x as f32 / w as f32 - 0.5, (y as f32 / h as f32 - 0.5) * h as f32 / w as f32);
                c = c * (1.0 - o.vignette * (u * u + v * v) * 2.5).max(0.0);
            }
            let m = match o.look.as_str() {
                "linear" => c,
                _ => aces(c),
            };
            let g = if o.grain > 0.0 { (rng.f() + rng.f() - 1.0) * o.grain } else { 0.0 };
            for ch in [m.x, m.y, m.z] {
                out.push(((to_srgb(ch) + g) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}
