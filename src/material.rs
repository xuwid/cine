// PBR materials, image textures, triplanar projection and procedural wear/grime.
use crate::math::*;
use std::sync::Arc;

pub struct Tex {
    pub w: usize,
    pub h: usize,
    pub px: Vec<V3>,      // float pixels (HDR images)
    pub p8: Vec<[u8; 4]>, // 8-bit RGBA pixels (everything else; 3x less memory than floats)
    pub srgb: bool,
}

fn srgb_to_lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn lut() -> &'static [f32; 256] {
    static L: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    L.get_or_init(|| std::array::from_fn(|i| srgb_to_lin(i as f32 / 255.0)))
}

impl Tex {
    /// srgb=true for color maps; false for data maps (roughness, normal, hdr).
    pub fn load(path: &str, srgb: bool) -> Result<Tex, String> {
        let img = image::open(path).map_err(|e| format!("{path}: {e}"))?;
        Ok(Tex::from_image(img, srgb))
    }
    pub fn from_bytes(bytes: &[u8], srgb: bool) -> Result<Tex, String> {
        let img = image::load_from_memory(bytes).map_err(|e| format!("embedded image: {e}"))?;
        Ok(Tex::from_image(img, srgb))
    }
    fn from_image(img: image::DynamicImage, srgb: bool) -> Tex {
        let (w, h) = (img.width() as usize, img.height() as usize);
        if matches!(img, image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_)) {
            let px = img.into_rgb32f().pixels().map(|p| v3(p[0], p[1], p[2])).collect();
            return Tex { w, h, px, p8: Vec::new(), srgb: false };
        }
        let p8 = img.into_rgba8().pixels().map(|p| p.0).collect();
        Tex { w, h, px: Vec::new(), p8, srgb }
    }
    fn idx(&self, x: i64, y: i64) -> usize {
        y.rem_euclid(self.h as i64) as usize * self.w + x.rem_euclid(self.w as i64) as usize
    }
    pub fn fetch(&self, x: i64, y: i64) -> V3 {
        let i = self.idx(x, y);
        if self.p8.is_empty() {
            return self.px[i];
        }
        let c = self.p8[i];
        if self.srgb {
            let l = lut();
            v3(l[c[0] as usize], l[c[1] as usize], l[c[2] as usize])
        } else {
            v3(c[0] as f32, c[1] as f32, c[2] as f32) * (1.0 / 255.0)
        }
    }
    /// Bilinear, wrapping. (u,v) in texture tiles; v=0 is the image top.
    pub fn sample(&self, u: f32, v: f32) -> V3 {
        let x = u * self.w as f32 - 0.5;
        let y = v * self.h as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let a = self.fetch(x0, y0).lerp(self.fetch(x0 + 1, y0), fx);
        let b = self.fetch(x0, y0 + 1).lerp(self.fetch(x0 + 1, y0 + 1), fx);
        a.lerp(b, fy)
    }
    /// Nearest-texel alpha (1 for images without alpha).
    pub fn alpha(&self, u: f32, v: f32) -> f32 {
        if self.p8.is_empty() {
            return 1.0;
        }
        self.p8[self.idx((u * self.w as f32) as i64, (v * self.h as f32) as i64)][3] as f32 / 255.0
    }
}

#[derive(Clone)]
pub struct Variation {
    pub color: V3,
    pub amount: f32, // 0..1 coverage
    pub scale: f32,  // noise frequency (1/m)
    pub rough: f32,  // roughness inside the variation
    pub metallic: f32,
}

#[derive(Clone)]
pub struct Material {
    pub name: String,
    pub base: V3,
    pub metallic: f32,
    pub rough: f32,
    pub transmission: f32,
    pub ior: f32,
    pub emission: V3,
    pub albedo: Option<Arc<Tex>>,
    pub rough_tex: Option<Arc<Tex>>,
    pub normal_tex: Option<Arc<Tex>>,
    pub tex_scale: f32, // metres per texture tile
    pub triplanar: bool,
    pub normal_strength: f32,
    pub tint: V3, // multiplies the albedo texture
    pub var: Option<Variation>,
    pub sss: f32,       // subsurface-like softness (0 = plain diffuse)
    pub sss_color: V3,  // per-channel scatter reach (skin: red travels furthest)
    pub pores: f32,     // micro-bump strength, specular only
    pub mr_tex: Option<Arc<Tex>>,       // glTF metallic-roughness map: G = roughness, B = metallic (scales the factors)
    pub emissive_tex: Option<Arc<Tex>>, // multiplies `emission`
    pub alpha_cutoff: f32,              // >0: albedo alpha below this is a hole (foliage, fences, hair cards)
}

impl Default for Material {
    fn default() -> Self {
        Material {
            name: "default".into(),
            base: V3::splat(0.6),
            metallic: 0.0,
            rough: 0.6,
            transmission: 0.0,
            ior: 1.5,
            emission: V3::ZERO,
            albedo: None,
            rough_tex: None,
            normal_tex: None,
            tex_scale: 1.0,
            triplanar: true,
            normal_strength: 1.0,
            tint: V3::ONE,
            var: None,
            sss: 0.0,
            sss_color: v3(1.0, 0.35, 0.2),
            pores: 0.0,
            mr_tex: None,
            emissive_tex: None,
            alpha_cutoff: 0.0,
        }
    }
}

pub struct Surface {
    pub base: V3,
    pub metallic: f32,
    pub rough: f32,
    pub transmission: f32,
    pub ior: f32,
    pub emission: V3,
    pub n: V3, // shading normal in the SAME space as the input normal
    pub n_spec: V3, // normal for the specular lobe (adds pores)
    pub sss: V3,
}

impl Material {
    /// p, n: object-space hit point and (interpolated) normal. uv: mesh uv.
    pub fn eval(&self, p: V3, n: V3, uv: [f32; 2], tan: Option<(V3, f32)>) -> Surface {
        let mut base = self.base;
        let mut rough = self.rough;
        let mut metallic = self.metallic;
        let mut sn = n;
        let has_tex = self.albedo.is_some() || self.rough_tex.is_some() || self.normal_tex.is_some() || self.mr_tex.is_some();
        let mut emission = self.emission;
        if has_tex {
            let s = 1.0 / self.tex_scale.max(1e-4);
            // sample(tex) -> value, either triplanar-blended or via mesh uv
            let w = {
                let a = n.abs();
                let a = v3(a.x.powi(4), a.y.powi(4), a.z.powi(4));
                a / (a.x + a.y + a.z).max(1e-6)
            };
            let planes = [(p.z * s, -p.y * s), (p.x * s, -p.z * s), (p.x * s, -p.y * s)];
            let sample = |t: &Tex| -> V3 {
                if self.triplanar {
                    t.sample(planes[0].0, planes[0].1) * w.x + t.sample(planes[1].0, planes[1].1) * w.y + t.sample(planes[2].0, planes[2].1) * w.z
                } else {
                    t.sample(uv[0] * s, uv[1] * s)
                }
            };
            if let Some(t) = &self.albedo {
                base = sample(t) * self.tint;
            }
            if let Some(t) = &self.rough_tex {
                rough = sample(t).x;
            }
            if let Some(t) = &self.mr_tex {
                let c = sample(t);
                rough *= c.y;
                metallic *= c.z;
            }
            if let Some(t) = &self.emissive_tex {
                emission = emission * sample(t);
            }
            if let Some(t) = &self.normal_tex {
                // tangent-space normals (OpenGL convention) -> world offsets per projection plane
                let tn = |t: &Tex, u: f32, v: f32| {
                    let c = t.sample(u, v) * 2.0 - V3::ONE;
                    (c.x * self.normal_strength, c.y * self.normal_strength)
                };
                if self.triplanar {
                    let (ax, ay) = tn(t, planes[0].0, planes[0].1);
                    let (bx, by) = tn(t, planes[1].0, planes[1].1);
                    let (cx, cy) = (tn(t, planes[2].0, planes[2].1).0, tn(t, planes[2].0, planes[2].1).1);
                    let off = v3(0.0, ay, ax) * w.x + v3(bx, 0.0, by) * w.y + v3(cx, cy, 0.0) * w.z;
                    sn = (n + off - n * off.dot(n)).norm();
                } else {
                    let (tx, ty) = tn(t, uv[0] * s, uv[1] * s);
                    // real tangent frame from the mesh when available (imported models), else arbitrary
                    let (t1, t2) = match tan {
                        Some((t, w)) if t.len() > 1e-6 => {
                            let t = (t - n * t.dot(n)).norm();
                            (t, n.cross(t) * w)
                        }
                        _ => onb(n),
                    };
                    sn = (n + t1 * tx + t2 * ty).norm();
                }
            }
        }
        if let Some(v) = &self.var {
            // two-octave fbm blotches: rust/grime/dust patches
            let k = fbm(p * v.scale, 4);
            let m = ((k - (1.0 - v.amount)) * 6.0).clamp(0.0, 1.0);
            base = base.lerp(v.color * (0.75 + 0.5 * fbm(p * v.scale * 7.0 + V3::splat(9.1), 2)), m);
            rough = rough + (v.rough - rough) * m;
            metallic = metallic + (v.metallic - metallic) * m;
        }
        if self.sss > 0.0 {
            // skin mottling: fine blotches of redness and darker freckle-scale spots
            let r = fbm(p * 180.0, 3);
            let f = noise3(p * 900.0 + V3::splat(1.3));
            base = base * v3(1.0 + 0.10 * r, 1.0 - 0.04 * r, 1.0 - 0.06 * r) * (1.0 - 0.06 * f.max(0.0));
        }
        let mut n_spec = sn;
        if self.pores > 0.0 {
            // pores: gradient of high-frequency noise, two scales (~0.4 mm and ~1.5 mm)
            let e = 2e-4;
            let h = |q: V3| noise3(q * 2600.0) + 0.6 * noise3(q * 700.0 + V3::splat(3.7));
            let h0 = h(p);
            let g = v3(h(p + v3(e, 0.0, 0.0)) - h0, h(p + v3(0.0, e, 0.0)) - h0, h(p + v3(0.0, 0.0, e)) - h0) / e;
            let g = g - sn * g.dot(sn);
            n_spec = (sn - g * (self.pores * 4e-4)).norm();
        }
        Surface {
            n_spec,
            sss: self.sss_color * self.sss,
            base,
            metallic: metallic.clamp(0.0, 1.0),
            rough: rough.clamp(0.02, 1.0),
            transmission: self.transmission,
            ior: self.ior,
            emission,
            n: sn,
        }
    }
}
