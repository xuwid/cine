// cine: a tiny path-traced cinematic renderer for Sculta scenes, built for AI agents.
mod anim;
mod assets;
mod bvh;
mod material;
mod math;
mod mesh;
mod human;
mod mcp;
mod mocap;
mod rig;
mod physics;
mod post;
mod render;
mod scene;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const USAGE: &str = "cine 0.1 - path-traced cinematic renderer for Sculta / glTF scenes

USAGE:
  cine render <scene.json> [--out DIR] [--frame N | --frames A..B] [--spp N] [--scale S] [--preview] [--no-video]
  cine info   <scene.json>
  cine fetch  hdri|texture|model <polyhaven-id[@1k|2k|4k]> [--assets DIR]
  cine mocap  <video> [--out clip.json] [--model yolo11s-pose.pt] [--python PY]
              video -> body keypoints; use in a scene as \"human\": {\"dance\": \"mocap:clip.json\"}
  cine mocap-check <clip.json> [--base DIR] [--truth bhangra]   fit report (+ error vs a known dance)
  cine mcp    run as an MCP server on stdio (for AI agents)

  --preview   quick look: 1/2 resolution, 8 spp, at most 2 bounces
  --scale S   resolution multiplier (e.g. 0.5)
Frames are written as PNG to DIR (default: renders/<scene>); multi-frame renders are joined into
DIR/<scene>.mp4 when ffmpeg is installed.";

fn arg_val<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let res = match args.first().map(|s| s.as_str()) {
        Some("render") if args.len() >= 2 => cmd_render(&args[1], &args[2..]).map(|_| ()),
        Some("info") if args.len() >= 2 => info_text(&args[1]).map(|t| print!("{t}")),
        Some("mcp") => mcp::serve(),
        Some("mocap") if args.len() >= 2 => cmd_mocap(&args[1], &args[2..]).map(|p| println!("{p}")),
        Some("mocap-check") if args.len() >= 2 => cmd_mocap_check(&args[1], &args[2..]),
        Some("fetch") if args.len() >= 3 => {
            let cache = PathBuf::from(arg_val(&args, "--assets").unwrap_or("assets"));
            match args[1].as_str() {
                "hdri" => assets::hdri(&args[2], &cache).map(|p| println!("{}", p.display())),
                "model" => assets::model(&args[2], &cache).map(|p| println!("{}", p.display())),
                _ => assets::texture_set(&args[2], &cache).map(|(a, _, _)| println!("{}", a.parent().unwrap().display())),
            }
        }
        _ => {
            println!("{USAGE}");
            return;
        }
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

pub fn info_text(path: &str) -> Result<String, String> {
    use std::fmt::Write;
    let mut out = String::new();
    let sc = scene::load(path)?;
    let tris: usize = sc.meshes.iter().map(|m| m.0.tri.len()).sum();
    let _ = writeln!(out, "objects: {}  meshes: {}  triangles: {}  materials: {}", sc.objects.len(), sc.meshes.len(), tris, sc.materials.len());
    for o in &sc.objects {
        let x = o.anim.at(0.0);
        let t_end = sc.out.end as f32 / sc.out.fps;
        let e = o.anim.at(t_end).point(o.center);
        let _ = writeln!(out, "  {:<16} mesh {:>2}  tris {:>7}  at ({:.2},{:.2},{:.2})  centre@end ({:.2},{:.2},{:.2}){}", o.name, o.mesh, sc.meshes[o.mesh].0.tri.len(), x.m[0][3], x.m[1][3], x.m[2][3], e.x, e.y, e.z, if o.anim.baked.is_some() { "  [physics]" } else { "" });
    }
    let _ = writeln!(out, "frames {}..{} @ {} fps, {}x{}, {} spp", sc.out.start, sc.out.end, sc.out.fps, sc.out.width, sc.out.height, sc.out.spp);
    Ok(out)
}

// Apply the quick-look defaults without overriding explicit sampling/scale options.
fn render_settings(args: &[String], scene_spp: u32, scene_bounces: u32) -> (f32, u32, u32) {
    let preview = args.iter().any(|a| a == "--preview");
    let scale = arg_val(args, "--scale").and_then(|s| s.parse().ok()).unwrap_or(if preview { 0.5 } else { 1.0 });
    let spp = arg_val(args, "--spp").and_then(|s| s.parse().ok()).unwrap_or(if preview { 8 } else { scene_spp });
    let bounces = if preview { scene_bounces.min(2) } else { scene_bounces };
    (scale, spp, bounces)
}

#[cfg(test)]
mod render_settings_tests {
    use super::render_settings;

    #[test]
    fn keeps_scene_quality_without_preview() {
        assert_eq!(render_settings(&[], 48, 6), (1.0, 48, 6));
    }

    #[test]
    fn preview_limits_bounces_without_raising_a_lower_limit() {
        let args = ["--preview".to_string()];
        assert_eq!(render_settings(&args, 48, 6), (0.5, 8, 2));
        assert_eq!(render_settings(&args, 48, 1), (0.5, 8, 1));
    }

    #[test]
    fn preview_respects_explicit_sampling_and_scale() {
        let args = ["--preview", "--spp", "4", "--scale", "0.75"].map(str::to_string);
        assert_eq!(render_settings(&args, 48, 6), (0.75, 4, 2));
    }
}

pub fn cmd_render(path: &str, args: &[String]) -> Result<PathBuf, String> {
    let t_load = Instant::now();
    let mut sc = scene::load(path)?;
    let stem = Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("scene").to_string();
    let out_dir = PathBuf::from(arg_val(args, "--out").map(String::from).unwrap_or(format!("renders/{stem}")));
    std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let (scale, spp, max_bounces) = render_settings(args, sc.out.spp, sc.out.max_bounces);
    sc.out.max_bounces = max_bounces;
    let (mut a, mut b) = (sc.out.start, sc.out.end.max(sc.out.start));
    if let Some(f) = arg_val(args, "--frame").and_then(|s| s.parse().ok()) {
        a = f;
        b = f;
    }
    if let Some((x, y)) = arg_val(args, "--frames").and_then(|s| s.split_once("..")) {
        a = x.parse().map_err(|_| "bad --frames")?;
        b = y.parse().map_err(|_| "bad --frames")?;
    }
    let (w, h) = (((sc.out.width as f32 * scale) as usize).max(16), ((sc.out.height as f32 * scale) as usize).max(16));
    let tris: usize = sc.meshes.iter().map(|m| m.0.tri.len()).sum();
    eprintln!("loaded {} objects / {} triangles in {:.1}s; rendering frames {a}..{b} at {w}x{h}, {spp} spp", sc.objects.len(), tris, t_load.elapsed().as_secs_f32());
    for fno in a..=b {
        let t0 = Instant::now();
        let tc = (fno as f32 + 0.5 * sc.camera.shutter_deg / 360.0) / sc.out.fps; // mid-shutter
        for (mid, hu) in &sc.humans {
            // ponytail: deformation sampled once per frame (rigid motion blur only); per-subframe skinning if fast limbs look too crisp
            let m = hu.pose(tc);
            let b = bvh::Bvh::build(&m);
            sc.meshes[*mid] = (m, b);
        }
        let fr = render::render_frame(&sc, fno, spp, w, h);
        let hdr = if sc.out.denoise { post::denoise(&fr) } else { fr.color.clone() };
        let rgb = post::finish(&hdr, &fr.depth, w, h, &sc.out, fno);
        let file = out_dir.join(format!("frame_{fno:04}.png"));
        image::save_buffer(&file, &rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8).map_err(|e| e.to_string())?;
        eprintln!("  frame {fno} -> {} ({:.1}s)", file.display(), t0.elapsed().as_secs_f32());
    }
    if b > a && !args.iter().any(|x| x == "--no-video") {
        let mp4 = out_dir.join(format!("{stem}.mp4"));
        let ok = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-framerate"])
            .arg(sc.out.fps.to_string())
            .args(["-start_number", &a.to_string(), "-i"])
            .arg(out_dir.join("frame_%04d.png"))
            .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16"])
            .arg(&mp4)
            .stdout(std::io::stderr())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            eprintln!("video -> {}", mp4.display());
        } else {
            eprintln!("(ffmpeg not available or failed; frames kept as PNG)");
        }
    }
    Ok(out_dir)
}

const MOCAP_PY: &str = include_str!("../tools/mocap.py");

/// Run the keypoint extractor (Python + Ultralytics YOLO pose) on a video. Returns the JSON path.
pub fn cmd_mocap(video: &str, args: &[String]) -> Result<String, String> {
    let out = arg_val(args, "--out").map(String::from).unwrap_or_else(|| format!("{}.pose.json", Path::new(video).with_extension("").display()));
    // own directory, so nothing else can shadow a module next to the script (user site-packages stay visible)
    let dir = std::env::temp_dir().join(format!("cine_mocap_{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let script = dir.join("cine_mocap.py");
    std::fs::write(&script, MOCAP_PY).map_err(|e| e.to_string())?;
    let py = arg_val(args, "--python").map(String::from).or_else(|| std::env::var("CINE_PYTHON").ok()).unwrap_or("python3".into());
    let mut cmd = Command::new(&py);
    cmd.arg(&script).arg(video).arg(&out);
    if let Some(m) = arg_val(args, "--model") {
        cmd.args(["--model", m]);
    }
    cmd.stdout(std::io::stderr()); // keep stdout clean (MCP speaks JSON-RPC on it)
    let ok = cmd.status().map_err(|e| format!("{py}: {e} (set --python or CINE_PYTHON to a Python with ultralytics)"))?.success();
    if ok { Ok(out) } else { Err("keypoint extraction failed".into()) }
}

fn cmd_mocap_check(kp: &str, args: &[String]) -> Result<(), String> {
    let base = PathBuf::from(arg_val(args, "--base").unwrap_or("assets/makehuman"));
    let h = human::Human::build(&base, [0.2, 0.3, 0.5], 1.63, arg_val(args, "--truth").unwrap_or(""), &[])?;
    let t0 = Instant::now();
    let (m, rep) = mocap::fit(&h, kp)?;
    println!("frames {}  tracked {}  reprojection RMS {:.1} px  fit time {:.1}s", rep.frames, rep.tracked, rep.rms_px, t0.elapsed().as_secs_f32());
    if arg_val(args, "--truth") == Some("bhangra") {
        let e = mocap::mpjpe_vs(&h, &m, &|t| h.bhangra(t))?;
        println!("joint position error vs ground truth (MPJPE, yaw-aligned): {e:.1} cm");
    }
    Ok(())
}
