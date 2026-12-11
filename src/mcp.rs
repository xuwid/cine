// MCP (Model Context Protocol) server on stdio: lets AI agents write scenes, render them, look at the
// frames, capture motion from video and find CC0 assets. JSON-RPC 2.0, one message per line.
// Everything human-readable goes to stderr; stdout carries only protocol messages.
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

const SCENE_GUIDE: &str = r#"cine scene = one JSON file. Units: metres, Y up, degrees, sRGB colours 0-1. All keys optional.
{
 "assets": "assets",                                   // cache dir for downloads (relative to the scene file)
 "output": {"width":960,"height":540,"fps":24,"start":0,"end":95,"spp":48,"exposure":0,"letterbox":2.39,
            "bloom":0.04,"vignette":0.3,"grain":0.015,"fog":0.03,"denoise":true,
            "volume":{"density":0.05,"anisotropy":0.6,"steps":8,"distance":16}},   // god rays: sunlight scattering in haze
 "world": {"hdri":"polyhaven:<id>","strength":1,"rotation":0,"sun":{"elevation":20,"azimuth":200,"intensity":5,"color":[1,0.85,0.7]}},
 "lights": [{"position":[0,1,0],"radius":0.05,"color":[1,0.6,0.3],"power":40}],
 "materials": {"name": {"base_color":[..],"metallic":0,"roughness":0.5,"texture":"polyhaven:<texture id>","scale":1,
               "transmission":1,"ior":1.5,"emission":[..],"emission_strength":5,
               "subsurface":0.6,"pores":0.08,"variation":{"color":[..],"amount":0.3,"scale":3}}},
 "objects": [
   {"name":"floor","shape":"plane|box|sphere","size":[20,20],"material":"name"},
   {"name":"prop","model":"polyhaven:<model id> | path.glb | path.gltf | path.obj","position":[0,0,0],"rotation":[0,30,0],"scale":[1,1,1],
    "materials":{"<material in file>":"<scene material>"},             // optional overrides; textures in the file are used by default
    "animation":[{"t":0,"position":[..]},{"t":2,"position":[..],"rotation":[..],"ease":"in_out|linear|in|out|hold"}]},
   {"name":"crate","shape":"box","size":[0.4,0.4,0.4],"position":[0,2,0],"body":{"mass":8,"restitution":0.2,"friction":0.7,"velocity":[..],"spin":[..]}},
   {"name":"actor","human":{"height":1.75,"ethnic":[african,asian,caucasian],"dance":"bhangra | mocap:<clip.pose.json>",
    "shape":{"head/head-round":0.5}},                                     // any MakeHuman target as a slider
    "materials":{"skin":"..","hair":"..","beard":"..","sweater":"..","shirt":"..","pants":"..","shoes":"..","eye":"..","iris":"..","pupil":".."}}
 ],
 "physics": {"gravity":[0,-9.81,0],"ground":0},
 "camera": {"lens":35,"fstop":2.8,"focus":"<object name>|<metres>|target","shutter":180,"handheld":0.1,
            "keys":[{"t":0,"position":[..],"target":[..],"lens":32,"ease":"in_out"},{"t":4,"position":[..],"target":[..]}],
            "orbit":{"center":[..],"radius":[3,2],"height":[1.5,1],"angle":[0,90],"time":[0,4]}}
}
Workflow tips: draft with render_frame scale 0.5 spp 8; check scene_info for object sizes (imported models keep their file units);
then render_video. Search assets with search_assets (hdris / textures / models)."#;

fn tools() -> Value {
    let s = |props: Value, req: &[&str]| json!({"type": "object", "properties": props, "required": req});
    json!([
        {"name": "scene_format", "description": "Reference for the cine scene JSON format. Read this before writing a scene.", "inputSchema": s(json!({}), &[])},
        {"name": "write_scene", "description": "Write (or overwrite) a scene JSON file. Returns the path and a load check (objects, triangles) or the error.",
         "inputSchema": s(json!({"path": {"type": "string"}, "scene": {"type": "object"}}), &["path", "scene"])},
        {"name": "scene_info", "description": "Load a scene and list objects (sizes, positions, physics), triangle counts and frame range.",
         "inputSchema": s(json!({"scene": {"type": "string", "description": "path to scene .json"}}), &["scene"])},
        {"name": "render_frame", "description": "Render one frame and return it as an image so you can look at it. Use scale 0.5 and spp 8 for quick drafts.",
         "inputSchema": s(json!({"scene": {"type": "string"}, "frame": {"type": "integer"}, "scale": {"type": "number"}, "spp": {"type": "integer"}}), &["scene"])},
        {"name": "render_video", "description": "Render the scene's whole frame range to PNG frames + MP4. Slow on CPU: seconds to minutes per frame.",
         "inputSchema": s(json!({"scene": {"type": "string"}, "scale": {"type": "number"}, "spp": {"type": "integer"}, "frames": {"type": "string", "description": "optional A..B"}}), &["scene"])},
        {"name": "mocap", "description": "Motion capture from a video of one person (computer vision: YOLO pose + 3D skeleton fit). Returns a .pose.json; animate a human with \"dance\": \"mocap:<that path>\".",
         "inputSchema": s(json!({"video": {"type": "string"}, "out": {"type": "string"}}), &["video"])},
        {"name": "search_assets", "description": "Search the Poly Haven CC0 library. kind: hdris | textures | models. Use results as \"polyhaven:<id>\".",
         "inputSchema": s(json!({"kind": {"type": "string", "enum": ["hdris", "textures", "models"]}, "query": {"type": "string"}}), &["kind", "query"])},
        {"name": "fetch_asset", "description": "Pre-download a Poly Haven asset into a scene's asset cache (scenes fetch on demand anyway).",
         "inputSchema": s(json!({"kind": {"type": "string", "enum": ["hdri", "texture", "model"]}, "id": {"type": "string"}, "assets": {"type": "string"}}), &["kind", "id"])}
    ])
}

fn b64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(data.len() * 4 / 3 + 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            o.push(if i <= c.len() { A[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    o
}

fn text(t: impl Into<String>) -> Value {
    json!([{"type": "text", "text": t.into()}])
}

fn render_dir(scene: &str) -> PathBuf {
    let p = Path::new(scene);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
    p.parent().unwrap_or(Path::new(".")).join("renders").join(stem)
}

fn call(name: &str, a: &Value) -> Result<Value, String> {
    let st = |k: &str| a[k].as_str().map(String::from).ok_or(format!("missing argument '{k}'"));
    match name {
        "scene_format" => Ok(text(SCENE_GUIDE)),
        "write_scene" => {
            let path = st("path")?;
            if let Some(d) = Path::new(&path).parent() {
                std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
            }
            std::fs::write(&path, serde_json::to_string_pretty(&a["scene"]).unwrap()).map_err(|e| e.to_string())?;
            Ok(text(match crate::info_text(&path) {
                Ok(i) => format!("wrote {path}\n{i}"),
                Err(e) => format!("wrote {path}, but it does not load yet: {e}"),
            }))
        }
        "scene_info" => crate::info_text(&st("scene")?).map(text),
        "render_frame" => {
            let scene = st("scene")?;
            let frame = a["frame"].as_i64().unwrap_or(0);
            let dir = render_dir(&scene).join("mcp_preview");
            let mut args = vec!["--frame".into(), frame.to_string(), "--out".into(), dir.display().to_string()];
            args.extend(["--scale".into(), a["scale"].as_f64().unwrap_or(0.5).to_string()]);
            args.extend(["--spp".into(), a["spp"].as_u64().unwrap_or(16).to_string()]);
            let t = std::time::Instant::now();
            let out = crate::cmd_render(&scene, &args)?;
            let png = out.join(format!("frame_{frame:04}.png"));
            let bytes = std::fs::read(&png).map_err(|e| e.to_string())?;
            Ok(json!([
                {"type": "image", "data": b64(&bytes), "mimeType": "image/png"},
                {"type": "text", "text": format!("{} ({:.1}s)", png.display(), t.elapsed().as_secs_f32())}
            ]))
        }
        "render_video" => {
            let scene = st("scene")?;
            let dir = render_dir(&scene);
            let mut args = vec!["--out".to_string(), dir.display().to_string()];
            if let Some(x) = a["scale"].as_f64() {
                args.extend(["--scale".into(), x.to_string()]);
            }
            if let Some(x) = a["spp"].as_u64() {
                args.extend(["--spp".into(), x.to_string()]);
            }
            if let Some(x) = a["frames"].as_str() {
                args.extend(["--frames".into(), x.to_string()]);
            }
            let out = crate::cmd_render(&scene, &args)?;
            let stem = Path::new(&scene).file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
            Ok(text(format!("frames in {}\nvideo: {}", out.display(), out.join(format!("{stem}.mp4")).display())))
        }
        "mocap" => {
            let video = st("video")?;
            let mut args = Vec::new();
            if let Some(o) = a["out"].as_str() {
                args.extend(["--out".to_string(), o.to_string()]);
            }
            let out = crate::cmd_mocap(&video, &args)?;
            Ok(text(format!("keypoints: {out}\nUse it in a scene: {{\"human\": {{\"dance\": \"mocap:{out}\"}}}}")))
        }
        "search_assets" => {
            let hits = crate::assets::search(&st("kind")?, &st("query")?)?;
            let n = hits.len();
            let lines: Vec<String> = hits.into_iter().take(40).map(|(id, name, cats)| format!("polyhaven:{id}  ({name}; {cats})")).collect();
            Ok(text(format!("{n} matches{}\n{}", if n > 40 { ", first 40" } else { "" }, lines.join("\n"))))
        }
        "fetch_asset" => {
            let cache = PathBuf::from(a["assets"].as_str().unwrap_or("assets"));
            let id = st("id")?;
            let p = match st("kind")?.as_str() {
                "hdri" => crate::assets::hdri(&id, &cache)?,
                "model" => crate::assets::model(&id, &cache)?,
                _ => crate::assets::texture_set(&id, &cache)?.0,
            };
            Ok(text(p.display().to_string()))
        }
        _ => Err(format!("unknown tool {name}")),
    }
}

fn respond(id: &Value, result: Result<Value, (i64, String)>) {
    let msg = match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err((code, m)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": m}}),
    };
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{msg}");
    let _ = out.flush();
}

pub fn serve() -> Result<(), String> {
    eprintln!("cine MCP server ready (stdio)");
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(&line) else {
            respond(&Value::Null, Err((-32700, "parse error".into())));
            continue;
        };
        let id = req["id"].clone();
        let method = req["method"].as_str().unwrap_or("");
        if id.is_null() {
            continue; // notification (e.g. notifications/initialized)
        }
        let res = match method {
            "initialize" => Ok(json!({
                "protocolVersion": req["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cine", "version": env!("CARGO_PKG_VERSION")},
                "instructions": "cine renders photoreal shots from JSON scenes. Call scene_format first, write a scene with write_scene, preview with render_frame, then render_video."
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": tools()})),
            "tools/call" => {
                let name = req["params"]["name"].as_str().unwrap_or("");
                let args = &req["params"]["arguments"];
                Ok(match call(name, args) {
                    Ok(content) => json!({"content": content}),
                    Err(e) => json!({"content": text(format!("error: {e}")), "isError": true}),
                })
            }
            m => Err((-32601, format!("method not found: {m}"))),
        };
        respond(&id, res);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_encodes() {
        assert_eq!(super::b64(b"hello world"), "aGVsbG8gd29ybGQ=");
        assert_eq!(super::b64(b"ab"), "YWI=");
    }
}
