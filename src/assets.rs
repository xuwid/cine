// Asset resolution: Poly Haven (CC0) textures/HDRIs fetched on demand, Sculta scripts compiled to .glb.
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn curl(url: &str, out: &Path) -> Result<(), String> {
    let ok = Command::new("curl")
        .args(["-fsSL", "--retry", "2", "-A", "cine-renderer/0.1", "-o"])
        .arg(out)
        .arg(url)
        .status()
        .map_err(|e| format!("curl: {e}"))?
        .success();
    if ok { Ok(()) } else { Err(format!("download failed: {url}")) }
}

fn files_json(id: &str) -> Result<serde_json::Value, String> {
    let out = Command::new("curl")
        .args(["-fsSL", "-A", "cine-renderer/0.1", &format!("https://api.polyhaven.com/files/{id}")])
        .output()
        .map_err(|e| format!("curl: {e}"))?;
    if !out.status.success() {
        return Err(format!("Poly Haven asset '{id}' not found"));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())
}

/// "polyhaven:<id>[@1k|2k|4k]" -> (id, res)
fn parse(spec: &str) -> (String, String) {
    let s = spec.trim_start_matches("polyhaven:");
    match s.split_once('@') {
        Some((id, r)) => (id.to_string(), r.to_string()),
        None => (s.to_string(), "1k".to_string()),
    }
}

/// Poly Haven 3D model (photoscanned, CC0) as glTF + textures. Returns the .gltf path.
pub fn model(spec: &str, cache: &Path) -> Result<PathBuf, String> {
    let (id, res) = parse(spec);
    let dir = cache.join(format!("{id}_{res}"));
    let gltf = dir.join(format!("{id}.gltf"));
    if !gltf.exists() {
        let j = files_json(&id)?;
        let g = &j["gltf"][&res]["gltf"];
        let url = g["url"].as_str().ok_or(format!("Poly Haven '{id}' has no {res} glTF model"))?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        eprintln!("  fetching model {id} ({res})");
        for (rel, f) in g["include"].as_object().into_iter().flatten() {
            let out = dir.join(rel);
            if rel.contains("..") {
                return Err(format!("refusing path {rel}"));
            }
            std::fs::create_dir_all(out.parent().unwrap()).map_err(|e| e.to_string())?;
            curl(f["url"].as_str().unwrap_or(""), &out)?;
        }
        curl(url, &gltf)?;
    }
    Ok(gltf)
}

pub fn hdri(spec: &str, cache: &Path) -> Result<PathBuf, String> {
    let (id, res) = parse(spec);
    let out = cache.join(format!("{id}_{res}.hdr"));
    if !out.exists() {
        std::fs::create_dir_all(cache).map_err(|e| e.to_string())?;
        let j = files_json(&id)?;
        let url = j["hdri"][&res]["hdr"]["url"].as_str().ok_or(format!("no {res} hdr for {id}"))?;
        eprintln!("  fetching HDRI {id} ({res})");
        curl(url, &out)?;
    }
    Ok(out)
}

/// Returns (albedo, roughness, normal) paths for a Poly Haven texture set.
pub fn texture_set(spec: &str, cache: &Path) -> Result<(PathBuf, Option<PathBuf>, Option<PathBuf>), String> {
    let (id, res) = parse(spec);
    let dir = cache.join(format!("{id}_{res}"));
    let want = [("diff", vec!["Diffuse", "diff"]), ("rough", vec!["Rough", "rough"]), ("nor_gl", vec!["nor_gl", "Normal"])];
    if !dir.join("diff.jpg").exists() {
        let j = files_json(&id)?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        eprintln!("  fetching texture {id} ({res})");
        for (file, keys) in &want {
            for k in keys {
                if let Some(url) = j[*k][&res]["jpg"]["url"].as_str() {
                    curl(url, &dir.join(format!("{file}.jpg")))?;
                    break;
                }
            }
        }
    }
    let opt = |f: &str| {
        let p = dir.join(f);
        p.exists().then_some(p)
    };
    Ok((dir.join("diff.jpg"), opt("rough.jpg"), opt("nor_gl.jpg")))
}

/// Compile a Sculta script to .glb (cached until the script changes).
pub fn sculta(script: &Path, cache: &Path) -> Result<PathBuf, String> {
    let stem = script.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    std::fs::create_dir_all(cache).map_err(|e| e.to_string())?;
    let out = cache.join(format!("{stem}.glb"));
    let newer = |a: &Path, b: &Path| -> bool {
        let m = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        match (m(a), m(b)) {
            (Some(x), Some(y)) => x > y,
            _ => true,
        }
    };
    if out.exists() && !newer(script, &out) {
        return Ok(out);
    }
    eprintln!("  sculta: compiling {}", script.display());
    let args = ["eval", "--scene", "--no-strict", "--out"];
    let try_run = |cmd: &str, pre: &[&str]| {
        Command::new(cmd).args(pre).args(args).arg(&out).arg(script).output().ok().filter(|o| o.status.success())
    };
    let custom = std::env::var("CINE_SCULTA").ok();
    let res = custom
        .as_deref()
        .and_then(|c| try_run(c, &[]))
        .or_else(|| try_run("sculta", &[]))
        .or_else(|| try_run("npx", &["-y", "sculta-3d"]));
    match res {
        Some(_) => Ok(out),
        None => Err(format!("could not run sculta on {} (set CINE_SCULTA to the sculta binary)", script.display())),
    }
}

/// Search Poly Haven (kind: hdris | textures | models) by id/name/tag substring. Returns (id, name, categories).
pub fn search(kind: &str, query: &str) -> Result<Vec<(String, String, String)>, String> {
    let out = Command::new("curl")
        .args(["-fsSL", "-A", "cine-renderer/0.1", &format!("https://api.polyhaven.com/assets?t={kind}")])
        .output()
        .map_err(|e| format!("curl: {e}"))?;
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    let q = query.to_lowercase();
    let mut hits: Vec<(String, String, String)> = j
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(id, a)| {
            let name = a["name"].as_str().unwrap_or("").to_string();
            let cats: Vec<&str> = a["categories"].as_array().into_iter().flatten().filter_map(|c| c.as_str()).collect();
            let tags: Vec<&str> = a["tags"].as_array().into_iter().flatten().filter_map(|c| c.as_str()).collect();
            let hay = format!("{id} {name} {} {}", cats.join(" "), tags.join(" ")).to_lowercase();
            (q.is_empty() || q.split_whitespace().all(|w| hay.contains(w))).then(|| (id.clone(), name, cats.join(", ")))
        })
        .collect();
    hits.sort();
    Ok(hits)
}
