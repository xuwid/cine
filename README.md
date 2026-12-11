# cine

**A tiny path-traced cinematic renderer for code and AI agents.** You describe a shot in one JSON file: models,
materials, lights, camera moves, rigid-body physics and animated humans. cine renders it to PNG frames and an MP4.
It runs on the CPU in a single 1.4 MB Rust binary with three crates and no GPU, and it works fine on a 2017 dual-core laptop.

| | |
|---|---|
| ![stove](docs/stove.jpg) | ![bhangra](docs/bhangra.jpg) |
| `scenes/stove_shot.json`: a Sculta model with Poly Haven textures, a fire light, and physics crates | `scenes/bhangra.json`: a parametric human with strand hair, doing a procedural bhangra |

## Why
Blender is huge and built for people clicking a mouse. cine is the opposite. The whole scene is plain JSON that a
script or an LLM agent can write, diff and change, and the renderer is small enough to read in an afternoon
(about 3.5k lines). Modelling comes from [Sculta](https://github.com/wrong-nebula/sculta), a headless
procedural modeller. Assets come from free CC0 libraries and are fetched on demand.

## Quick start
```bash
git clone <this repo> && cd cine
cargo build --release
cd scenes
../target/release/cine render bhangra.json --frame 100 --preview   # one quick frame, half res, 8 samples
../target/release/cine render bhangra.json                         # full shot -> renders/bhangra/*.png + bhangra.mp4
```
- You need Rust stable. `ffmpeg` is optional and only used to make the MP4. `curl` downloads assets.
- `.sculta` models need Sculta: set `CINE_SCULTA=/path/to/sculta`, or have `sculta` or `npx` on your PATH.

## CLI
```text
cine render <scene.json> [--frame N | --frames A..B] [--spp N] [--scale S] [--preview] [--out DIR] [--no-video]
cine info   <scene.json>                  # objects, triangles, physics end positions, frame range
cine fetch  hdri|texture <polyhaven-id> [--assets DIR]
```

## Scene format
Every key is optional. Positions are in metres, Y is up, and angles are in degrees. Colours are sRGB in 0–1.

```jsonc
{
  "assets": "assets",                      // download/cache folder, relative to the scene file
  "output": { "width": 960, "height": 540, "fps": 24, "start": 0, "end": 95, "spp": 48, "max_bounces": 6,
              "exposure": 0, "clamp": 10, "denoise": true, "bloom": 0.04, "vignette": 0.3, "grain": 0.015,
              "letterbox": 2.39, "fog": 0.03, "fog_color": [0.6,0.58,0.52], "fog_strength": 0.5 },
  "world": { "hdri": "polyhaven:farm_field", "strength": 1, "rotation": 200,   // or "color": [..] for a flat sky
             "sun": { "elevation": 14, "azimuth": 235, "color": [1,0.8,0.6], "intensity": 5, "angle": 0.6 } },
  "lights": [ { "position": [0,1,0], "radius": 0.05, "color": [1,0.6,0.3], "power": 40 } ],
  "materials": {
    "rust":  { "texture": "polyhaven:rusty_metal_02", "scale": 0.5, "metallic": 0.4, "tint": [0.6,0.55,0.5],
               "variation": { "color": [0.09,0.07,0.06], "amount": 0.35, "scale": 3, "roughness": 0.95 } },
    "glass": { "base_color": [0.95,0.93,0.9], "transmission": 1, "ior": 1.5, "roughness": 0 },
    "skin":  { "base_color": [0.68,0.5,0.39], "roughness": 0.46, "subsurface": 0.6, "subsurface_color": [1,0.4,0.25], "pores": 0.08 },
    "fire":  { "emission": [1,0.42,0.12], "emission_strength": 8 }
  },
  "objects": [
    { "name": "floor", "shape": "plane", "size": [20,20], "material": "rust" },
    { "name": "stove", "sculta": "models/stove.sculta", "materials": { "rusted_steel": "rust", "*": "rust" } },
    { "name": "prop",  "glb": "models/thing.glb", "nodes": ["lid"], "position": [1,0,0], "rotation": [0,30,0], "scale": [1,1,1],
      "animation": [ { "t": 0, "position": [1,0,0] }, { "t": 2, "position": [1,1,0], "ease": "in_out" } ] },
    { "name": "crate", "shape": "box", "size": [0.4,0.4,0.4], "position": [0,2,0],
      "body": { "mass": 8, "restitution": 0.15, "friction": 0.7, "velocity": [0,0,1], "spin": [1,0,0] } },
    { "name": "dancer", "human": { "height": 1.63, "ethnic": [0.2,0.3,0.5], "dance": "bhangra",
                                   "shape": { "head/head-round": 0.5, "cheek/l-cheek-volume-incr": 0.4 } } }
  ],
  "physics": { "gravity": [0,-9.81,0], "ground": 0, "hz": 240 },
  "camera": { "lens": 35, "fstop": 2.8, "focus": "stove", "shutter": 180, "handheld": 0.1, "sensor": 36,
              "keys": [ { "t": 0, "position": [2,1.2,3], "target": [0,0.6,0], "lens": 32, "ease": "in_out" },
                        { "t": 4, "position": [1,0.8,1.7], "target": [0,0.5,0], "lens": 40 } ] }
              // or "orbit": { "center": [0,0.5,0], "radius": [3,2], "height": [1.5,1], "angle": [0,90], "time": [0,4] }
}
```

- **Textures:** use `polyhaven:<id>` (optionally `@2k`), a single image path, or `{albedo, roughness, normal}` paths.
  Textures are mapped triplanar by default; set `"mapping": "uv"` to use mesh UVs.
- **Easing:** `linear`, `in`, `out`, `in_out` (the default), `hold`.
- **Focus:** an object name (rack focus that follows it), a distance in metres, or `"target"`. Per-key `focus` is also supported.
- **Physics:** only `box` and `sphere` bodies are dynamic, and the ground is an infinite plane. Add `"type": "static"` to make an object a collider.
- **Humans:**
  - Built from the [MakeHuman](https://github.com/makehumancommunity/makehuman) CC0 base mesh, skeleton and weights, all downloaded on first use.
  - Any of its roughly 1,600 targets can be used as a slider under `shape`.
  - Material slots: `skin hair beard sweater shirt pants shoes eye iris pupil`.
  - Hair, beard and brows are generated as about 25k tapered strands, skinned to the head.

## How it works
| module | what it does |
|---|---|
| `render.rs` | Unidirectional path tracer: next-event estimation with MIS (HDRI, sun, sphere lights), GGX plus Lambert, wrap-lighting subsurface approximation, dielectric glass, thin-lens depth of field, motion blur (8 time samples), shadow-terminator fix |
| `bvh.rs` | Binned SAH BVH per mesh, plus instancing with a world-space bounds test per object |
| `material.rs` | Triplanar PBR textures, procedural grime variation, skin mottling and pores |
| `scene.rs` | JSON to runtime scene; environment map importance sampling |
| `anim.rs` | Keyframe tracks (Catmull-Rom splines, quaternion slerp), camera rigs, handheld noise |
| `physics.rs` | Sequential-impulse rigid bodies with Coulomb friction and sleeping, baked to tracks |
| `human.rs` | MakeHuman loader, targets, linear-blend skinning, clothing shells, strand hair, procedural dances |
| `post.rs` | Edge-aware à-trous denoiser (albedo demodulated), ACES tone map, bloom, haze, grain, letterbox |
| `assets.rs` | Poly Haven and Sculta fetching and compiling, with caching |

Each frame is rendered in parallel with rayon. Animated humans are re-skinned and their BVH is rebuilt every frame.

## Performance
On a 2017 MacBook Pro (dual-core i7), a 960×540 frame at 32–48 spp takes 10–40 s.
Use `--preview` or `--scale 0.5 --spp 8` while you set up a shot.

## Contributing
Run `cargo test --release` before you open a PR (CI runs it on Linux and macOS).
Good first areas:
- more dances and poses (`human.rs`)
- a random-walk subsurface model
- cloth
- an MCP server so agents can drive cine directly
- GPU (wgpu) tracing

## Licence and credits
cine is licensed under GPL-3.0-or-later, matching Sculta. Assets are not bundled; they are downloaded from
[Poly Haven](https://polyhaven.com) and [MakeHuman](https://github.com/makehumancommunity/makehuman), both CC0.
