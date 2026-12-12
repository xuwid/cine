# cine

**A tiny path-traced cinematic renderer for code and AI agents.** You describe a shot in one JSON file: models,
materials, lights, camera moves, rigid-body physics and animated humans. cine renders it to PNG frames and an MP4.
It runs on the CPU in a single Rust binary under 2 MB with three crates and no GPU, and it works fine on a 2017 dual-core laptop.

[![Video in, performance out: a real dancer (left) and a photo-scanned character re-performing it in cine (right)](docs/eric.gif)](docs/eric.mp4)
*Left: a stock video of a real dancer. Right: cine's markerless mocap retargeted onto a photo-scanned rigged character
(Eric by Renderpeople, CC-BY 4.0), path-traced with volumetric light. No AI video generation. Click for the full-quality video.*

| | |
|---|---|
| ![stove](docs/stove.jpg) | ![bhangra](docs/bhangra.jpg) |
| `scenes/stove_shot.json`: a Sculta model with Poly Haven textures, a fire light, and physics crates | `scenes/bhangra.json`: a parametric human with strand hair, doing a procedural bhangra |

## Why
Blender is huge and built for people clicking a mouse. cine is the opposite. The whole scene is plain JSON that a
script or an LLM agent can write, diff and change, and the renderer is small enough to read in an afternoon
(about 5k lines). Modelling comes from [Sculta](https://github.com/wrong-nebula/sculta), a headless
procedural modeller. Assets come from free CC0 libraries and are fetched on demand.

## Download
Prebuilt binaries for macOS (Apple Silicon and Intel), Linux (x86_64 and ARM) and Windows are on the
[releases page](https://github.com/xuwid/cine/releases/latest). Each archive includes the example scenes:
```bash
tar xzf cine-*.tar.gz && cd cine-*/scenes
../cine render bhangra.json --frame 100 --preview   # assets download on first run
```
On macOS, if the first run is blocked as "unidentified developer": `xattr -d com.apple.quarantine ../cine`.

## Quick start (from source)
```bash
git clone https://github.com/xuwid/cine && cd cine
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
cine fetch  hdri|texture|model <polyhaven-id> [--assets DIR]
cine mocap  <video.mp4> [--out clip.pose.json]   # computer-vision motion capture
cine mcp                                  # MCP server for AI agents (stdio)
```

## Bring your own models
`"model"` accepts **`.glb` / `.gltf` / `.obj`** files, or `polyhaven:<id>` for any of Poly Haven's 500+ photoscanned CC0 models.
- **glTF:** the full PBR material is imported:
  - maps: base colour, metallic-roughness, normal (with real tangents), emissive
  - alpha cutouts for leaves, fences and hair cards
  - transmission and emissive strength
  - embedded or external textures, data URIs, and the node hierarchy
- **OBJ + MTL:** `Kd/Ks/Ns/Ke/d`, `map_Kd`, `map_Bump`/`norm`, `map_Ke`, and the PBR keys `Pr`/`Pm`/`map_Pr`.
- **Overrides:** any material in the file can be replaced by name, for example `"materials": {"Wood": "my_wood"}`.
- **Other formats:** convert FBX, USD, or files from Sketchfab or Quixel to glTF with Blender or `assimp export in.fbx out.glb`.
- Textures are stored as 8-bit, so a 4K map costs 64 MB of RAM rather than 200 MB.

```jsonc
{ "name": "chest", "model": "polyhaven:metal_tool_chest", "position": [1, 0, -0.4], "rotation": [0, -20, 0] }
{ "name": "hero",  "model": "models/my_character.glb", "scale": [0.01, 0.01, 0.01] }   // cm -> m
```
See `scenes/import_showcase.json` for a full example.

## Try a Poly Haven lighting setup

Copy one line into the top-level `world` of a scene. Each one fetches the
listed CC0 HDRI on first use and reuses the cache on subsequent renders.
These use the 1K HDR versions so you can try them before selecting a larger size.

| Setup | Scene JSON (`world` value) | What to expect |
| --- | --- | --- |
| [Small photo studio](https://polyhaven.com/a/studio_small_01) | `{"hdri":"polyhaven:studio_small_01@1k","strength":1,"rotation":0}` | Defined reflections for checking a glossy product material. |
| [Cobblestone street at night](https://polyhaven.com/a/cobblestone_street_night) | `{"hdri":"polyhaven:cobblestone_street_night@1k","strength":1,"rotation":0}` | Directional street lights against a dark environment. |
| [Snowy forest path](https://polyhaven.com/a/snowy_forest_path_01) | `{"hdri":"polyhaven:snowy_forest_path_01@1k","strength":1,"rotation":0}` | Soft natural light for an outdoor scene. |

Rotate the environment with `rotation` in degrees and adjust the lighting with
`strength`. An HDRI is lighting and background, not scene geometry. To see the
HDRI on its own, omit the optional `world.sun` from the scene.

## Volumetric light (god rays)
`"output": {"volume": {"density": 0.05, "anisotropy": 0.6, "steps": 8, "distance": 16}}` fills the set with haze that
scatters sunlight. It uses single scattering with a Henyey–Greenstein phase function: each camera ray is marched in
jittered steps, with one shadow ray toward the sun per step. Light through windows and gaps in foliage then forms visible
shafts. Each step costs one shadow ray per sample, so 8 steps add roughly 30% to render time.

## Face and hand animation
Every human, whether it uses a procedural dance or mocap, gets a secondary-animation layer driven by the MakeHuman face and finger bones:
- **Eyes:** blinks every 2–5 s, and eye darts that hold a gaze and then snap to the next one.
- **Mouth:** a resting smile that lifts the cheeks and the lip corners, plus "hoy!" shouts where the jaw opens.
- **Fingers:** a relaxed curl. When a wrist rises above the shoulder, the hand changes to the bhangra index-finger point.

`CINE_EXPR="blink=1,jaw=1,smile=1,point=1,curl=1"` forces any of these, which helps when checking a rig or framing a close-up.

## Motion capture from video
```bash
cine mocap dance.mp4 --out clips/dance.pose.json   # needs Python with: pip install ultralytics opencv-python
```
With `pip install rtmlib onnxruntime` it also tracks toes, heels, face and all fingers (RTMW whole-body, 133 points),
which adds foot turn, wrist rotation and per-finger curl.
Then use it in a scene: `"human": {"dance": "mocap:clips/dance.pose.json"}`.

1. **Track:** YOLO pose finds the performer's 17 body keypoints in each frame and follows the same person across frames.
   A One-Euro filter removes jitter without adding lag.
2. **Fit in 3D:** Levenberg–Marquardt fits the MakeHuman skeleton to the keypoints. It uses:
   - reprojection error and temporal smoothness
   - knee and elbow hinges that bend one way only
   - twist limits on the limbs and an upright-torso prior
   - the performer's limb proportions, measured from the whole clip, so length mismatches aren't misread as depth
3. **Clean up:** smoothing adapts to speed (held poses are steadied, fast hits stay sharp), feet are kept level, and
   planted feet are pinned to the floor by re-solving the legs (IK), so they neither slide nor float. Jumps are detected
   from the ground line.

On a known animation (`cine mocap-check clip.json --truth bhangra`), the joint error is 7–11 cm with the full body in view
and about 3 px of reprojection error. Fitting runs at about 100 frames/s. Keypoint tracking is about 1 frame/s on an old dual-core CPU.
Limits: one performer, a mostly static camera, and the person's facing direction is relative to the camera.

### On any rigged character
Give a skinned glTF model a `dance` and cine retargets the motion onto its own skeleton:
```json
{"name": "eric", "model": "models/eric/scene.gltf", "scale": [0.01, 0.01, 0.01], "dance": "mocap:clips/hiphop.pose.json"}
```
Bones are matched by name (Unreal, Mixamo and 3ds Max Biped naming all work). Each limb is aimed where the performer's limb
points, the character keeps its own bone lengths, root travel is scaled to its leg length, and the feet are planted on the floor.
Fingers, eyes, eyelids and the jaw are mapped too (so the character blinks and its hands follow the video), and twist bones
share the forearm and shin turn so the skin doesn't pinch.
Photo-scanned people such as Renderpeople's free rigged samples on Sketchfab look far more real than a generated human.

## Use from AI agents (MCP)
`cine mcp` speaks the Model Context Protocol over stdio. Agents get these tools:
`scene_format`, `write_scene`, `scene_info`, `render_frame` (returns the image so the agent can see it),
`render_video`, `mocap`, `search_assets` and `fetch_asset`.
```bash
claude mcp add cine -- /path/to/cine/target/release/cine mcp          # Claude Code
```
For Claude Desktop or other clients, add a server with `"command": "/path/to/cine"` and `"args": ["mcp"]`.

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
| `mocap.rs` | video keypoints → 3D skeleton fit (LM), proportion retargeting, foot locking, jumps |
| `mesh.rs` | glTF 2.0 / OBJ+MTL import with full PBR textures and tangents; primitives |
| `mcp.rs` | MCP server for agents |
| `post.rs` | Edge-aware à-trous denoiser (albedo demodulated), ACES tone map, bloom, haze, grain, letterbox |
| `assets.rs` | Poly Haven and Sculta fetching and compiling, with caching |

Each frame is rendered in parallel with rayon. Animated humans are re-skinned and their BVH is rebuilt every frame.

## Performance
On a 2017 MacBook Pro (dual-core i7), a 960×540 frame at 32–48 spp takes 10–40 s.
Use `--preview` or `--scale 0.5 --spp 8` while you set up a shot.

## Contributing
Run `cargo test --release` before you open a PR (CI runs it on Linux and macOS).
Good first areas:
- skinned glTF characters with their own animations (Mixamo-style rigs)
- motion capture with multiple people or a moving camera
- deformation motion blur for skinned meshes
- a random-walk subsurface model
- cloth
- GPU (wgpu) tracing

## Licence and credits
cine is licensed under GPL-3.0-or-later, matching Sculta. Assets are not bundled; they are downloaded from
[Poly Haven](https://polyhaven.com) and [MakeHuman](https://github.com/makehumancommunity/makehuman), both CC0.

The hip-hop render uses "Eric Rigged 001 - Rigged 3D Business Man"
(https://sketchfab.com/3d-models/eric-rigged-001-rigged-3d-business-man-a46bc9f67aaa415bb4f3241eef900e7f) by
Renderpeople (https://sketchfab.com/renderpeople), licensed under CC-BY-4.0. The model is not included in this repository.
The motion source is a free stock clip from Mixkit (Mixkit Free License).
