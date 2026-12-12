# Scene JSON reference

A scene is a JSON object. All top-level keys can be omitted. The loader reads
plain JSON, so remove comments and trailing commas. Paths are absolute or
relative to the scene file, not the current working directory. Positions and
distances are in metres, Y is up, angles are in degrees, and keyframe times
are in seconds. Three-component values are written `[x, y, z]` (a number
can stand for three equal components); two-component values likewise accept
one number for both components.

## Minimal working shot

```json
{
  "output": { "width": 64, "height": 36, "spp": 4 },
  "world": { "sun": {} },
  "materials": { "red": { "base_color": [0.8, 0.15, 0.1] } },
  "objects": [
    { "shape": "plane" },
    { "name": "ball", "shape": "sphere", "position": [0, 0.5, 0], "material": "red" }
  ],
  "camera": { "position": [2, 1.6, 4], "target": [0, 0.5, 0], "focus": "ball" }
}
```

Save it as `shot.json` and run `cine info shot.json` to inspect it, or
`cine render shot.json --frame 0 --no-video` to make one PNG. This scene uses
only built-in geometry and does not fetch assets.

## Top level

| Key | Default | Meaning |
| --- | --- | --- |
| `assets` | `"assets"` | Cache directory for downloaded or converted assets. |
| `output` | Defaults below | Frame range, rendering and image settings. |
| `world` | Built-in sky, no sun | Environment and optional directional sun. |
| `lights` | `[]` | Array of spherical lights. |
| `materials` | `{}` | Named material definitions; built-in material is available without a name. |
| `objects` | `[]` | Array of geometry, transforms, animation and optional physics bodies. |
| `physics` | Defaults below | Simulation settings, used only if any object has a body. |
| `camera` | Defaults below | Camera path and optics. |

## Output

| Key | Default | Meaning |
| --- | --- | --- |
| `width`, `height` | `960`, `540` | Pixel dimensions. |
| `fps` | `24` | Frames per second. |
| `start`, `end` | `0`, `0` | Inclusive frame range. |
| `spp`, `max_bounces` | `64`, `6` | Samples per pixel and maximum ray bounces. |
| `clamp` | `20` | Bright-sample clamp. |
| `exposure` | `0` | Exposure offset. |
| `look` | `"filmic"` | Use `"linear"` to skip the default filmic tone map. |
| `letterbox` | `0` | Target aspect ratio for bars; zero disables them. |
| `denoise` | `true` | Enable denoising. |
| `bloom`, `vignette`, `grain` | `0.03`, `0.2`, `0.012` | Post-processing strengths; zero disables an effect. |
| `fog` | `0` | Distance fog density. |
| `fog_color`, `fog_strength` | `[0.55, 0.52, 0.48]`, `1` | Fog colour (sRGB) and multiplier. |
| `volume` | Absent (disabled) | Volumetric sunlight. An object enables it, with `density: 0.03`, `anisotropy: 0.6`, `steps: 8`, `distance: 40`. |

## World and lights

`world.hdri` is an optional local HDR image or a `polyhaven:<id>` asset.
`world.color` defaults to `[0.55, 0.62, 0.75]` and sets the built-in
sky colour in the absence of an HDRI. `world.strength` defaults to `1`;
`world.rotation` defaults to `0` and rotates the HDRI.

An optional `world.sun` object enables the sun. Set `direction` to a
vector towards the sun or omit it to use `elevation` (default `35`) and
`azimuth` (default `30`). Its `color`, `intensity` and angular diameter
`angle` default to `[1, 0.95, 0.88]`, `3` and `0.53`.

Each entry in `lights` accepts `position` (default `[0, 0, 0]`),
`radius` (`0.05`), `color` (`[1, 0.85, 0.65]`) and `power` (`60`).

## Materials

Each key under `materials` is the name used to reference its material.

| Key | Default | Meaning |
| --- | --- | --- |
| `base_color` | `[0.7, 0.7, 0.7]` | Base colour (sRGB). |
| `metallic`, `roughness` | `0`, `0.5` | Metallic and roughness controls. |
| `transmission`, `ior` | `0`, `1.5` | Transmission and index of refraction. |
| `emission`, `emission_strength` | `[0, 0, 0]`, `1` | Emitted colour (sRGB) and multiplier. |
| `texture` | Absent | Local albedo path, `polyhaven:<id>`, or object of local paths keyed by `albedo`, `roughness`, `normal`. |
| `mapping`, `scale` | `"triplanar"`, `1` | Use `"uv"` for UV mapping; scale changes texture repeat. |
| `tint`, `normal_strength` | `[1, 1, 1]`, `1` | Texture colour multiplier and normal-map strength. |
| `subsurface`, `subsurface_color`, `pores` | `0`, `[1, 0.35, 0.2]`, `0` | Subsurface scattering and pore controls. |
| `variation` | Absent | Optional object with `color: [0.35, 0.18, 0.08]`, `amount: 0.4`, `scale: 2`, `roughness: 0.9`, `metallic: 0`. |

## Objects, models and motion

Each object accepts the following keys. Geometry is chosen in this order:
`human`, `sculta`, `model` (or `glb`), then the built-in `shape`.

| Key | Default | Meaning |
| --- | --- | --- |
| `name` | `"object0"`, `"object1"`, … | Object name, e.g. for camera focus. |
| `shape`, `size`, `radius` | `"box"`, see below, `0.5` | Box size defaults to `[1, 1, 1]`; plane takes X/Z size and defaults to `[10, 10]`; sphere takes radius. |
| `model`, `glb`, `sculta` | Absent | Model path (`.glb`, `.gltf`, `.obj`) or `polyhaven:<id>`; `glb` is a legacy alias for `model`, and `sculta` takes a local Sculta file. |
| `nodes` | `[]` | Optional list of model node names to load. |
| `position`, `rotation`, `scale` | `[0, 0, 0]`, `[0, 0, 0]`, `[1, 1, 1]` | Base transform. Rotation takes Euler angles. |
| `material`, `materials` | Absent | Scene material name and optional map of imported material names to scene names. Use `"*"` as the wildcard override. |
| `animation`, `smooth` | Absent, `true` | Keyframe array. `smooth` selects spline interpolation for object positions. |
| `body` | Absent | An object here enables a collider and participates in physics. |
| `human` | Absent | Procedural human settings below. |
| `dance`, `base` | Absent, `"assets/makehuman"` | For a skinned glTF model, retarget a procedural dance or `mocap:<path>`. `base` is the source human asset directory. |

Animation entries can specify `t` (default `0`), `ease` (default
`"in_out"`), and any combination of `position`, `rotation` and `scale`.
Keep keys in chronological order. Channels without keys keep the base
transform. The ease applies to the segment starting at that key:
`"linear"`, `"in"` (or `"ease_in"`), `"out"` (or `"ease_out"`),
`"in_out"`, or `"hold"` (or `"step"`).

For a procedural `human`, the keys are `base` (`"assets/makehuman"`),
`height` (`1.75`), `ethnic` (`[0.33, 0.33, 0.34]`), `shape` (empty
map of morph names to weights) and `dance` (empty string). Set `dance`
to a procedural name such as `"bhangra"`, or use e.g.
`"mocap:clips/dance.pose.json"` to load a pose recording. There is no
separate top-level `mocap` key.

## Physics

Top-level `physics` keys are `gravity` (default `[0, -9.81, 0]`),
`ground` (height, default `0`; `false` disables the ground), and
`hz` (`240`).

| Object `body` key | Default | Meaning |
| --- | --- | --- |
| `type` | `"dynamic"` | Use `"static"` for a fixed collider. |
| `shape` | `"auto"` | Auto selects a sphere for sphere primitives and a bounding box otherwise. Override with `"sphere"` or `"box"`. |
| `mass` | `1` | Dynamic mass; static bodies are treated as zero mass. |
| `restitution`, `friction` | `0.25`, `0.6` | Bounce and friction. |
| `velocity`, `spin` | `[0, 0, 0]`, `[0, 0, 0]` | Initial linear and angular velocities. |

## Camera

| Key | Default | Meaning |
| --- | --- | --- |
| `position`, `target` | `[0, 1.6, 5]`, `[0, 0, 0]` | Fixed view, used if its channels have no keyframes. |
| `lens`, `sensor` | `35`, `36` | Focal length and sensor width (mm). |
| `fstop`, `shutter`, `roll` | `4`, `180`, `0` | Aperture, shutter angle and camera roll. |
| `focus` | `"target"` | Focus on target, an object name, or a numeric distance. |
| `handheld`, `handheld_freq` | `0`, `0.7` | Handheld motion amount and frequency. |
| `keys` | Absent | Camera keyframes can set `t`, `ease`, `position`, `target`, `lens`, `fstop`, `roll`, `focus`. A top-level numeric focus or object name overrides the focus track. |
| `orbit` | Absent | Alternative to camera position/target keyframes, described below. |

An orbit uses `center` (default `[0, 0, 0]`), `radius` (`[4, 4]`),
`height` (`[1.5, 1.5]`), `angle` (`[0, 90]`), `time` (first
and last frame times in seconds), `ease` (`"in_out"`) and `target`
(default: centre raised by half the starting orbit height). The pairs
specify start and end values. Camera lens, f-stop, roll and focus tracks
are still available with an orbit.
