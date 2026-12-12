# DERELICT · golden hour

A first-person **body-cam walk** through a squatted, graffiti-covered derelict concrete building at golden
hour, rendered in real time in the browser with the [AIVERSE engine](https://github.com/chromealex/AIVERSE):
dynamic global illumination, HDR, volumetric sun shafts, screen-space reflections in rain puddles and a
PRISMA post chain tuned to look like a chest-mounted camera.

**Play it:** https://chromealex.github.io/AIVERSE-Demo-fable/

![The hall at golden hour](docs/hall.jpg)
![The camp](docs/camp.jpg)

Controls: click to look around · WASD walk · Shift run · Space jump · F fly · Esc release the mouse.
Page switches: `?quality=0|1|2` (low / medium / high), `?steady` (no body-cam motion),
`?view=x,y,z,yawDeg,pitchDeg` (start somewhere else), `?auto` (skip the intro).

## Clean room

Everything in the scene is generated from scratch by the code in this repository, no third-party assets:

| Part | Where |
|---|---|
| Building: walls with window bays and a collapsed breach, partitions, rooms, columns with flared capitals, roof holes, steel-frame windows with broken panes, boarded windows | `generator/building.py` |
| Procedural PBR textures (albedo / normal / ORM): concrete, worn floor, two-tone peeling plaster with brick under it, tiles, rusty steel, wood, fabrics, cardboard, spray-paint graffiti atlas, stain/soot/mold decals, litter, weeds | `generator/textures.py`, `generator/materials.py` |
| Squat props: saggy mattresses, crumpled blankets, sleeping bags, tent, fire barrel with embers, shopping cart, pallets, chairs, cable-spool table, trash bags, cans, bottles, candles, rubble, cables, light fixtures, radiators | `generator/props.py` |
| Scene assembly, graffiti and stain placement, puddles, candle lights, the AIVERSE recipe | `generator/build_scene.py` |
| glTF writer | `generator/gltfkit.py` |
| Body-cam motion (chest-cam look lag, gait bob, stride sway and roll, footfall jolts, landing compression, breathing, hand tremor, strafe lean) | `patches/engine-bodycam.patch` (adds `apps/renderbench/WalkBodyCam.h` to the engine's walk host) |
| Page: loader, cross-origin isolation service worker, body-cam HUD | `web/` |

## Rendering features used (AIVERSE)

- Dynamic GI: LUMA probe lattice (1 m spacing over the whole floor), sun and sky indirect light.
- Physically based sky with clouds, low golden sun with 4096 shadow maps.
- Volumetric light: dusty air, forward-scattering sun shafts through the window bays.
- Static point-light grid with baked cube shadows for candles and the smouldering fire barrel.
- Interior volume: occluded sky ambient inside the building.
- PRISMA HDR chain: GTAO, SSR, auto exposure with dark adaptation, bloom, halation, lens dirt,
  motion blur, temporal resolve, colour grade, barrel lens distortion with chromatic fringe,
  vignette, sharpening, film grain, SMAA.

## Build

Requirements: Python 3 with numpy, scipy and Pillow; CMake; the Emscripten SDK 6.0.13 (the version the engine's
CI uses) in `.deps/emsdk`; ninja.

```bash
git clone --recursive https://github.com/chromealex/AIVERSE-Demo-fable.git
cd AIVERSE-Demo-fable
python3 generator/textures.py          # procedural textures -> content/textures
tools/build_web.sh                     # scene -> content/, engine web build, stage -> site/
python3 tools/serve.py site 8765       # http://127.0.0.1:8765
```

`tools/build_web.sh` applies the engine patch, regenerates the scene, links the AIVERSE web player with the
content preloaded and stages `site/` (runtime, content split into integrity-checked parts, page).
