#!/usr/bin/env bash
# Regenerate the scene and relink the AIVERSE web player with it. Usage: tools/build_web.sh [--textures]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source tools/env.sh
# engine patches (body-cam walk motion); skipped when already applied
for patch in patches/*.patch; do
  if git -C engine apply --check "../$patch" 2>/dev/null; then git -C engine apply "../$patch"; fi
done
python3 generator/build_scene.py "$@"
if [ ! -f build/web/build.ninja ]; then
  emcmake cmake -S engine -B build/web -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DAIVERSE_BUILD_EDITOR=OFF -DAIVERSE_BUILD_STUDIO_HTML5=OFF -DAIVERSE_BUILD_TOOLS=OFF \
    -DAIVERSE_BUILD_TESTS=OFF -DAIVERSE_BUILD_HEADLESS=OFF -DAIVERSE_BUILD_SERVER=OFF -DAIVERSE_BUILD_CLIENT=OFF \
    -DAIVERSE_BUILD_RENDERBENCH=ON -DAIVERSE_ENABLE_PHYSICS=ON -DAIVERSE_CONTENT_DIR="$ROOT/content"
fi
rm -f build/web/index.html          # content is preloaded at link time: force the relink
ninja -C build/web aiverse_renderbench
python3 tools/stage_site.py
