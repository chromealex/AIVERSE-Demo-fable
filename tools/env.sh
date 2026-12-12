# Source me: puts the local Emscripten SDK and ninja on PATH.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export EMSDK="$ROOT/.deps/emsdk"
export EM_CONFIG="$EMSDK/.emscripten"
NODE_DIR="$(ls -d "$EMSDK"/node/*/bin | head -1)"
export PATH="$EMSDK:$EMSDK/upstream/emscripten:$NODE_DIR:$HOME/Library/Python/3.10/bin:$PATH"
