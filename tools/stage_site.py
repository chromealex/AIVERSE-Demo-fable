"""Stage the web player into site/: runtime files, the content archive split into integrity-checked
parts (GitHub file size limits, parallel download) and the page shell."""
import base64, hashlib, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD, SITE, WEB = ROOT / "build" / "web", ROOT / "site", ROOT / "web"
PART = 24 * 1024 * 1024

if SITE.exists():
    shutil.rmtree(SITE)
(SITE / "data").mkdir(parents=True)
RUNTIME = [n for n in ("index.js", "index.wasm", "index.worker.js") if (BUILD / n).exists()]
for name in RUNTIME:
    shutil.copy2(BUILD / name, SITE / name)
for f in WEB.iterdir():
    shutil.copy2(f, SITE / f.name)
blob = (BUILD / "index.data").read_bytes()
parts = []
for k, off in enumerate(range(0, len(blob), PART)):
    chunk = blob[off:off + PART]
    digest = hashlib.sha256(chunk).digest()
    name = f"data/content-{k:02d}-{digest.hex()[:12]}.bin"
    (SITE / name).write_bytes(chunk)
    parts.append({"path": name, "offset": off, "length": len(chunk),
                  "integrity": "sha256-" + base64.b64encode(digest).decode()})
(SITE / "startup.json").write_text(json.dumps({"size": len(blob), "parts": parts}, indent=1))
(SITE / ".nojekyll").write_text("")
total = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
# privacy: refuse to stage a runtime that embeds a local home path
for name in RUNTIME:
    if b"/Users/" in (SITE / name).read_bytes():
        raise SystemExit(f"{name} embeds a local path")
print(f"staged site/: {len(parts)} data parts, {total / 1e6:.1f} MB")
