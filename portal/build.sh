#!/usr/bin/env bash
# Next.js static export (basePath /grokking-clock) → _site, then INDEX/summaries into data/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORTAL="$ROOT/portal"
SITE="$ROOT/_site"
INDEX="$ROOT/papers/FIGURE-INDEX.json"
SCHEMA="$ROOT/papers/FIGURE-INDEX.schema.json"

python3 - "$INDEX" "$SCHEMA" <<'PY'
import json, sys
from pathlib import Path
index_path, schema_path = map(Path, sys.argv[1:3])
index = json.loads(index_path.read_text(encoding="utf-8"))
schema = json.loads(schema_path.read_text(encoding="utf-8"))
try:
    import jsonschema
    jsonschema.validate(instance=index, schema=schema)
except ImportError:
    assert index["paper_id"] == "B"
    assert index["pipeline"].startswith("figs/")
print("INDEX ok")
PY

cd "$PORTAL"
if [[ ! -d node_modules ]]; then
  if [[ -f package-lock.json ]]; then npm ci; else npm install; fi
fi
npm run build

rm -rf "$SITE"
mkdir -p "$SITE/data/figs"
cp -a "$PORTAL/out/." "$SITE/"
cp "$INDEX" "$SITE/data/FIGURE-INDEX.json"
cp "$INDEX" "$SITE/data/figures.json"
cp -a "$ROOT/papers/figs/summaries" "$SITE/data/figs/summaries"
if [[ -d "$ROOT/papers/figs/previews" ]]; then
  cp -a "$ROOT/papers/figs/previews" "$SITE/data/figs/previews"
fi
echo "export ok basePath=/grokking-clock → $SITE"
