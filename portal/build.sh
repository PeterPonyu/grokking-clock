#!/usr/bin/env bash
# Next.js static export (basePath /grokking-clock), copied into _site/.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d node_modules ]]; then npm ci; fi
npm run build
rm -rf ../_site
cp -a out ../_site
: > ../_site/.nojekyll
echo "built _site/"
