#!/usr/bin/env bash
# pack_zenodo_tarball.sh — scientific archive; omit portal/, _site/, .github/
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
REPO_NAME="grokking-clock"
REF=""
OUT=""
FROM_WORKDIR=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-workdir) FROM_WORKDIR=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,8p' "$0"
      return 0 2>/dev/null || exit 0
      ;;
    *)
      if [[ -z "$REF" && "$1" != --* ]]; then REF="$1"; shift
      else echo "Unknown arg: $1" >&2; return 2 2>/dev/null || exit 2; fi
      ;;
  esac
done

REF="${REF:-HEAD}"
OUT="${OUT:-$REPO_ROOT/${REPO_NAME}-${REF}.tar.gz}"
if [[ "$OUT" == *"-HEAD.tar.gz" ]]; then
  OUT="${OUT%-HEAD.tar.gz}-dryrun.tar.gz"
fi

verify_tarball() {
  local tarball="$1"
  local members hits
  members="$(tar -tzf "$tarball")"

  hits="$(printf '%s\n' "$members" | grep -E '(^|/)(portal|_site|\.github)(/|$)' || true)"
  if [[ -n "$hits" ]]; then
    echo "FAIL: website tree present in tarball (portal/_site/.github):" >&2
    printf '%s\n' "$hits" | head -40 >&2
    return 1
  fi

  hits="$(printf '%s\n' "$members" | awk -v RS='\n' '
    {
      n = split($0, a, "/")
      for (i = 1; i <= n; i++) {
        if (a[i] == ".git" || a[i] == ".omc" || a[i] == ".omx" ||
            a[i] == ".github" || a[i] == "__pycache__" || a[i] == ".pytest_cache" ||
            a[i] ~ /\.pyc$/) {
          print $0
          next
        }
      }
    }')"
  if [[ -n "$hits" ]]; then
    echo "FAIL: process/hidden paths present in tarball:" >&2
    printf '%s\n' "$hits" | head -40 >&2
    return 1
  fi
  echo "PASS: tarball omits portal/_site/.github"
}

pack_git_archive() {
  cd "$REPO_ROOT"
  git rev-parse --verify "$REF^{commit}" >/dev/null
  git archive --format=tar.gz --prefix="${REPO_NAME}/" -o "$OUT" "$REF"
  echo "Packed via git archive from $REF → $OUT"
}

pack_workdir() {
  local staging
  staging="$(mktemp -d)"
  rsync -a \
    --exclude='.git/' \
    --exclude='.omc/' \
    --exclude='.omx/' \
    --exclude='.github/' \
    --exclude='portal/' \
    --exclude='_site/' \
    --exclude='.pytest_cache/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='*.tar.gz' \
    --exclude='.env' \
    "$REPO_ROOT/" "$staging/${REPO_NAME}/"
  tar -czf "$OUT" -C "$staging" "$REPO_NAME"
  rm -rf "$staging"
  echo "Packed via workdir rsync+tar → $OUT"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  mkdir -p "$(dirname "$OUT")"
  if [[ "$FROM_WORKDIR" -eq 1 ]]; then
    pack_workdir
  else
    pack_git_archive
  fi
  verify_tarball "$OUT"
fi
