#!/usr/bin/env bash
# Clone the training projects listed in data/train/projects.tsv at their pinned commits (shallow) into
# data/train_apps/<owner>__<repo>. Not in git. Safe to re-run: finished clones are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
DEST=data/train_apps
mkdir -p "$DEST"
fetch() {
  repo="$1"; commit="$2"; dir="$DEST/${repo//\//__}"
  [ -f "$dir/.done" ] && return 0
  rm -rf "$dir"; mkdir -p "$dir"
  ( cd "$dir" && git init -q && git remote add origin "https://github.com/$repo.git" \
    && GIT_TERMINAL_PROMPT=0 git fetch -q --depth 1 origin "$commit" && git checkout -q FETCH_HEAD && touch .done ) \
    2>/dev/null || { echo "FAILED $repo"; rm -rf "$dir"; }
}
export -f fetch; export DEST
grep -v '^#' data/train/projects.tsv | tail -n +2 | cut -f1,2 | xargs -P 6 -L 1 bash -c 'fetch "$0" "$1"'
echo "cloned: $(ls "$DEST" | wc -l)"
