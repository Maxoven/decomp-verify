#!/usr/bin/env bash
# Clone the four benchmark monoliths at the exact commits used here.
# The forks are the ones named in the ASE 2024 study's replication scripts (README of scripts.zip).
set -euo pipefail

DEST="$(cd "$(dirname "$0")/.." && pwd)/data/apps"
mkdir -p "$DEST"

fetch() {  # name repo sha
  local name="$1" repo="$2" sha="$3"
  if [ ! -d "$DEST/$name/.git" ]; then
    git clone --quiet "https://github.com/SarahBornais/$repo" "$DEST/$name"
  fi
  git -C "$DEST/$name" checkout --quiet "$sha"
  echo "$name @ $(git -C "$DEST/$name" rev-parse --short HEAD)"
}

fetch jpetstore        jpetstore-6        4a07a02a5375a62cdffa86e1b86d9f524834cf5b
fetch spring-petclinic spring-petclinic   1079767adc4576db0804c6d615c209c3d1cf351f
fetch partsunlimited   PartsUnlimitedMRP  0697446433275008ebd7c003877cca62fc559c8f
fetch demo             demo               7fdc2b0a68ca14c66bfa995f836dd17d70c5a5f4
