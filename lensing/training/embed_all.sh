#!/usr/bin/env bash
# Embed ONE CNN checkpoint over the whole battery in a single job.
# Embedding is 4-19 s per split, so 13 splits fit comfortably in one allocation --
# far cheaper than 13 separate queue entries.
#   usage: embed_all.sh <tag> <ckpt> <out_root> [band]
# `band` must match the band the checkpoint was TRAINED on (default none).
set -euo pipefail
TAG="$1"; CKPT="$2"; OUT="$3"; BAND="${4:-none}"; BSIG="${5:-8.0}"; LAYER="${6:-emb}"; BSIGLO="${7:-0.0}"
cd "$(dirname "$0")"

run () {  # run <subdir> <extra args...>
  local sub="$1"; shift
  mkdir -p "$OUT/$sub"
  python embed_cnn.py --ckpt "$CKPT" --out "$OUT/$sub/emb.npy" --band "$BAND" --band-sigma "$BSIG" --band-sigma-lo "$BSIGLO" --layer "$LAYER" "$@"
}

run "${TAG}_train" --split train --noise-seed 0
run "${TAG}_test"  --split test

for spec in "none 0.0" "smooth 1.0" "smooth 0.5" "sharpen 1.0" "sharpen 0.5" \
            "nl 0.05" "nl 0.02" "phase 0.3" "phase 0.1" "sys 0.15" "sys 0.05"; do
  set -- $spec
  kind="$1"; st="$2"
  tag_st="$(echo "$st" | tr -d '.' | sed 's/0*$//')"; [ -z "$tag_st" ] && tag_st=0
  run "${TAG}pert_${kind}_str${tag_st}_s777" --split pert --pert-kind "$kind" \
      --pert-strength "$st" --real-offset 232 --n-real 24 --noise-seed 777
done
echo "[+] $TAG done"
