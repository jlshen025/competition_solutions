#!/bin/bash
# e447_kdpkg.sh OUT -- gate the K-DRAW msma port (msmakd.py + msmadeploy/deployall/mkpackage edits).
#  (1) LEGACY: the deliverable spec (scripts/package/msma_spec.json, single device-RNG draw) through
#      the materialised-bundle gate with the edited code -- must pass exactly as E441 did.
#  (2) CANDIDATE: a K=4, member-distinct-draw spec (the E445 `kdo` stream: e440_s0 + e444 s1..s3,
#      offsets 0/4/8/12) packaged via JP_PKG_MSMA_SPEC, then the same gate against the cached
#      k4 test scores -- proves the deployable K-draw path IS the stream E445 measured.
# The candidate weight is the kdo stream's training-derived w_train from e445's fuse_report (2424
# held-out InD maps); mult 0.85 is the incumbent's.  Nothing is fitted here.
set -eu
OUT=$1
R=${LENSING_RESULTS_DIR:-scripts/results}
S=${LENSING_SCRIPTS_DIR:-scripts}
NAME=$(basename "$OUT")
mkdir -p "$OUT/pkg"
MEMBERS="e440_msmakd4_s0:e395_msmacap_s0:0 e444_msmakd4_off4_s1:e403_msmacap_s1:4 e444_msmakd4_off8_s2:e403_msmacap_s2:8 e444_msmakd4_off12_s3:e403_msmacap_s3:12"
for m in $MEMBERS; do
  IFS=: read -r run mem off <<< "$m"
  cp -p "$R/e409_msmadeploy_s0/pkg/msma_${mem}.pt" "$OUT/pkg/"
  cp -p "$R/$run/k4/ref_feat.npy" "$OUT/pkg/msma_${mem}_kd4o${off}_ref.npy"
done
python - "$OUT" "$NAME" "$MEMBERS" <<'EOF'
import json, os, sys
out, name, members = sys.argv[1], sys.argv[2], sys.argv[3].split()
R = os.environ.get("LENSING_RESULTS_DIR", "scripts/results")
fr = json.load(open(os.path.join(R, "e445_kdscreen_s0", "fuse_report.json")))
key = "+".join(f"{m.split(':')[0]}/k4" for m in members)
w = float(fr["streams"][key])
spec = {"arm": "k1s6 + 0.85 x w_train x msma(6.16M, 4 seeds, K=4 CPU-seeded draws, member-distinct)",
        "weight": w, "mult": 0.85,
        "members": [{"ckpt": f"msma_{mem}.pt", "ref": f"msma_{mem}_kd4o{off}_ref.npy",
                     "draws": 4, "draw_offset": int(off), "asset_dir": f"{name}/pkg"}
                    for run, mem, off in (m.split(":") for m in members)],
        "source_runs": [f"{m.split(':')[0]}/k4" for m in members],
        "provenance": "E445 kdo stream; weight = e445_kdscreen_s0 fuse_report w_train (op_spread on 2424 held-out InD maps); refs = each run's k4/ref_feat.npy"}
json.dump(spec, open(os.path.join(out, "pkg", "msma_spec.json"), "w"), indent=1)
print(json.dumps(spec, indent=1))
EOF
cd "$S"
echo "=== (1) LEGACY spec through the edited code"
python e400_bundlegate.py "$OUT/legacy"
echo "=== (2) CANDIDATE K-draw spec"
JP_PKG_MSMA_SPEC="$OUT/pkg/msma_spec.json" python e400_bundlegate.py "$OUT/kdo4"
python - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
a = json.load(open(os.path.join(out, "legacy", "e400.json")))
b = json.load(open(os.path.join(out, "kdo4", "e400.json")))
res = {"legacy_gate_ok": int(a["gate_ok"]), "kdo4_gate_ok": int(b["gate_ok"]),
       "kdo4_msma_spearman": b.get("msma_spearman"), "kdo4_msma_topk_swaps": b.get("msma_topk_swaps"),
       "kdo4_msma_max_rel": b.get("msma_max_rel"), "kdo4_msma_seconds": b.get("msma_seconds"),
       "legacy_msma_seconds": a.get("msma_seconds")}
res["port_ok"] = int(res["legacy_gate_ok"] and res["kdo4_gate_ok"])
json.dump(res, open(os.path.join(out, "e447.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
assert res["port_ok"], res
EOF
