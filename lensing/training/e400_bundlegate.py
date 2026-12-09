"""e400_bundlegate.py OUT_DIR -- gate the MATERIALISED bundle, not the source tree.

WHY THIS EXISTS.  Every previous package gate (A136/A137/E348) ran `scripts/deployall.py` from
inside the project's own `scripts/` directory, whose siblings are complete and whose
`results/<run>/...` asset paths exist.  So gate-pass and broken-package were simultaneously true
BY CONSTRUCTION, and four independent defects shipped undetected:

  1. the bundle's module list was hand-written and silently filtered, so `bandpass.py`,
     `sharednoise.py` and `train_cnn.py` were absent while the shipped `embed_cnn.py` imports two
     of them at TOP LEVEL and `deployall.py` subprocess-runs it;
  2. `deployall.py` resolved the CNN checkpoint and the features2 reference sigma as
     `HERE/results/<run>/...`, a directory `make_bundle.sh` never creates -- the assets it copies
     FLAT into `assets/` were read by nothing;
  3. `pdps2.py` unconditionally np.loaded the 101x256x132019 (~6.8 GB) TRAINING array that the
     package neither declares nor consumes, for a diagnostic the deploy path discards;
  4. `make_bundle.sh` derived the project root as `$(dirname $0)/../..`, so a manifest written
     anywhere but two levels deep resolved ROOT to "/" and every copy failed.

This gate is therefore defined the only way that can catch that class: materialise a fresh
bundle, verify its bytes against its own MANIFEST, recompute the module closure FROM THE BUNDLE,
then run the bundle's own entry point in a child process whose sys.path cannot reach the source
tree, and compare the result against the cached vectors for the same maps.

CONTROLS (both required; a gate that cannot fail proves nothing):
  ctl_pristine_sha_ok        every shipped file matches MANIFEST.json (positive).
  ctl_missing_module_caught  the SAME gate run against a bundle with `bandpass.py` removed must
                             FAIL.  This is the exact defect that shipped, so a pass here is the
                             known-answer proof that the gate sees it (negative control).

GATE 1 (per-map independence): the gate only scores maps and compares to cached vectors; it fits
nothing and reads no label.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = os.path.join(HERE, "results")
DATA = os.environ.get("LENSING_DATA_DIR", "data")
TEST = os.path.join(DATA, "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy")
REF_BASE = os.path.join(R, "e323_best9persist_s0", "scores_best9deploy.npy")
REF_FLAG = os.path.join(R, "e347_k1s6_s0", "flag_k1sub_test.npy")
NSLICE = 512          # a multiple of deployall's BATCH=64, so no row is a partial-batch row


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_bundle(dest, stage):
    """mkpackage -> make_bundle.sh -> a self-contained copy at `dest`."""
    shutil.rmtree(dest, ignore_errors=True)
    subprocess.run([sys.executable, os.path.join(HERE, "mkpackage.py"), stage],
                   check=True, cwd=HERE)
    subprocess.run(["bash", os.path.join(stage, "make_bundle.sh"), dest], check=True, cwd=HERE)
    return dest


def run_bundle(bundle, maps, out):
    """Run the bundle's OWN entry point with the source tree unreachable.

    `env` is scrubbed of PYTHONPATH and of every JP_* override, and cwd is the bundle root, so the
    only way an import can succeed is if the module was actually shipped.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("JP_")}
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    cmd = [sys.executable, os.path.join(bundle, "run_package.py"), "--maps", maps, "--out", out]
    print(f"    $ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, env=env, cwd=bundle, capture_output=True, text=True)
    return p


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    work = os.environ.get("SLURM_TMPDIR", out_dir)
    res = {"nslice": NSLICE}
    t0 = time.time()

    # ---------------------------------------------------------------- 1. materialise
    bundle = build_bundle(os.path.join(work, "bundle"), os.path.join(work, "pkgstage"))
    man = json.load(open(os.path.join(bundle, "MANIFEST.json")))

    # ---------------------------------------------------------------- 2. bytes vs MANIFEST
    bad = []
    for a in man["assets"]:
        p = os.path.join(bundle, "assets", os.path.basename(a["path"]))
        if not os.path.exists(p) or sha(p) != a["sha256"]:
            bad.append(os.path.basename(a["path"]))
    for c in man["code"]:
        p = os.path.join(bundle, "scripts", os.path.basename(c["path"]))
        if not os.path.exists(p) or sha(p) != c["sha256"]:
            bad.append(os.path.basename(c["path"]))
    res["ctl_pristine_sha_ok"] = not bad
    res["sha_mismatches"] = bad
    print(f"[{'+' if not bad else '!'}] MANIFEST sha256: {len(man['assets'])} assets + "
          f"{len(man['code'])} modules · mismatches={bad}", flush=True)

    # ------------------------------------------------- 3. closure recomputed FROM THE BUNDLE
    sys.path.insert(0, HERE)
    import pkgclosure as PKGC                                        # noqa: E402
    bscripts = os.path.join(bundle, "scripts")
    need = PKGC.closure(bscripts, ["deployall"])
    have = PKGC.local_modules(bscripts)
    res["closure_missing_in_bundle"] = sorted(need - have)
    res["closure_ok"] = not (need - have)
    res["n_modules_shipped"] = len(have)
    print(f"[{'+' if res['closure_ok'] else '!'}] self-contained closure: {len(need)} needed, "
          f"{len(have)} shipped, missing={res['closure_missing_in_bundle']}", flush=True)

    # ---------------------------------------------------------------- 4. the maps slice
    maps = os.path.join(work, f"slice{NSLICE}.npy")
    a = np.load(TEST, mmap_mode="r")
    np.save(maps, np.asarray(a[:NSLICE]))
    print(f"[*] slice {maps} ({NSLICE}, 132019)", flush=True)

    # ---------------------------------------------------------------- 5. run the bundle
    run_out = os.path.join(work, "run")
    p = run_bundle(bundle, maps, run_out)
    res["run_returncode"] = p.returncode
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-6000:] + "\n" + p.stderr[-6000:] + "\n")
    else:
        print(p.stdout[-2500:], flush=True)
    res["run_ok"] = p.returncode == 0

    if res["run_ok"]:
        # ------------------------------------------------------------ 6. vs the cached vectors
        base = np.load(os.path.join(run_out, "base.npy")).astype(np.float64)
        flag = np.load(os.path.join(run_out, "flag.npy")).astype(bool)
        cb = np.load(REF_BASE).astype(np.float64)[:NSLICE]
        cf = np.load(REF_FLAG).astype(bool)[:NSLICE]
        only_c, only_d = int((cf & ~flag).sum()), int((~cf & flag).sum())
        d = float(np.abs(base - cb).max())
        rel = d / max(float(np.abs(cb).max()), 1e-300)
        order = bool(np.array_equal(np.argsort(base, kind="stable"),
                                    np.argsort(cb, kind="stable")))
        res.update(flag_cached=int(cf.sum()), flag_bundle=int(flag.sum()),
                   flag_only_cached=only_c, flag_only_bundle=only_d,
                   flag_set_equal=bool(only_c == 0 and only_d == 0),
                   base_max_abs_diff=d, base_rel_diff=rel, base_order_identical=order)
        print(f"[{'+' if res['flag_set_equal'] else '!'}] FLAG SET equal={res['flag_set_equal']} "
              f"(cached {int(cf.sum())} / bundle {int(flag.sum())})\n"
              f"[{'+' if order else '!'}] BASE rel={rel:.3e} argsort identical={order}", flush=True)

        # ------------------------------------------------------------ 6b. the msma leg (E412)
        # Expected iff the source tree carries scripts/package/msma_spec.json -- so a bundle that
        # silently DROPPED the leg fails, not only one whose leg is wrong.  Reference = the
        # training job's cached test_score.npy (seed-averaged over source_runs), i.e. exactly the
        # vector the server reads used.  Float-level by design, so gate what the metric reads.
        expect_ms = os.path.exists(os.path.join(HERE, "package", "msma_spec.json"))
        spec_b = os.path.join(bundle, "assets", "msma_spec.json")
        dj = json.load(open(os.path.join(run_out, "deploy_all.json")))
        res["msma_expected"] = expect_ms
        res["msma_present"] = bool(os.path.exists(spec_b) and "msma" in dj
                                   and os.path.exists(os.path.join(run_out, "msma.npy")))
        msma_ok = res["msma_present"] == expect_ms
        if res["msma_present"]:
            spec = json.load(open(spec_b))
            w_ms, mult = float(spec["weight"]), float(spec["mult"])
            ms = np.load(os.path.join(run_out, "msma.npy")).astype(np.float64)
            cm = np.mean([np.load(os.path.join(HERE, "results", r, "test_score.npy"))
                          .astype(np.float64)[:NSLICE] for r in spec["source_runs"]], axis=0)
            rel_m = float(np.max(np.abs(ms - cm) / np.maximum(np.abs(cm), 1e-12)))
            ra, rc = np.argsort(np.argsort(ms)), np.argsort(np.argsort(cm))
            rho_m = float(np.corrcoef(ra, rc)[0, 1])
            sb = np.load(os.path.join(run_out, "ood_scores.npy")).astype(np.float64)
            fused_c = sb - mult * w_ms * ms + mult * w_ms * cm
            kk = int(round(0.3048 * NSLICE))
            sw = len(set(np.argsort(-sb, kind="stable")[:kk].tolist())
                     - set(np.argsort(-fused_c, kind="stable")[:kk].tolist()))
            # the shipped score must be base + hinge + the msma leg (+ the act leg when shipped),
            # nothing else
            recon = base + float(dj["lambda"]) * float(dj["lift"]) * flag + mult * w_ms * ms
            if "act" in dj and os.path.exists(os.path.join(run_out, "act.npy")):
                recon = recon + float(dj["act"]["mult"]) * float(dj["act"]["weight"]) * np.load(
                    os.path.join(run_out, "act.npy")).astype(np.float64)
            if "stein" in dj and os.path.exists(os.path.join(run_out, "stein.npy")):
                recon = recon + float(dj["stein"]["mult"]) * float(dj["stein"]["weight"]) * np.load(
                    os.path.join(run_out, "stein.npy")).astype(np.float64)
            recon_rel =float(np.max(np.abs(recon - sb)) / max(float(np.abs(sb).max()), 1e-300))
            m_ok = (rho_m > 0.9999 and rel_m < 0.05 and sw == 0 and recon_rel < 1e-12
                    and dj["msma"]["n_members"] == len(spec["members"]))
            msma_ok = msma_ok and m_ok
            res.update(msma_spearman=rho_m, msma_max_rel=rel_m, msma_topk=kk,
                       msma_topk_swaps=sw, msma_recon_rel=recon_rel, msma_mult=mult,
                       msma_weight=w_ms, msma_members=len(spec["members"]),
                       msma_seconds=dj["msma"].get("seconds"))
            print(f"[{'+' if m_ok else '!'}] MSMA leg: spearman {rho_m:.7f} · max_rel "
                  f"{rel_m:.3e} · top-{kk} swaps {sw} · recon rel {recon_rel:.1e}", flush=True)
        res["msma_ok"] = bool(msma_ok)

        # ------------------------------------------------------------ 6c. the act leg (E470)
        # Expected iff the source tree carries scripts/package/act_spec.json -- a bundle that
        # silently DROPPED it fails.  Reference = e466's screened test vector (the exact vector the
        # 941857 server read fused; e469 reproduced it at rank rho 1.0).  Float-level (TF32 convs,
        # batch tiling), so gate rank rho, scale-relative size, and the FUSED top-K set.
        expect_act = os.path.exists(os.path.join(HERE, "package", "act_spec.json"))
        aspec_b = os.path.join(bundle, "assets", "act_spec.json")
        res["act_expected"] = expect_act
        res["act_present"] = bool(os.path.exists(aspec_b) and "act" in dj
                                  and os.path.exists(os.path.join(run_out, "act.npy")))
        act_ok = res["act_present"] == expect_act
        if res["act_present"]:
            asp = json.load(open(aspec_b))
            mult_a = float(asp["mult"])
            av = np.load(os.path.join(run_out, "act.npy")).astype(np.float64)
            if "members" in asp:
                # multi-member leg: act.npy = mean_k(weight_k * chi2_k); the reference is the same
                # mean over each member's SCREENED vector (the exact vectors 942028 fused)
                w_a = float(asp["w_c"])
                ca = np.mean([float(m["weight"]) * np.load(os.path.join(HERE, "results",
                              m["source_vector"])).astype(np.float64)[:NSLICE]
                              for m in asp["members"]], axis=0)
                for k, m in enumerate(asp["members"]):
                    rk = np.load(os.path.join(run_out, f"act_m{k}.npy")).astype(np.float64)
                    ck = np.load(os.path.join(HERE, "results", m["source_vector"])).astype(np.float64)[:NSLICE]
                    res[f"act_m{k}_{m['kind']}_spearman"] = float(np.corrcoef(
                        np.argsort(np.argsort(rk)), np.argsort(np.argsort(ck)))[0, 1])
                    res[f"act_m{k}_{m['kind']}_scale_rel"] = float(np.max(np.abs(rk - ck))
                                                                  / max(float(np.abs(ck).max()), 1e-300))
            else:
                w_a = float(asp["weight"])
                ca = np.load(os.path.join(HERE, "results", asp["source_vector"])).astype(np.float64)[:NSLICE]
            srel_a = float(np.max(np.abs(av - ca)) / max(float(np.abs(ca).max()), 1e-300))
            rho_a = float(np.corrcoef(np.argsort(np.argsort(av)), np.argsort(np.argsort(ca)))[0, 1])
            sb = np.load(os.path.join(run_out, "ood_scores.npy")).astype(np.float64)
            fused_ca = sb - mult_a * w_a * av + mult_a * w_a * ca
            kk = int(round(0.3048 * NSLICE))
            sw_a = len(set(np.argsort(-sb, kind="stable")[:kk].tolist())
                       - set(np.argsort(-fused_ca, kind="stable")[:kk].tolist()))
            a_ok = bool(rho_a > 0.9999 and srel_a < 1e-3 and sw_a == 0
                        and abs(float(dj["act"]["weight"]) - w_a) == 0.0
                        and abs(float(dj["act"]["mult"]) - mult_a) == 0.0)
            act_ok = act_ok and a_ok
            res.update(act_spearman=rho_a, act_scale_rel=srel_a, act_topk=kk, act_topk_swaps=sw_a,
                       act_weight=w_a, act_mult=mult_a, act_seconds=dj["act"].get("seconds"))
            print(f"[{'+' if a_ok else '!'}] ACT leg: spearman {rho_a:.7f} · scale-rel "
                  f"{srel_a:.3e} · top-{kk} swaps {sw_a}", flush=True)
        res["act_ok"] = bool(act_ok)

        # ------------------------------------------------------------ 6d. the Stein leg (E531/E537)
        # Expected iff the source tree carries scripts/package/stein_spec.json OR a candidate is being
        # packaged (JP_PKG_STEIN_SPEC, read by mkpackage in build_bundle) -- a bundle that silently
        # DROPPED the leg fails.  Reference = e515's deployed m0 stream on the same maps (the SAME code
        # path: CPU probes from the map's own bytes, FD r.J r, detmode), so rank rho ~1 and scale-rel
        # ~0 are expected, and the shipped score must equal the recon above (checked in 6b).
        expect_st = bool(os.path.exists(os.path.join(HERE, "package", "stein_spec.json"))
                         or os.environ.get("JP_PKG_STEIN_SPEC", "").strip())
        sspec_b = os.path.join(bundle, "assets", "stein_spec.json")
        res["stein_expected"] = expect_st
        res["stein_present"] = bool(os.path.exists(sspec_b) and "stein" in dj
                                    and os.path.exists(os.path.join(run_out, "stein.npy")))
        st_ok = res["stein_present"] == expect_st
        if res["stein_present"]:
            ssp = json.load(open(sspec_b))
            sv = np.load(os.path.join(run_out, "stein.npy")).astype(np.float64)
            # a band spec (E556) ships the weighted zglob+zb1 mix: its reference is e529's deployed mix stream
            cs_p = (os.path.join(R, os.environ.get("JP_BAND_AGG", "e529_steinbandagg_s0"), "dep_mix_test.npy")
                    if ("band" in ssp or "nets" in ssp or "dil" in ssp or "pfw" in ssp)   # 10-02: e594/e597/e604 mixes
                    else os.path.join(R, "e515_steindeployagg_s0", "dep_m0_test.npy"))
            cs = np.load(cs_p).astype(np.float64)[:NSLICE]
            res["stein_reference"] = os.path.relpath(cs_p, R)
            srel_s = float(np.max(np.abs(sv - cs)) / max(float(np.abs(cs).max()), 1e-300))
            rho_s = float(np.corrcoef(np.argsort(np.argsort(sv)), np.argsort(np.argsort(cs)))[0, 1])
            # e539 (09-25): a candidate with Stein-only members declares them in JP_EXPECT_STEIN_MEMBERS
            exp_mem = [m for m in os.environ.get("JP_EXPECT_STEIN_MEMBERS", "msma_e395_msmacap_s0.pt").split(",") if m]
            res["stein_members"] = ssp["members"]
            s_ok = bool(rho_s > 0.9999 and srel_s < 1e-6 and ssp["members"] == exp_mem
                        and abs(float(dj["stein"]["weight"]) - float(ssp["weight"])) == 0.0
                        and abs(float(dj["stein"]["mult"]) - float(ssp["mult"])) == 0.0)
            st_ok = st_ok and s_ok
            res.update(stein_spearman=rho_s, stein_scale_rel=srel_s, stein_weight=float(ssp["weight"]),
                       stein_mult=float(ssp["mult"]), stein_seconds=dj["stein"].get("seconds"))
            print(f"[{'+' if s_ok else '!'}] STEIN leg: spearman {rho_s:.7f} · scale-rel {srel_s:.3e}",
                  flush=True)
        res["stein_ok"] = bool(st_ok)

        # ------------------------------------------------------------ 7. result.json contract
        rj = json.load(open(os.path.join(run_out, "result.json")))
        ok_json = (isinstance(rj, dict) and "ood_scores" in rj
                   and len(rj["ood_scores"]) == NSLICE
                   and all(isinstance(v, float) for v in rj["ood_scores"][:64]))
        res["result_json_ok"] = bool(ok_json)

        # ------------------------------------------------------------ 7b. kit-style adapter
        # Expected iff the source tree carries scripts/model.py.  Run it in the bundle root with
        # the same scrubbed env, fed the kit's (N,1424,176) float16 layout AND the flat layout;
        # both must match run_package's ood_scores in rank and decision-band top-K (it forwards).
        expect_ad = os.path.exists(os.path.join(HERE, "model.py"))
        res["adapter_expected"] = expect_ad
        res["adapter_present"] = os.path.exists(os.path.join(bundle, "model.py"))
        adapter_ok = res["adapter_present"] == expect_ad
        if res["adapter_present"]:
            mask = np.load(os.path.join(bundle, "assets", "WIDE12H_bin2_2arcmin_mask.npy")).astype(bool)
            flat = np.load(maps)
            grid = np.zeros((flat.shape[0],) + mask.shape, dtype=flat.dtype)
            grid[:, mask] = flat
            gp = os.path.join(work, "slice_grid.npy")
            np.save(gp, grid)
            del grid
            sb = np.load(os.path.join(run_out, "ood_scores.npy")).astype(np.float64)
            env = {k: v for k, v in os.environ.items() if not k.startswith("JP_")}
            env.pop("PYTHONPATH", None)
            env["PYTHONNOUSERSITE"] = "1"
            eq = {}
            for tag, src in (("grid", gp), ("flat", maps)):
                o = os.path.join(work, f"adapter_{tag}.npy")
                code = ("import sys, numpy as np; sys.path.insert(0, '.'); from model import Model; "
                        f"s = Model().fit().predict({{'data': np.load({src!r})}}); "
                        f"np.save({o!r}, s)")
                pa = subprocess.run([sys.executable, "-c", code], env=env, cwd=bundle,
                                    capture_output=True, text=True)
                if pa.returncode != 0:
                    sys.stderr.write(pa.stdout[-3000:] + "\n" + pa.stderr[-3000:] + "\n")
                    eq[tag] = False
                    continue
                sa = np.load(o).astype(np.float64)
                # NOT bit-equality: the msma leg's CUDA scatter_add atomics make two runs of the
                # SAME entry differ at ~1e-4 relative (e459: both layouts failed bit-equality at
                # otherwise-identical inputs).  Gate what the metric reads: rank order and the
                # decision-band top-K, plus a relative bound far above the atomics' noise.
                if sa.shape != sb.shape:
                    eq[tag] = False
                    continue
                # e459_s1: a PER-ELEMENT relative bound is the wrong statistic here -- the fused
                # score crosses zero, so a ~1e-4 absolute atomics wobble on a map scoring ~0 reads
                # as rel 7.5e-3 while rank rho was 0.9999997 and top-K swaps 0.  Gate the SCALE-
                # relative difference (max|diff| / max|score|, the recon_rel convention above)
                # and keep the per-element number as a reported diagnostic only.
                rel_a = float(np.max(np.abs(sa - sb) / np.maximum(np.abs(sb), 1e-12)))
                srel_a = float(np.max(np.abs(sa - sb)) / max(float(np.abs(sb).max()), 1e-300))
                rho_a = float(np.corrcoef(np.argsort(np.argsort(sa)), np.argsort(np.argsort(sb)))[0, 1])
                kk = int(round(0.3048 * len(sb)))
                sw_a = len(set(np.argsort(-sa, kind="stable")[:kk].tolist())
                           - set(np.argsort(-sb, kind="stable")[:kk].tolist()))
                res[f"adapter_{tag}_max_rel"] = rel_a
                res[f"adapter_{tag}_scale_rel"] = srel_a
                res[f"adapter_{tag}_spearman"] = rho_a
                res[f"adapter_{tag}_topk_swaps"] = sw_a
                eq[tag] = bool(srel_a < 1e-3 and rho_a > 0.9999 and sw_a == 0)
            adapter_ok = adapter_ok and all(eq.values()) and len(eq) == 2
            res["adapter_equal"] = eq
            print(f"[{'+' if adapter_ok else '!'}] KIT ADAPTER model.Model vs run_package "
                  f"(rank/top-K/scale-rel<1e-3): {eq} · "
                  + " ".join(f"{t}: scale-rel {res.get(f'adapter_{t}_scale_rel', float('nan')):.2e} rel {res.get(f'adapter_{t}_max_rel', float('nan')):.2e} "
                             f"rho {res.get(f'adapter_{t}_spearman', float('nan')):.7f}"
                             for t in ("grid", "flat")), flush=True)
        res["adapter_ok"] = bool(adapter_ok)

        # ------------------------------------------------------------ 8. no undeclared 6.8 GB read
        feat = os.path.join(run_out, "feat")
        trains = sorted(f for f in os.listdir(feat) if f.startswith("b1_train_"))
        res["pdps_train_arrays_written"] = trains
        res["no_training_array_read"] = not trains
        print(f"[{'+' if not trains else '!'}] pdps2 train leg skipped (b1_train_* written: "
              f"{trains})", flush=True)
    else:
        res.update(flag_set_equal=False, base_order_identical=False, result_json_ok=False,
                   no_training_array_read=False, msma_ok=False, adapter_ok=False, act_ok=False)

    # ---------------------------------------------- 9. NEGATIVE CONTROL: break it, must fail
    broken = os.path.join(work, "bundle_broken")
    shutil.rmtree(broken, ignore_errors=True)
    shutil.copytree(bundle, broken)
    os.remove(os.path.join(broken, "scripts", "bandpass.py"))
    q = run_bundle(broken, maps, os.path.join(work, "run_broken"))
    res["ctl_missing_module_caught"] = q.returncode != 0
    res["ctl_broken_returncode"] = q.returncode
    print(f"[{'+' if res['ctl_missing_module_caught'] else '!'}] NEGATIVE CONTROL: bundle with "
          f"bandpass.py removed exits {q.returncode} (must be non-zero)", flush=True)
    shutil.rmtree(broken, ignore_errors=True)

    # ---------------------------------------------- 9b. NEGATIVE CONTROL for the msma leg
    # A bundle whose spec names a member that is not there must FAIL, never fall back silently
    # to the msma-free arm.
    res["ctl_missing_msma_member_caught"] = True
    spec_b = os.path.join(bundle, "assets", "msma_spec.json")
    if os.path.exists(spec_b):
        broken2 = os.path.join(work, "bundle_broken_msma")
        shutil.rmtree(broken2, ignore_errors=True)
        shutil.copytree(bundle, broken2)
        ck = json.load(open(spec_b))["members"][0]["ckpt"]
        os.remove(os.path.join(broken2, "assets", ck))
        q2 = run_bundle(broken2, maps, os.path.join(work, "run_broken_msma"))
        res["ctl_missing_msma_member_caught"] = q2.returncode != 0
        print(f"[{'+' if q2.returncode != 0 else '!'}] NEGATIVE CONTROL: bundle without {ck} "
              f"exits {q2.returncode} (must be non-zero)", flush=True)
        shutil.rmtree(broken2, ignore_errors=True)

    # ---------------------------------------------- 9c. NEGATIVE CONTROL for the act leg
    # A bundle whose act spec names a readout model that is not there must FAIL, never fall back
    # silently to the act-free arm.
    res["ctl_missing_act_model_caught"] = True
    aspec_b = os.path.join(bundle, "assets", "act_spec.json")
    if os.path.exists(aspec_b):
        broken3 = os.path.join(work, "bundle_broken_act")
        shutil.rmtree(broken3, ignore_errors=True)
        shutil.copytree(bundle, broken3)
        _asp = json.load(open(aspec_b))
        # remove the LAST member's model: for a multi-member leg that is the newest member, so a
        # bundle that silently dropped it (and ran the older members alone) is what must fail
        am = ([m["model"] for m in _asp["members"] if m.get("model")][-1] if "members" in _asp
              else _asp["model"])
        os.remove(os.path.join(broken3, "assets", am))
        q3 = run_bundle(broken3, maps, os.path.join(work, "run_broken_act"))
        res["ctl_missing_act_model_caught"] = q3.returncode != 0
        print(f"[{'+' if q3.returncode != 0 else '!'}] NEGATIVE CONTROL: bundle without {am} "
              f"exits {q3.returncode} (must be non-zero)", flush=True)
        shutil.rmtree(broken3, ignore_errors=True)

    res["gate_ok"] = bool(res["ctl_pristine_sha_ok"] and res["closure_ok"] and res["run_ok"]
                          and res.get("flag_set_equal") and res.get("base_order_identical")
                          and res.get("result_json_ok") and res.get("no_training_array_read")
                          and res["ctl_missing_module_caught"] and res.get("msma_ok")
                          and res["ctl_missing_msma_member_caught"] and res.get("adapter_ok")
                          and res.get("act_ok") and res["ctl_missing_act_model_caught"]
                          and res.get("stein_ok"))
    res["seconds"] = round(time.time() - t0, 1)
    # bundle_rel_diff: the single number the gate reports (0 = a perfect rebuild).  Set to 1.0
    # on any failure so a failed gate can never mint a passing row.
    res["bundle_rel_diff"] = res.get("base_rel_diff", 1.0) if res["gate_ok"] else 1.0
    json.dump(res, open(os.path.join(out_dir, "e400.json"), "w"), indent=1)

    # keep the materialised bundle for inspection / promotion into the project tree
    keep = os.path.join(out_dir, "bundle")
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(bundle, keep)
    print(f"[{'+' if res['gate_ok'] else '!'}] BUNDLE GATE: "
          f"{'PASS' if res['gate_ok'] else 'FAIL'} in {res['seconds']}s", flush=True)
    assert res["gate_ok"], f"materialised bundle does not reproduce the cached path: {res}"


if __name__ == "__main__":
    main()
