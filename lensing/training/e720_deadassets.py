"""e720_deadassets.py OUT -- deployable stores for the 9-COLUMN compliant bases (10-07, R-1 SUPPORT; e719 reads).

For w in (eq9, fis9) x hinge in (none, hullm) writes OUT/<w>_<hinge>/{best9_model.npz, hinge_deploy.json, compliant.json}:
  best9_model.npz = e710's compliant store (no test-derived arrays) with `weights` = s_w * w (all 9 columns), `lift` =
  q99.9 - median of the scaled base on e572 'none' (e709's formula), plus the `dead.*` arrays deadcols.py reads (the four
  restored columns' TRAINING models, refit here by e719_support.Dead -- deterministic);
  hinge_deploy.json = e710 eq_none's (no rules) or e713's hull_m rules, with `lift` set to the store's;
  compliant.json = the e710 schema with weights_rule eq9 / fis9.
PUBLIC ARMS (inference input only): arm_<w>_<hinge> = s_w T9 @ w + legs(e711 eq_none pkgout) + 2 lift_w flag_hullm(e713).
KNOWN ANSWERS (asserted): deadcols.columns on the e572 arrays == e719 Dead.columns (rel < 1e-12); W / S equal e719.json's;
arm_<w>_none == e719's arm (rel < 1e-12); best9deploy-free check: s T9 @ w on e572 rebuilt from the NEW store's dead arrays.
GATE 1: TRAINING-fitted models; public maps only scored.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import best9deploy as B9  # noqa: E402
import deadcols as DC  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e466_actstream as A  # noqa: E402
import e588_offgrid as G8  # noqa: E402
import e719_support as E19  # noqa: E402

R = os.path.join(HERE, "results")
E719 = os.path.join(R, os.environ.get("JP_E719", "e719_support_s0"))
E710 = os.path.join(R, "e710_compliant_assets_s1")
E713 = os.path.join(R, "e713_hullmargin_s0")
NSH, LAM = 8, 2.0


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    e19 = json.load(open(os.path.join(E719, "e719.json")))
    D = E19.Dead()
    dead = {"dead.cosmo": D.cosmo,
            "dead.prior_bw": D.cosmo.std(0) * len(D.cosmo) ** (-1.0 / 6.0) * 1.2,
            "dead.zc": np.array([D.zc[k] for k in DC.DEAD], float)}
    for pre, det in (("dead.ps", D.det_ps), ("dead.cnn", D.det_cnn)):
        for a in ("mu0", "sd0", "means", "icovs", "logdets"):
            dead[f"{pre}.{a}"] = np.asarray(getattr(det, a), float)
    for nm in DC.K7:
        for j, v in enumerate(D.ridge[nm]):
            dead[f"dead.ridge.{nm}.{j}"] = np.asarray(v, float)
    for nm, (cols, ref, bw) in D.oop.items():
        dead[f"dead.{nm}.cols"], dead[f"dead.{nm}.ref"], dead[f"dead.{nm}.bw"] = np.asarray(cols), ref, bw
    res = {"ka": {}}
    # ---- KA: deadcols on the e572 arrays == e719 Dead.columns ----
    bund = os.path.join(R, G8.BUND)
    shards = [os.path.join(bund, f"shard_{k}") for k in range(NSH)]
    ns_ = [len(np.load(os.path.join(s, "base.npy"))) for s in shards]
    arrs = [G8.load_five(os.path.join(s, "feat"), n) for s, n in zip(shards, ns_)]
    arr = {k: np.concatenate([a[k] for a in arrs], 0) for k in arrs[0]}
    masks = B9.block_masks()
    ref_cols = D.columns(arr)["ship"]
    new_cols = DC.columns(dead, arr["emb"], arr["ps"], arr["f2"], arr["scat"], masks)
    res["ka"]["deadcols_vs_e719"] = max(float(np.max(np.abs(new_cols[k] - ref_cols[k])) / np.max(np.abs(ref_cols[k])))
                                        for k in DC.DEAD)
    print(f"[ka] deadcols vs e719 Dead {res['ka']['deadcols_vs_e719']:.3e}  {time.time()-t0:.0f}s", flush=True)
    assert res["ka"]["deadcols_vs_e719"] < 1e-12, res
    # ---- weights / scale / lift from the e572 'none' rows ----
    st_old = dict(np.load(os.path.join(R, "e323_best9persist_s0", "best9_model.npz"), allow_pickle=False))
    index = json.load(open(os.path.join(os.environ.get("JP_ARMDIR", "e572_arms"), "index.json")))
    r0, r1 = [(x["row0"], x["row1"]) for x in index["arms"] if x["tag"] == "none"][0]
    sub = {k: v[r0:r1] for k, v in arr.items()}
    Tn = G8.base_columns(st_old, sub, masks, np.zeros(r1 - r0, np.int64), {"ship": lambda M: None}, [])["ship"]
    KI = {k: B9.KEYS.index(k) for k in DC.DEAD}
    for k, j in KI.items():
        Tn[:, j] = new_cols[k][r0:r1]
    bn = np.load(A.BASE_NULL).astype(np.float64)
    po = os.path.join(R, "e711_compliant_pkgfull_eq_none_s1", "pkgout")
    base_t = np.load(os.path.join(po, "base.npy")).astype(np.float64)
    ood_t = np.load(os.path.join(po, "ood_scores.npy")).astype(np.float64)
    nt = len(base_t)
    arr_t = G8.load_five(os.path.join(po, "feat"), nt)
    T_t = G8.base_columns(st_old, arr_t, masks, np.zeros(nt, np.int64), {"ship": lambda M: None}, [])["ship"]
    dt = DC.columns(dead, arr_t["emb"], arr_t["ps"], arr_t["f2"], arr_t["scat"], masks)
    for k, j in KI.items():
        T_t[:, j] = dt[k]
    legs_t = ood_t - base_t
    flag_h = np.load(os.path.join(E713, "flag_hullm_test.npy")).astype(bool)
    assert flag_h.shape == (nt,) and int(flag_h.sum()) == 992, flag_h.sum()
    st_c = dict(np.load(os.path.join(E710, "eq_none", "best9_model.npz"), allow_pickle=False))
    assert "scores_ref" not in st_c and "ho_ref" not in st_c
    specs = []
    for wn in ("eq9", "fis9"):
        w = np.asarray(e19["W"][wn], float)
        s = float(R9.op_spread(bn) / R9.op_spread(Tn @ w))
        res["ka"][f"s_{wn}_vs_e719"] = abs(s - float(e19["S"][wn]))
        assert res["ka"][f"s_{wn}_vs_e719"] < 1e-9, res
        w9 = s * w
        bnn = Tn @ w9
        lift = float(np.quantile(bnn, 0.999) - np.median(bnn))
        arm_none = T_t @ w9 + legs_t
        e19arm = np.load(os.path.join(E719, f"arm_{wn}_none.npy"))
        res["ka"][f"arm_{wn}_none_vs_e719"] = float(np.max(np.abs(arm_none - e19arm)) / np.max(np.abs(e19arm)))
        assert res["ka"][f"arm_{wn}_none_vs_e719"] < 1e-12, res
        for hn in ("none", "hullm"):
            cd = os.path.join(out, f"{wn}_{hn}")
            os.makedirs(cd, exist_ok=True)
            st_n = dict(st_c)
            st_n["weights"] = w9
            st_n["lift"] = np.array([lift])
            st_n.update(dead)
            np.savez(os.path.join(cd, "best9_model.npz"), **st_n)
            hsrc = os.path.join(E710, "eq_none", "hinge_deploy.json") if hn == "none" else \
                os.path.join(E713, f"{'eq' if wn == 'eq9' else 'fis'}_hullm", "hinge_deploy.json")
            hj = json.load(open(hsrc))
            hj["lift"] = lift
            json.dump(hj, open(os.path.join(cd, "hinge_deploy.json"), "w"), indent=1)
            csrc = json.load(open(os.path.join(E710 if hn == "none" else E713,
                                               f"{'eq' if wn == 'eq9' else 'fis'}_{hn}", "compliant.json")))
            csrc.update({"weights_rule": wn, "w_active": w.tolist(), "active_columns": list(B9.KEYS) + ["filter", "coh"],
                         "s": s, "lift": lift, "weights9": w9.tolist(), "source_run_support": os.path.basename(E719),
                         "source_run": os.path.basename(out.rstrip("/")),
                         "support_rule": "all 9 columns (no support selection); dead columns per deadcols.py"})
            json.dump(csrc, open(os.path.join(cd, "compliant.json"), "w"), indent=1)
            arm = arm_none + (LAM * lift * flag_h if hn == "hullm" else 0.0)
            assert np.isfinite(arm).all()
            np.save(os.path.join(out, f"arm_{wn}_{hn}.npy"), arm)
            specs.append(f"arm_{wn}_{hn}={os.path.basename(out.rstrip('/'))}/arm_{wn}_{hn}.npy")
            res[f"{wn}_{hn}"] = {"s": s, "lift": lift, "n_rules": len(hj["rules"]), "w9": w9.tolist()}
        # KA: the new store re-read from disk reproduces the e572 base with its own dead arrays
        st_chk = dict(np.load(os.path.join(out, f"{wn}_none", "best9_model.npz"), allow_pickle=False))
        nc2 = DC.columns(st_chk, sub["emb"], sub["ps"], sub["f2"], sub["scat"], masks)
        Tn2 = Tn.copy()
        for k, j in KI.items():
            Tn2[:, j] = nc2[k]
        res["ka"][f"store_roundtrip_{wn}"] = float(np.max(np.abs(Tn2 @ st_chk["weights"] - bnn)) / np.max(np.abs(bnn)))
        assert res["ka"][f"store_roundtrip_{wn}"] < 1e-12, res
        # KA: the DEPLOY function itself (best9deploy.test_score, dead hook) on the new store
        v9, _ = B9.test_score(st_chk, sub["emb"], sub["ps"], sub["f2"], sub["scat"], sub["b1"], masks)
        res["ka"][f"deploy_test_score_{wn}"] = float(np.max(np.abs(v9 - bnn)) / np.max(np.abs(bnn)))
        assert res["ka"][f"deploy_test_score_{wn}"] < 1e-12, res
    # KA: the dead hook is a strict no-op on a 5-column store (e710 eq_none): deploy == s_eq5 T @ 1
    v5, _ = B9.test_score(st_c, sub["emb"], sub["ps"], sub["f2"], sub["scat"], sub["b1"], masks)
    w5 = np.asarray(st_c["weights"], float)
    Tn5 = Tn.copy()
    for k, j in KI.items():
        Tn5[:, j] = 0.0
    res["ka"]["deploy_eq5_noop"] = float(np.max(np.abs(v5 - Tn5 @ w5)) / np.max(np.abs(v5)))
    assert res["ka"]["deploy_eq5_noop"] < 1e-12, res
    json.dump(res, open(os.path.join(out, "e720.json"), "w"), indent=1, default=float)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(f"ka {json.dumps(res['ka'])}\n")
        for k, v in res.items():
            if k != "ka":
                fh.write(f"{k} s={v['s']:.6g} lift={v['lift']:.6g} rules={v['n_rules']} w9={np.round(v['w9'], 4).tolist()}\n")
    print(open(os.path.join(out, "summary.txt")).read(), flush=True)
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R] + specs,
                           capture_output=True, text=True)
        print(p.stdout[-800:] + p.stderr[-300:] + f"\n[*] package_any rc={p.returncode}", flush=True)
    except Exception as e:
        print(f"[!] package_any raised {e!r}", flush=True)
    print(f"[+] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
