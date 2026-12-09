"""e725_combassets.py OUT -- deployable stores for the LABEL-FREE combiner bases eq9_top3 / eq9_lse4 (10-08; e724 reads).

For k in (top3, lse4) writes OUT/eq9_<k>/{best9_model.npz, hinge_deploy.json, compliant.json}:
  best9_model.npz = e720's eq9_none store + `comb` = k, `comb_scale` = e724's scale (op_spread(BASE_NULL) / op_spread(comb on
  e572 'none')), `lift` = q99.9 - median of comb_scale * comb(T) on e572 'none' (e709's formula; unused: no hull rules);
  hinge_deploy.json = e720 eq9_none's (no rules) with `lift` set; compliant.json = e720's with weights_rule eq9_<k>.
KNOWN ANSWERS (asserted): best9deploy.test_score (the deploy function, `comb` hook) on the new store over the e572 'none'
rows == comb_scale * comb(T) from e724's arithmetic (rel < 1e-12); on the PUBLIC eq9_none bundle features + its legs it
reproduces e724's arm_eq9_<k>.npy (rel < 1e-12); the e720 eq9_none store (no `comb`) still reproduces pkgout base (rel 0).
GATE 1: TRAINING-defined constants; public maps only scored.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import best9deploy as B9  # noqa: E402
import deadcols as DC  # noqa: E402
import e588_offgrid as G8  # noqa: E402
import e724_comb9 as E24  # noqa: E402

R = os.path.join(HERE, "results")
E720 = os.path.join(R, "e720_deadassets_s0")
E724 = os.path.join(R, "e724_comb9_s0")
PKG = os.path.join(R, "e714_compliant_pkgfull2_eq9_none_s0", "pkgout")
NSH = 8
KS = ("top3", "lse4")


def deploy(st, a):
    return B9.test_score(st, a["emb"], a["ps"], a["f2"], a["scat"], a["b1"], B9.block_masks())[0]


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    e24 = json.load(open(os.path.join(E724, "e724.json")))
    st9 = dict(np.load(os.path.join(E720, "eq9_none", "best9_model.npz"), allow_pickle=False))
    assert "comb" not in st9
    hj0 = json.load(open(os.path.join(E720, "eq9_none", "hinge_deploy.json")))
    assert hj0["rules"] == []
    cj0 = json.load(open(os.path.join(E720, "eq9_none", "compliant.json")))
    st_old = dict(np.load(os.path.join(R, "e323_best9persist_s0", "best9_model.npz"), allow_pickle=False))
    masks = B9.block_masks()
    KI = {k: B9.KEYS.index(k) for k in DC.DEAD}
    index = json.load(open(os.path.join(os.environ.get("JP_ARMDIR", "e572_arms"), "index.json")))
    r0, r1 = [(x["row0"], x["row1"]) for x in index["arms"] if x["tag"] == "none"][0]
    bund = os.path.join(R, G8.BUND)
    shards = [os.path.join(bund, f"shard_{k}") for k in range(NSH)]
    ns_ = [len(np.load(os.path.join(s, "base.npy"))) for s in shards]
    arrs = [G8.load_five(os.path.join(s, "feat"), n) for s, n in zip(shards, ns_)]
    arr = {k: np.concatenate([a[k] for a in arrs], 0)[r0:r1] for k in arrs[0]}
    n = r1 - r0
    Tn = G8.base_columns(st_old, arr, masks, np.zeros(n, np.int64), {"ship": lambda M: None}, [])["ship"]
    dcn = DC.columns(st9, arr["emb"], arr["ps"], arr["f2"], arr["scat"], masks)
    for k, j in KI.items():
        Tn[:, j] = dcn[k]
    res = {"ka": {}}
    # public side
    P = {k: np.load(os.path.join(PKG, f"{k}.npy")).astype(np.float64) for k in ("ood_scores", "base")}
    nt = len(P["base"])
    arr_t = G8.load_five(os.path.join(PKG, "feat"), nt)
    v9 = deploy(st9, arr_t)
    res["ka"]["eq9_store_vs_pkgout_base"] = float(np.max(np.abs(v9 - P["base"])) / np.max(np.abs(P["base"])))
    assert res["ka"]["eq9_store_vs_pkgout_base"] < 1e-12, res
    legs_t = P["ood_scores"] - P["base"]
    for k in KS:
        cs = float(e24["scale"][k])
        comb = E24.combs(Tn)[k]
        bnn = cs * comb
        lift = float(np.quantile(bnn, 0.999) - np.median(bnn))
        st_n = dict(st9)
        st_n["comb"], st_n["comb_scale"], st_n["lift"] = np.array([k]), np.array([cs]), np.array([lift])
        cd = os.path.join(out, f"eq9_{k}")
        os.makedirs(cd, exist_ok=True)
        np.savez(os.path.join(cd, "best9_model.npz"), **st_n)
        st_chk = dict(np.load(os.path.join(cd, "best9_model.npz"), allow_pickle=False))
        vn = deploy(st_chk, arr)
        res["ka"][f"{k}_deploy_vs_arith_e572none"] = float(np.max(np.abs(vn - bnn)) / np.max(np.abs(bnn)))
        assert res["ka"][f"{k}_deploy_vs_arith_e572none"] < 1e-12, res
        arm = deploy(st_chk, arr_t) + legs_t
        ref = np.load(os.path.join(E724, f"arm_eq9_{k}.npy")).astype(np.float64)
        res["ka"][f"{k}_public_arm_vs_e724"] = float(np.max(np.abs(arm - ref)) / (ref.max() - ref.min()))
        assert res["ka"][f"{k}_public_arm_vs_e724"] < 1e-12, res
        hj = dict(hj0)
        hj["lift"], hj["arm"] = lift, f"compliant_eq9_{k}_none"
        json.dump(hj, open(os.path.join(cd, "hinge_deploy.json"), "w"), indent=1)
        cj = dict(cj0)
        cj.update({"weights_rule": f"eq9_{k}", "combiner": k, "s": cs, "lift": lift,
                   "source_run": os.path.basename(out.rstrip("/")), "source_run_combiner_read": os.path.basename(E724),
                   "combiner_rule": "comb_scale * best9deploy.COMBS[comb](T9); comb_scale = op_spread(BASE_NULL) / "
                                    "op_spread(comb on 2424 held-out InD TRAINING maps)"})
        json.dump(cj, open(os.path.join(cd, "compliant.json"), "w"), indent=1)
        res[k] = {"comb_scale": cs, "lift": lift}
        print(f"[*] {k} scale {cs:.6g} lift {lift:.6g}  {time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(os.path.join(out, "e725.json"), "w"), indent=1)
    lines = [f"ka {json.dumps(res['ka'])}"] + [f"eq9_{k} comb_scale={res[k]['comb_scale']:.6g} lift={res[k]['lift']:.6g}"
                                                 for k in KS]
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"[+] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
