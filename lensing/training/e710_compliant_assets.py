"""e710_compliant_assets.py OUT -- the e709 COMPLIANT base candidates as DEPLOYABLE assets + the hinge-half gate.

Per candidate c in JP_CANDS (default eq_strict,eq_none,fis_strict,fis_none), from e709_compliant_xcf_s0/e709.json:
  OUT/<c>/best9_model.npz   the shipped best9 store with weights := s_c * w_c on the five ACTIVE columns (0 elsewhere),
                            lift := lift_c, and scores_ref + ho_ref DELETED (public-test vector KF32 / old-weight held-out vector); every
                            other array byte-identical (asserted)
  OUT/<c>/hinge_deploy.json rules = e709's strict union (training-extreme rules, zero P1-TRAIN triggers) or [];
                            lambda 2.0 (design); lift_c; reference_sigma + edge_scale_ratios copied from the shipped hinge
                            (training-derived: seed-11 kit noise on TRAINING maps)
  OUT/<c>/compliant.json    provenance (source run, w_c, s_c, lift_c, n_rules, honest InD rate)
KNOWN ANSWERS (asserted): T_t @ w_old == pkgout base (e709 KA, re-run); T_t @ w9_c == s_c * T_t[:, ACTIVE] @ w_c;
  e709 arm_c - (s_c T_t[:,A] w_c + 2 lift_c flag_c) is the SAME legs vector for every candidate.
GATE (public maps as inference input only; nothing fitted or selected): the source-tree HingeDeploy built from the
  strict json flags EXACTLY e709's cache-derived strict set on the 10k maps; batch 37 vs batch 7 agree on 1000 maps.
  CONTROL: the shipped 6-rule json run through the same code reproduces pkgout flag.npy (the gate can fail).
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import best9deploy as B9  # noqa: E402
import e709_compliant as E9  # noqa: E402
import hingedeploy as HD  # noqa: E402

R = os.path.join(HERE, "results")
E709 = os.path.join(R, "e709_compliant_xcf_s0")
SHIP_HINGE = os.path.join(E9.G8.ASSETS, "hinge_deploy.json")
MODULE = {"tail": "tailfeat", "ord": "tailord", "ss": "statscreen", "an": "anisoscreen", "ed": "edgescreen",
          "sf": "e266"}
# scores_ref = the public-test score vector (KF32); ho_ref = held-out TRAINING base scores under the OLD test-fitted
# weights.  Neither is read by the deploy path; both are dropped so the store carries nothing derived from test fits.
DROP = ("scores_ref", "ho_ref")
CANDS = [c for c in os.environ.get("JP_CANDS", "eq_strict,eq_none,fis_strict,fis_none").split(",") if c]


def hinge(model_rules, lift, ship, tag, info):
    rules = []
    for r in model_rules:
        side, thr = int(r["side"]), float(r["threshold"])
        rules.append({"feature": r["feature"], "side": side, "k": 1, "threshold": thr,
                      "module": MODULE[r["feature"].split(":")[0]], "n_train_maps": 25856,
                      "fires_when": f"value {'>' if side > 0 else '<'} {thr!r}"})
    return {"arm": f"compliant_{tag}", "lambda": E9.LAM, "lift": float(lift), "rules": rules,
            "reference_sigma": ship["reference_sigma"], "edge_scale_ratios": ship["edge_scale_ratios"],
            "provenance": info}


def run_flags(hj, maps, batch=37):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = {k: hj[k] for k in ("lambda", "lift", "rules")}
    hd = HD.HingeDeploy(model, np.load(HD.MASK), dev, float(hj["reference_sigma"]))
    if "ed" in hd.ex:
        hd.ex["ed"].set_scales({float(k): float(v) for k, v in hj["edge_scale_ratios"].items()})
        assert hd.ex["ed"]._scale(12.0) != 1.0, "edge per-scale ratios never took effect"
    return hd, hd.flag(maps, batch=batch)


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    e9 = json.load(open(os.path.join(E709, "e709.json")))
    src = os.path.join(E9.G8.ASSETS, "best9_model.npz")
    st = dict(np.load(src, allow_pickle=False))
    ship = json.load(open(SHIP_HINGE))
    w_old = np.asarray(st["weights"], float)
    lift_old = float(np.asarray(st["lift"]).ravel()[0])
    res = {"src_store": src, "n_arrays_src": len(st), "has_scores_ref": "scores_ref" in st,
           "store_keys_prefixes": sorted({k.split(".")[0] for k in st})}
    # ---- known answers on the cached test-side features ----
    po = os.path.join(R, E9.PKG, "pkgout")
    base_t = np.load(os.path.join(po, "base.npy")).astype(np.float64)
    flag_t = np.load(os.path.join(po, "flag.npy")).astype(bool)
    nt = len(base_t)
    masks = B9.block_masks()
    T_t = E9.T_of(st, os.path.join(po, "feat"), nt, masks)
    res["ka_base_old_rel"] = float(np.max(np.abs(T_t @ w_old - base_t)) / np.max(np.abs(base_t)))
    assert res["ka_base_old_rel"] < 1e-12, res
    NM, Atr, Bte, P1 = E9.pool()
    idx = {n: i for i, n in enumerate(NM)}
    strict = e9["info"]["strict"]["rules"]
    fs_cache = np.zeros(nt, bool)
    for r in strict:
        j = idx[r["feature"]]
        fs_cache |= (Bte[:, j] > r["threshold"]) if r["side"] > 0 else (Bte[:, j] < r["threshold"])
    res["n_strict_rules"] = len(strict)
    res["cache_strict_flags"] = int(fs_cache.sum())
    assert res["cache_strict_flags"] == e9["cands"]["eq"]["n_flag_strict"], res
    # ---- deploy-path hinge gate on raw maps (inference input only) ----
    maps = np.load(HD.TEST, mmap_mode="r")
    assert maps.shape == (nt, 132019), maps.shape
    t1 = time.time()
    _, f6 = run_flags(ship, maps)
    res["ctl_ship6_setdiff_vs_pkgout"] = int((f6 != flag_t).sum())
    res["ctl_ship6_seconds"] = round(time.time() - t1, 1)
    print(f"[ctl] shipped 6-rule json via run_flags: setdiff vs pkgout flag = {res['ctl_ship6_setdiff_vs_pkgout']} "
          f"({res['ctl_ship6_seconds']} s)", flush=True)
    hj_probe = hinge(strict, 1.0, ship, "probe", {})
    t1 = time.time()
    hd, fs_dep = run_flags(hj_probe, maps)
    res["strict_deploy_seconds"] = round(time.time() - t1, 1)
    res["strict_deploy_flags"] = int(fs_dep.sum())
    res["strict_only_cache"] = int((fs_cache & ~fs_dep).sum())
    res["strict_only_deploy"] = int((~fs_cache & fs_dep).sum())
    sub = np.asarray(maps[:1000])
    res["strict_batch_disagreements"] = int((hd.flag(sub, batch=1000) != hd.flag(sub, batch=7)).sum())
    np.save(os.path.join(out, "flag_strict_deploy.npy"), fs_dep)
    print(f"[gate] strict deploy flags {res['strict_deploy_flags']} vs cache {res['cache_strict_flags']} · "
          f"only-cache {res['strict_only_cache']} only-deploy {res['strict_only_deploy']} · batch disagreements "
          f"{res['strict_batch_disagreements']} ({res['strict_deploy_seconds']} s)", flush=True)
    # ---- write the candidate assets ----
    legs = {}
    for c in CANDS:
        wn, hn = c.split("_")
        cd = e9["cands"][wn]
        w_c, s_c, lift_c = np.asarray(cd["w"], float), float(cd["s"]), float(cd["lift"])
        w9 = np.zeros(9)
        w9[E9.ACTIVE] = s_c * w_c
        st2 = {k: v for k, v in st.items() if k not in DROP}
        st2["weights"] = w9.astype(np.asarray(st["weights"]).dtype)
        st2["lift"] = np.asarray(lift_c, dtype=np.asarray(st["lift"]).dtype).reshape(np.asarray(st["lift"]).shape)
        cdir = os.path.join(out, c)
        os.makedirs(cdir, exist_ok=True)
        np.savez(os.path.join(cdir, "best9_model.npz"), **st2)
        back = dict(np.load(os.path.join(cdir, "best9_model.npz"), allow_pickle=False))
        same = all(np.array_equal(back[k], st[k]) and back[k].dtype == st[k].dtype
                   for k in st2 if k not in ("weights", "lift"))
        assert same and set(back) == set(st2) and not (set(DROP) & set(back)), c
        assert np.array_equal(back["weights"], w9) and float(np.asarray(back["lift"]).ravel()[0]) == lift_c, c
        base_c = T_t @ w9
        rel = float(np.max(np.abs(base_c - s_c * (T_t[:, E9.ACTIVE] @ w_c))) / np.max(np.abs(base_c)))
        assert rel < 1e-12, (c, rel)
        fl = fs_dep if hn == "strict" else np.zeros(nt, bool)
        arm = np.load(os.path.join(E709, f"arm_{c}.npy")).astype(np.float64)
        legs[c] = arm - base_c - E9.LAM * lift_c * (fs_cache if hn == "strict" else fl)
        info = {"source_run": "e709_compliant_xcf_s0", "weights_rule": wn, "w_active": w_c.tolist(),
                "active_columns": ["cnn", "cons", "b1", "filter", "coh"], "s": s_c, "lift": lift_c,
                "hinge_rule": hn, "honest_ind_rate_split_half": e9["info"]["strict"]["honest_ind_rate"]
                if hn == "strict" else 0.0,
                "fitted_on": "TRAINING maps only (2424 held-out InD maps for s, lift, fis; 25,856 TRAINING maps "
                             "for thresholds; Phase-1 TRAINING fields at sigma x1.00/1.05/1.10 for the rule filter)"}
        hj = hinge(strict if hn == "strict" else [], lift_c, ship, c, info)
        json.dump(hj, open(os.path.join(cdir, "hinge_deploy.json"), "w"), indent=1)
        json.dump(info | {"weights9": w9.tolist(), "n_rules": len(hj["rules"])},
                  open(os.path.join(cdir, "compliant.json"), "w"), indent=1)
        res[f"{c}_base_rel"] = rel
        res[f"{c}_lift"] = lift_c
        res[f"{c}_n_rules"] = len(hj["rules"])
    ks = list(legs)
    res["legs_consistency_max"] = float(max(np.max(np.abs(legs[a] - legs[ks[0]])) for a in ks))
    res["seconds"] = round(time.time() - t0, 1)
    res["gate_ok"] = bool(res["ctl_ship6_setdiff_vs_pkgout"] == 0 and res["strict_only_cache"] == 0
                          and res["strict_only_deploy"] == 0 and res["strict_batch_disagreements"] == 0
                          and res["legs_consistency_max"] < 1e-9)
    json.dump(res, open(os.path.join(out, "e710.json"), "w"), indent=1)
    lines = [f"gate_ok {int(res['gate_ok'])}",
             f"ctl ship6 setdiff {res['ctl_ship6_setdiff_vs_pkgout']}",
             f"strict deploy {res['strict_deploy_flags']} cache {res['cache_strict_flags']} only_cache "
             f"{res['strict_only_cache']} only_deploy {res['strict_only_deploy']} batch_dis "
             f"{res['strict_batch_disagreements']} seconds {res['strict_deploy_seconds']}",
             f"legs_consistency_max {res['legs_consistency_max']:.3e}",
             "lifts " + json.dumps({c: res[f"{c}_lift"] for c in CANDS})]
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    assert res["gate_ok"], res


if __name__ == "__main__":
    main(sys.argv[1])
