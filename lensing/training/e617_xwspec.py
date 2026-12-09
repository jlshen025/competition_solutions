"""e617_xwspec.py OUT -- build the DEPLOYABLE band+edge+WITNESS Stein spec with CROSS-SCALE quadratic witnesses (kind "xw",
read through steinwit.SteinWitStream + steinxw.XWStream) for one e615 arm, and gate it against e615's exact arithmetic
before any bundle is built (10-03).  The e600 recipe with one more witness kind.

JP_E615 = the e615 agg run holding the arm (default e615_crosswit_agg2_spe20_s0); JP_ARMSPEC = its spec string (default
'zx_cf:1.0+zwj:0.5').  Base = the shipped-L050 spec (package/cand_edgeL050).  Blocks: zx_<b> = e615's block columns of the
16 XWStream columns (mean / Cholesky-of-inverse-covariance of the REF TRAINING features, e615's maha), zn_<phi> = e598's
4-scale block (kind nlw), zwj/zwb/zwe = e595's W blocks (kind dil); w = the stream weights e615's gauge recorded; c_wit =
the e615 arm's dose.
KNOWN ANSWERS (asserted): (1) CPU -- the arm rebuilt from the spec on the screen features equals e615's arm npy (rel <
1e-10, 0 top-K swaps); c_wit re-derived on the null (rel < 1e-7); a 1% c_wit error is visible (neg control).  (2) GPU
(JP_SMOKE_N test maps) -- the deployable stream's band+edge, dil, nlw and xw features equal the screen runs' rows (rel <
1e-9) and its score equals the CPU leg (rel < 1e-9).
Writes OUT/stein_spec.json, OUT/dep_mix_test.npy (the leg), OUT/dep_mix085.npy (the arm = e517 JP_REF_VEC); JP_CAND_DIR
stages the spec.  Gate 1: every constant from TRAINING maps; every output a per-map function.
"""
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

import detmode
detmode.enable()
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import steinwit as SWT  # noqa: E402

R = os.path.join(HERE, "results")
SHIPPED = os.path.join(HERE, "package", "cand_edgeL050", "stein_spec.json")
MEMBER = os.path.join(HERE, "package", "stein_members", "stein_e535_spec_p1_e20_raw.pt")
SRC_CKPT = os.path.join(R, "e535_spec_p1_e20_s0", "score_raw.pt")
E615 = os.environ.get("JP_E615", "e615_crosswit_agg2_spe20_s0")
XFEAT = os.environ.get("JP_XFEAT", "e615_crosswit_feats_spe20_s0")
ARMSPEC = os.environ.get("JP_ARMSPEC", "zx_cf:1.0+zwj:0.5")
NLWFEAT = os.environ.get("JP_NLWFEAT", "e598_steinnlw_feats_spe20_s0")
DILFEAT = os.environ.get("JP_DILFEAT", "e595_steindil_feats_spe20_s0")
SMOKE_N = int(os.environ.get("JP_SMOKE_N", "64"))
MULT = 0.85
PHIS, SIGS = ("lin", "sq", "cube", "tanh"), (0.0, 1.0, 2.0, 4.0)
DILCOLS = {"zwb": list(range(1, 7)), "zwe": list(range(7, 12)), "zwj": list(range(1, 12))}
XWCOLS = {"zx_sq": list(range(0, 4)), "zx_cf": list(range(4, 10)), "zx_cc": list(range(10, 16)),
          "zx_c12": list(range(4, 16)), "zx_all": list(range(0, 16)), "zx_sqcf": list(range(0, 10))}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def maha_fit(X, ridge=1e-9):
    m = X.mean(0)
    C = np.cov(X, rowvar=False)
    C = C + ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return m, np.linalg.cholesky(np.linalg.inv(C))


def tagof(spec):
    return "_".join(f"{s}{int(round(float(a) * 1000)):04d}" for s, a in (t.split(":") for t in spec.split("+")))


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    res = {"e615": E615, "armspec": ARMSPEC, "ka": {}}
    res["ka"]["member_sha_equal"] = sha(MEMBER) == sha(SRC_CKPT)
    assert res["ka"]["member_sha_equal"], "the shipped member is not the screen runs' checkpoint"
    pops = ("ref", "null", "test")
    Fn = {k: np.load(os.path.join(R, NLWFEAT, f"fnlw_{k}.npy")).astype(np.float64) for k in pops}
    Fd = {k: np.load(os.path.join(R, DILFEAT, f"fdil_{k}.npy")).astype(np.float64) for k in pops}
    Fx = {k: np.load(os.path.join(R, XFEAT, f"fx_{k}.npy")).astype(np.float64) for k in pops}
    g615 = json.load(open(os.path.join(R, E615, "e615.json")))["gauge"]
    tag = tagof(ARMSPEC)
    assert g615["arms"][tag]["spec"] == ARMSPEC, (tag, g615["arms"][tag]["spec"])
    terms, phis = [], []
    for term in ARMSPEC.split("+"):
        s, _ = term.split(":")
        if s.startswith("zn_"):
            assert s[3:] in PHIS and s[3:] not in phis, (s, phis)
            phis.append(s[3:])
    nlw_cols = {p: list(range(i * len(SIGS), (i + 1) * len(SIGS))) for i, p in enumerate(phis)}
    for term in ARMSPEC.split("+"):
        s, a = term.split(":")
        if s.startswith("zx_"):
            cols = XWCOLS[s]
            m, L = maha_fit(Fx["ref"][:, cols])
            terms.append({"stream": s, "kind": "xw", "cols": cols, "mean": m.tolist(), "L": L.tolist(),
                          "w": float(g615["w"][s]), "a": float(a)})
        elif s.startswith("zn_"):
            j = PHIS.index(s[3:])
            src = list(range(j * len(SIGS), (j + 1) * len(SIGS)))
            m, L = maha_fit(Fn["ref"][:, src])
            terms.append({"stream": s, "kind": "nlw", "cols": nlw_cols[s[3:]], "mean": m.tolist(), "L": L.tolist(),
                          "w": float(g615["w"][s]), "a": float(a)})
        else:
            cols = DILCOLS[s]
            m, L = maha_fit(Fd["ref"][:, cols])
            terms.append({"stream": s, "kind": "dil", "cols": cols, "mean": m.tolist(), "L": L.tolist(),
                          "w": float(g615["w"][s]), "a": float(a)})
    spec = json.load(open(SHIPPED))
    assert "wit" not in spec and "nets" not in spec, sorted(spec)
    c_wit = float(g615["arms"][tag]["c"])
    spec["wit"] = {"c": c_wit, "terms": terms, "nlw_phis": phis, "nlw_sigs": list(SIGS)}
    spec["arm"] = (f"stein band+edge L050 + witness add-ons {ARMSPEC} (xw = cross-scale quadratic witnesses) under one dose "
                   f"c_wit({c_wit:.6f}), 1 member {spec['members']}")
    spec["source"] = f"e617: base {os.path.relpath(SHIPPED, HERE)}; witness blocks from {XFEAT} / {NLWFEAT} / {DILFEAT} ref " \
                     f"TRAINING features; w and c_wit from {E615} arm {tag}"
    spec = json.loads(json.dumps(spec))
    eagg, netagg = E7.SPE20

    def zbe(pop):
        fb = np.load(os.path.join(R, netagg, f"fband_{pop}.npy")).astype(np.float64)
        fe = np.load(os.path.join(R, eagg, f"fedge_{pop}.npy")).astype(np.float64)
        return np.concatenate([fb, fe[:, 1:]], axis=1)

    def fn_dep(pop):
        return np.concatenate([Fn[pop][:, PHIS.index(p) * len(SIGS):(PHIS.index(p) + 1) * len(SIGS)] for p in phis],
                              axis=1) if phis else None

    leg = {pop: SWT.SteinWitStream.stat_from(zbe(pop), Fd[pop], fn_dep(pop), spec, fxw=Fx[pop]) for pop in ("null", "test")}
    held = R9.zvec(os.path.join(R, "e517_pkgfull_spe20_s0", "pkgstein.zip"))
    base = held - MULT * np.load(os.path.join(R, netagg, "dep_mix_test.npy")).astype(np.float64)
    arm = base + MULT * leg["test"]
    arm_ref = np.load(os.path.join(R, E615, f"arm_{tag}.npy")).astype(np.float64)
    res["ka"]["arm_vs_e615_rel"] = float(np.max(np.abs(arm - arm_ref)) / np.max(np.abs(arm_ref)))
    res["ka"]["arm_vs_e615_swaps"] = E7.swaps(arm, arm_ref)
    assert res["ka"]["arm_vs_e615_rel"] < 1e-10 and max(res["ka"]["arm_vs_e615_swaps"].values()) == 0, res["ka"]
    osp = R9.op_spread(np.load(os.path.join(R, netagg, "dep_mix_null.npy")).astype(np.float64))
    res["ka"]["c_rederived_rel"] = float(abs(osp / R9.op_spread(leg["null"] / c_wit) - c_wit) / c_wit)
    assert res["ka"]["c_rederived_rel"] < 1e-7, res["ka"]
    bad = json.loads(json.dumps(spec))
    bad["wit"]["c"] = c_wit * 1.01
    res["ka"]["neg_ctl_rel"] = float(np.max(np.abs(base + MULT * SWT.SteinWitStream.stat_from(
        zbe("test"), Fd["test"], fn_dep("test"), bad, fxw=Fx["test"]) - arm_ref)) / np.max(np.abs(arm_ref)))
    assert res["ka"]["neg_ctl_rel"] > 1e-6, res["ka"]
    json.dump(spec, open(os.path.join(out, "stein_spec.json"), "w"), indent=1)
    np.save(os.path.join(out, "dep_mix_test.npy"), leg["test"])
    np.save(os.path.join(out, "dep_mix085.npy"), arm_ref)
    print(f"[ka] cpu {res['ka']}", flush=True)
    if SMOKE_N > 0:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        X = np.asarray(np.load(A.TEST, mmap_mode="r")[:SMOKE_N], dtype=np.float32)
        st = SWT.SteinWitStream([MEMBER], np.load(A.MASK), dev, json.load(open(os.path.join(out, "stein_spec.json"))))
        tt = time.time()
        zb, fd, fnn = st.features(X)
        fx = st.features_xw(X)
        res["gpu_seconds"] = round(time.time() - tt, 1)

        def rel(a, b):
            return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
        res["ka"]["gpu_zbe_rel"] = rel(zb, zbe("test")[:SMOKE_N])
        res["ka"]["gpu_dil_rel"] = rel(fd, Fd["test"][:SMOKE_N]) if fd is not None else 0.0
        res["ka"]["gpu_nlw_rel"] = rel(fnn, fn_dep("test")[:SMOKE_N]) if fnn is not None else 0.0
        res["ka"]["gpu_xw_rel"] = rel(fx, Fx["test"][:SMOKE_N])
        s = SWT.SteinWitStream.stat_from(zb, fd, fnn, st.spec, fxw=fx)
        res["ka"]["gpu_score_vs_cpu_rel"] = rel(s, leg["test"][:SMOKE_N])
        s2 = st.score(X)
        res["ka"]["gpu_score_method_rel"] = rel(s2, leg["test"][:SMOKE_N])
        print(f"[ka] gpu {res['ka']} {res['gpu_seconds']}s", flush=True)
        assert all(res["ka"][k] < 1e-9 for k in ("gpu_zbe_rel", "gpu_dil_rel", "gpu_nlw_rel", "gpu_xw_rel",
                                                 "gpu_score_vs_cpu_rel", "gpu_score_method_rel")), res["ka"]
    res["seconds"] = round(time.time() - t0, 1)
    res["ka_ok"] = 1.0
    json.dump(res, open(os.path.join(out, "e617.json"), "w"), indent=1)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(f"armspec {ARMSPEC} c_wit {c_wit:.6f} arm_vs_e615_rel {res['ka']['arm_vs_e615_rel']:.3e} "
                 f"gpu_score_vs_cpu_rel {res['ka'].get('gpu_score_vs_cpu_rel')}\n")
    cand = os.environ.get("JP_CAND_DIR", "").strip()
    if cand:
        os.makedirs(cand, exist_ok=True)
        shutil.copy(os.path.join(out, "stein_spec.json"), os.path.join(cand, "stein_spec.json"))
        print(f"[+] candidate spec staged at {cand}", flush=True)
    print(f"[+] done {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
