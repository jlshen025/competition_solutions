"""basedeploy.py -- the BASE half of the final-eval package: model.npz + test features -> score.

WHY THIS EXISTS.  `hingedeploy.py` (A134) closed the hinge half: raw maps -> 9 frozen thresholds ->
the shipped 1488-map flag set, bit-exact and batch-invariant.  The base half was still trapped:
recipe12's `rebuild_from_store` is a CLOSURE inside `main()`, so nothing outside that script can
call it, and the only proof it worked read per-experiment caches on auto-purged scratch.  The
organizers hand over maps and expect a model, not a run directory.

THE GAP THE AUDIT FOUND, which is the whole reason this is not a copy-paste.  `avg()` (recipe12
L461) averages the 8 noise-draw parts of four slots -- cnn, cons, filter, dstd -- and then divides
each by a median/IQR pair taken from the 2424-map held-out TRAINING composite.  All four of those
slots are COLUMNS OF T_, so those 8 scalars are load-bearing... and not one of them was among the
540 arrays in model.npz.  A deploy path rebuilt from the persisted model alone could not have
reproduced `v`, and nothing would have raised: the medians only shift the score (rank-irrelevant
under a rank-only metric) while the IQRs silently rescale four of the nine columns before the fitted
weights are applied.  E295 adds `slot.{cnn,cons,filt,dstd}.zc` to the store; this script asserts
they are present rather than quietly proceeding without them.

WHAT IS AND IS NOT NEEDED.  The CNN checkpoint is NOT needed here: `emb_te` is a persisted artifact,
and the ckpt only ever fed the filter-direction construction, whose output is already frozen as
`ps68.A` / `f2ps.d{k}.A`.  `tmshape.components()` is deliberately NOT called -- it loads the whole
training side and refits the 7-view ridge.  Every per-map helper (`prep`, `filt`, `ridge_pred`, the
`neff` shape feature) is INLINED so the deploy bundle depends on numpy alone plus one import of
`features2.BLOCKS()` for the block masks -- and those masks are written out beside the result so a
future standalone path needs no project import at all.

THE GATE is hard equality against the packaged `scores_rebuilt.npy` from the same run, per the
standing rule that a hand-rebuilt intermediate gets a bit-exact assert (a soft rho gate has passed
three real failures in this family).  A rank-only check would not catch a wrong IQR on one column.

GATE 1: every constant comes from the persisted TRAINING-fitted model; each row of the output is a
function of that row's own feature vector.  The one public-set-fitted object is `weights` (9
numbers, declared), which is READ, never re-optimised.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features2 as F2

ND = 8                                   # noise draws averaged by every ensembled slot
NT = 5                                   # theta dimension of the ridge views
KEYS = ["cnn", "ps", "prior", "cons", "oop5", "oopnu", "b1"]
K7 = ["ps", "pk", "pdf", "mn", "mom", "scat", "cnn12"]


class StoredDet:
    """A detector reconstructed from the persisted arrays ALONE (recipe12 L477)."""

    def __init__(self, st, name):
        self.mu0, self.sd0 = st[f"{name}.mu0"], st[f"{name}.sd0"]
        self.means, self.icovs = st[f"{name}.means"], st[f"{name}.icovs"]
        self.d = self.mu0.shape[-1]

    def surface(self, X):
        z = (np.asarray(X).reshape(-1, self.d) - self.mu0) / self.sd0
        out = np.empty((len(z), self.means.shape[0]))
        for s in range(0, len(z), 2000):
            dv = z[s:s + 2000, None, :] - self.means[None]
            out[s:s + 2000] = np.einsum("nci,cij,ncj->nc", dv, self.icovs, dv)
        return out

    def score(self, X):
        return self.surface(X).min(1)


def prep(det, X, chunk=2000):
    """altdir.prep, inlined: each map's argmin cosmology and its residual there. use_logdet=False
    throughout this lineage, so the logdet branch is intentionally absent."""
    z = (np.asarray(X).reshape(-1, det.d) - det.mu0) / det.sd0
    cs = np.empty(len(z), dtype=np.int64)
    for s in range(0, len(z), chunk):
        dv = z[s:s + chunk, None, :] - det.means[None]
        cs[s:s + chunk] = np.einsum("nci,cij,ncj->nc", dv, det.icovs, dv).argmin(1)
    return z - det.means[cs], cs


def filt(dv, cs, A):
    return np.einsum("nd,nd->n", dv, A[cs])


def ridge_pred(X, p):
    W, b, mu, sd = p
    return ((X - mu) / sd) @ W + b


def neff(q):
    """shapecond.feat(q, "neff"): how many cosmologies sit within 1.0 of this map's own minimum."""
    return (q <= q.min(1, keepdims=True) + 1.0).sum(1).astype(float)


def shape_bin(edges, q):
    return np.clip(np.searchsorted(edges, neff(q), side="right") - 1, 0, len(edges) - 2)


def zfilt_te(st, name, det, Xte, keep, A):
    dvt, cst = prep(det, Xte[..., keep])
    mu, sd = st[f"{name}.fmu"], st[f"{name}.fsd"]
    ft = (np.abs(filt(dvt, cst, A)) - mu[cst]) / sd[cst]
    m, i = st[f"{name}.zc"]
    return (ft - m) / i


def test_score(st, emb_te, ps_te, f2te, scat_te, b1te, masks):
    """The whole base, test side only.  Returns (v, diagnostics)."""
    for k in ("slot.cnn.zc", "slot.cons.zc", "slot.filt.zc", "slot.dstd.zc"):
        assert k in st, (f"{k} missing from model.npz — this model predates E295 and the four "
                         f"avg() slot scales cannot be recovered from it; re-run recipe12")
    n = len(f2te)
    te7 = np.zeros((n, len(KEYS)))
    for nm, X in (("ps", ps_te), ("b1", b1te)):
        m, i = st[f"{nm}.zc"]
        te7[:, KEYS.index(nm)] = (StoredDet(st, nm).score(X) - m) / i
    # prior/oop5/oopnu carry weight EXACTLY 0.0 in this model, so the deploy path never needs
    # their (cached, test-length) vectors.  Assert that rather than reading a cached test array:
    # a non-zero weight here would mean the column really is load-bearing and must be rebuilt.
    w_chk = st["weights"]
    for nm in ("prior", "oop5", "oopnu"):
        wv = float(w_chk[KEYS.index(nm)])
        assert wv == 0.0, (f"column {nm} has weight {wv!r} but the deploy path has no code to "
                           f"compute it from test features — rebuild it before shipping")
        te7[:, KEYS.index(nm)] = 0.0

    psmask = masks["ps"]
    d68 = StoredDet(st, "ps68")
    filt_p = [zfilt_te(st, "ps68", d68, ps_te, st["ps68.keep"], st["ps68.A"])]
    cnn_p, cons_p, dstd_p = [], [], []
    for k in range(ND):
        dc = StoredDet(st, f"cnn.d{k}")
        mc_, sc_ = st[f"cnn.d{k}.surf"]
        At = (dc.surface(emb_te) - mc_) / sc_
        e_b = st[f"bstd.cnn.d{k}.edges"]
        bt = shape_bin(e_b, At)
        zt = (At.min(1) - st[f"bstd.cnn.d{k}.mu"][bt]) / st[f"bstd.cnn.d{k}.sd"][bt]
        mz_, iz_ = st[f"bstd.cnn.d{k}.zc"]
        cnn_p.append((zt - mz_) / iz_)

        dp = StoredDet(st, f"f2ps.d{k}")
        filt_p.append(zfilt_te(st, f"f2ps.d{k}", dp, f2te[..., psmask],
                               st[f"f2ps.d{k}.keep"], st[f"f2ps.d{k}.A"]))

        Tte = {}
        for vi, nm in enumerate(K7[:5]):
            p = tuple(st[f"ridge.d{k}.v{vi}.{j}"] for j in range(4))
            Tte[nm] = ridge_pred(f2te[..., masks[nm]], p)
        for vi, nm, X in ((5, "scat", scat_te), (6, "cnn12", emb_te)):
            p = tuple(st[f"ridge.d{k}.v{vi}.{j}"] for j in range(4))
            Tte[nm] = ridge_pred(X, p)
        Mte = np.mean([Tte[v] for v in K7], 0)
        Dte = np.concatenate([Tte[v] - Mte for v in K7[:-1]], -1)

        dk = StoredDet(st, f"cons.d{k}")
        mk_, sk_ = st[f"cons.d{k}.surf"]
        Bt = (dk.surface(Dte) - mk_) / sk_
        e_c = st[f"bstd.cons.d{k}.edges"]
        bt2 = shape_bin(e_c, Bt)
        zt2 = (Bt.min(1) - st[f"bstd.cons.d{k}.mu"][bt2]) / st[f"bstd.cons.d{k}.sd"][bt2]
        mz2, iz2 = st[f"bstd.cons.d{k}.zc"]
        cons_p.append((zt2 - mz2) / iz2)

        St = At + Bt
        jt = St.min(1)
        e_d = st[f"dz.d{k}.edges"]
        at_ = shape_bin(e_d, St)
        dt = ((jt - (At.min(1) + Bt.min(1)) - st[f"dz.d{k}.mu"][at_])
              / st[f"dz.d{k}.sd"][at_])
        md_, id_ = st[f"dz.d{k}.zc"]
        dstd_p.append((dt - md_) / id_)

    def slot(parts, tag):
        m, i = st[f"slot.{tag}.zc"]
        return (np.mean(parts, 0) - m) / i

    te7[:, KEYS.index("cnn")] = slot(cnn_p, "cnn")
    te7[:, KEYS.index("cons")] = slot(cons_p, "cons")
    T_ = np.concatenate([te7, slot(filt_p, "filt")[:, None], slot(dstd_p, "dstd")[:, None]], 1)
    w = st["weights"]
    assert T_.shape[1] == len(w), (T_.shape, w.shape)
    return T_ @ w, {"n_parts_filter": len(filt_p), "n_draws": ND, "weights": w.tolist()}


def main():
    out_dir, model_d, feat_dir, b1_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    RES = os.path.dirname(os.path.abspath(feat_dir))
    st = dict(np.load(os.path.join(model_d, "model.npz")))
    print(f"[*] model.npz: {len(st)} arrays", flush=True)

    B2 = F2.BLOCKS()

    def union(pref):
        m = np.zeros_like(B2["ps"])
        for k, v in B2.items():
            if k.startswith(pref) and not k.endswith("_all4"):
                m |= v
        return m

    masks = {"ps": B2["ps"], "pk": union("pk"), "pdf": union("pdf"), "mn": union("mn"),
             "mom": B2["mom"]}
    print("[*] block masks: " + "  ".join(f"{k}={int(v.sum())}" for k, v in masks.items()),
          flush=True)

    emb_te = np.load(os.path.join(RES, "bandH12a_test", "emb.npy")).astype(np.float64)
    f1te = np.load(os.path.join(RES, "feat_extract_test_s0", "feat_test.npy")).astype(np.float64)
    import features as F
    psm = np.array([n.startswith("logCl") for n in F.feature_names()])
    ps_te = f1te[..., psm]
    f2te = np.load(os.path.join(feat_dir, "f2_test.npy")).astype(np.float64)
    scat_te = np.load(os.path.join(RES, "scat_test_s0", "scat.npy")).astype(np.float64)
    b1te = np.load(os.path.join(b1_dir, "b1_test_g48x6.npy")).astype(np.float64)
    print(f"[*] test arrays  emb {emb_te.shape}  ps {ps_te.shape}  f2 {f2te.shape}  "
          f"scat {scat_te.shape}  b1 {b1te.shape}", flush=True)

    v, diag = test_score(st, emb_te, ps_te, f2te, scat_te, b1te, masks)
    ref = np.load(os.path.join(model_d, "scores_rebuilt.npy")).astype(np.float64)
    d = float(np.abs(v - ref).max())
    rel = d / max(float(np.abs(ref).max()), 1e-300)
    ok = d == 0.0
    print(f"[{'+' if ok else '!'}] BASE DEPLOY GATE: max|deploy - packaged| = {d:.3e} "
          f"(relative {rel:.3e}) — {'EXACT' if ok else 'MISMATCH'}", flush=True)

    # per-row purity: recompute a 777-row slice alone and demand the identical values
    idx = np.arange(777)
    v2, _ = test_score(st, emb_te[idx], ps_te[idx], f2te[idx], scat_te[idx], b1te[idx], masks)
    pure = bool(np.array_equal(v2, v[idx]))
    print(f"[{'+' if pure else '!'}] PER-ROW PURITY: scoring 777 rows alone reproduces their values "
          f"from the full pass = {pure}", flush=True)

    np.save(os.path.join(out_dir, "scores_basedeploy.npy"), v)
    np.savez(os.path.join(out_dir, "base_masks.npz"), **{k: m for k, m in masks.items()},
             ps68_f1mask=psm)
    json.dump({"n_store_arrays": len(st), "max_abs_diff_vs_packaged": d,
               "relative_diff": rel, "exact": ok, "per_row_pure": pure,
               "model_dir": model_d, **diag,
               "test_inputs": {"emb_te": "results/bandH12a_test/emb.npy",
                               "ps_te": "results/feat_extract_test_s0/feat_test.npy[logCl]",
                               "f2te": "results/feat2_extract_s0/f2_test.npy",
                               "scat_te": "results/scat_test_s0/scat.npy",
                               "b1te": "results/pdps2_blocks_s0/b1_test_g48x6.npy"},
               "note": ("The CNN checkpoint is NOT required: emb_te is persisted and the filter "
                        "directions are frozen as ps68.A / f2ps.d{k}.A.")},
              open(os.path.join(out_dir, "base_deploy.json"), "w"), indent=1)
    print("[+] wrote scores_basedeploy.npy + base_masks.npz + base_deploy.json", flush=True)
    assert pure, "a row's score depends on which other rows were scored with it (DQ-class)"
    assert ok, f"base deploy path does not reproduce the packaged vector (max|d|={d})"


if __name__ == "__main__":
    main()
