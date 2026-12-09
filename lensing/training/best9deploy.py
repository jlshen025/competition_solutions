"""best9deploy.py -- the `best9` / `joint2_add` base as a FUNCTION of five per-map arrays.

WHY.  `pkgfinal` (sub 929147) measured the shipped `recipe12` base at **-0.00733** against the
best9-based arms on the server, and that cost is paid on the PRIVATE final-eval artifact, which is
the one that decides.  The only thing standing between best9 and the deliverable was that
`jointprof.py` persisted score VECTORS instead of a model.  `jpsave.py` + the scope-gated hooks in
jointprof fix that; this file is the forward pass over what they record.

RELATION TO `basedeploy.py`.  That file is the same forward pass for recipe12, and recipe12 is
best9 PLUS a shape-conditioned (neff-binned) null scale on three slots.  The three differences,
each of which would silently rescale a load-bearing column if copied across:
  * NO `bstd.*` / `dz.*` binning -- best9 standardises each draw's min by ONE global (m, i) pair.
  * THE COHERENCE COLUMN IS THE JOINT MINIMUM ITSELF, `(At + Bt).min(1)`, standardised; recipe12
    ships the DIFFERENCE `jt - At.min - Bt.min`, shape-binned.  Different column, same slot.
  * NO per-cosmology `(fmu, fsd)` on the matched filter -- best9's `build_filter` takes |f| and one
    global standardisation.  Applying recipe12's would rescale the arm's HEAVIEST column (filter,
    w = 3.828).
Everything else -- the five input arrays, the block masks, the ridge views, `prep`/`filt` -- is
shared, and the helpers are re-inlined here rather than imported so the deploy bundle stays
numpy-only.

THE GATE is `max|d| == 0.0` against `scores_joint2_add.npy`.  No tolerance and no correlation: a
rho gate has passed three real failures in this family, and the whole reason this build is safe to
do at all is that no omitted constant can pass an exact one.

GATE 1 (per-map independence): every constant is TRAINING-fitted and read, never re-fitted; each
output row is a function of that row's own five feature vectors.  The one public-set-fitted object
is `weights` (9 numbers, declared).  `--purity` re-scores a 777-row slice ALONE and demands the
identical values.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features2 as F2                                               # noqa: E402
import deadcols as DC                                                # noqa: E402

KEYS = ["cnn", "ps", "prior", "cons", "oop5", "oopnu", "b1"]
K7 = ["ps", "pk", "pdf", "mn", "mom", "scat", "cnn12"]
DEAD = ("ps", "prior", "oop5", "oopnu")        # weight EXACTLY 0.0 in this arm (E233)
CHUNK = 2000                                   # matches altdir.prep's default; row-independent


def _lse(Z, tau):
    m = Z.max(1, keepdims=True)
    return m[:, 0] + tau * np.log(np.exp((Z - m) / tau).sum(1))


# 10-08: LABEL-FREE per-map column combiners (e724).  A store carrying `comb` (+ `comb_scale`) scores
# comb_scale * COMBS[comb](T) instead of T @ weights; absent `comb`, the weighted sum is unchanged.
COMBS = {"top3": lambda Z: np.sort(Z, 1)[:, -3:].mean(1),
         "lse4": lambda Z: _lse(Z, 4.0)}


class StoredDet:
    """A ChiSquareOoD rebuilt from persisted arrays alone.  use_logdet=False throughout this
    lineage, so there is deliberately no volume term and no polish branch."""

    def __init__(self, st, name):
        self.mu0, self.sd0 = st[f"{name}.mu0"], st[f"{name}.sd0"]
        self.means, self.icovs = st[f"{name}.means"], st[f"{name}.icovs"]
        self.d = int(self.mu0.shape[-1])

    def surface(self, X):
        z = (np.asarray(X).reshape(-1, self.d) - self.mu0) / self.sd0
        out = np.empty((len(z), self.means.shape[0]))
        for s in range(0, len(z), CHUNK):
            dv = z[s:s + CHUNK, None, :] - self.means[None]
            out[s:s + CHUNK] = np.einsum("nci,cij,ncj->nc", dv, self.icovs, dv)
        return out


def prep(det, X):
    """altdir.prep inlined: each map's argmin cosmology and its residual there."""
    z = (np.asarray(X).reshape(-1, det.d) - det.mu0) / det.sd0
    cs = np.empty(len(z), dtype=np.int64)
    for s in range(0, len(z), CHUNK):
        dv = z[s:s + CHUNK, None, :] - det.means[None]
        cs[s:s + CHUNK] = np.einsum("nci,cij,ncj->nc", dv, det.icovs, dv).argmin(1)
    return z - det.means[cs], cs


def ridge_pred(X, p):
    W, b, mu, sd = p
    return ((X - mu) / sd) @ W + b


def zfilt(st, name, Xte):
    """jointprof.build_filter's TEST branch: |score-test filter at the argmin cosmology|, then ONE
    global standardisation.  No per-cosmology (fmu, fsd) -- that is a recipe12-only correction."""
    det = StoredDet(st, name)
    keep = st[f"{name}.keep"].astype(bool)
    dv, cs = prep(det, np.asarray(Xte)[..., keep])
    ft = np.abs(np.einsum("nd,nd->n", dv, st[f"{name}.A"][cs]))
    m, i = st[f"{name}.zc"]
    return (ft - m) / i


def block_masks():
    B2 = F2.BLOCKS()

    def union(pref):
        m = np.zeros_like(B2["ps"])
        for k, v in B2.items():
            if k.startswith(pref) and not k.endswith("_all4"):
                m |= v
        return m

    return {"ps": B2["ps"], "pk": union("pk"), "pdf": union("pdf"), "mn": union("mn"),
            "mom": B2["mom"]}


def test_score(st, emb_te, ps_te, f2te, scat_te, b1te, masks, return_T=False):
    """The whole best9 base, test side only.  Returns (v, diagnostics).

    `return_T` additionally puts the (n, 9) COLUMN matrix in the diagnostics under "T".  It is the
    same object the fused weights multiply, and it is what lets a reference distribution be built
    for the columns THEMSELVES rather than for the fused score -- needed because jointprof's own
    held-out vectors average over the 8 noise draws OF THE HELD-OUT MAPS, while the deployed
    statistic averages over the 8 REFERENCES at fixed map noise (E325)."""
    nd = int(np.asarray(st["nd"]).ravel()[0])
    w = np.asarray(st["weights"], float)
    assert w.shape == (9,), w.shape
    dead_live = DC.present(st)   # 10-07 support fix: a store carrying `dead.*` arrays computes the 4 columns
    if not dead_live:
        for nm in DEAD:
            wv = float(w[KEYS.index(nm)])
            assert wv == 0.0, (f"column {nm} has weight {wv!r} but this store carries no `dead.*` arrays "
                               f"to compute it from test features -- rebuild it before shipping")
    n = len(f2te)
    te7 = np.zeros((n, len(KEYS)))

    m_, i_ = st["b1.zc"]
    te7[:, KEYS.index("b1")] = (StoredDet(st, "b1").surface(b1te).min(1) - m_) / i_

    filt_p = [zfilt(st, "ps68", ps_te)]
    cnn_p, cons_p, coh_p = [], [], []
    for k in range(nd):
        mc, sc = st[f"cnn.d{k}.surf"]
        At = (StoredDet(st, f"cnn.d{k}").surface(emb_te) - mc) / sc
        ma, ia = st[f"cnnmin.d{k}.zc"]
        cnn_p.append((At.min(1) - ma) / ia)

        filt_p.append(zfilt(st, f"f2ps.d{k}", f2te[..., masks["ps"]]))

        Tte = {}
        for nm in K7:
            p = tuple(st[f"ridge.d{k}.{nm}.{j}"] for j in range(4))
            X = {"scat": scat_te, "cnn12": emb_te}.get(nm)
            Tte[nm] = ridge_pred(f2te[..., masks[nm]] if X is None else X, p)
        Mte = np.mean([Tte[v] for v in K7], 0)
        Dte = np.concatenate([Tte[v] - Mte for v in K7[:-1]], -1)

        mk, sk = st[f"cons.d{k}.surf"]
        Bt = (StoredDet(st, f"cons.d{k}").surface(Dte) - mk) / sk
        mb, ib = st[f"consmin.d{k}.zc"]
        cons_p.append((Bt.min(1) - mb) / ib)

        mj, ij = st[f"slot.coh.d{k}.zc"]
        coh_p.append(((At + Bt).min(1) - mj) / ij)

    def slot(parts, tag):
        m, i = st[f"slot.{tag}.zc"]
        return (np.mean(parts, 0) - m) / i

    te7[:, KEYS.index("cnn")] = slot(cnn_p, "cnn")
    te7[:, KEYS.index("cons")] = slot(cons_p, "cons")
    if dead_live:
        dcols = DC.columns(st, emb_te, ps_te, f2te, scat_te, masks)
        for nm in DC.DEAD:
            te7[:, KEYS.index(nm)] = dcols[nm]
    T_ = np.concatenate([te7, slot(filt_p, "filt")[:, None], slot(coh_p, "coh")[:, None]], 1)
    assert T_.shape[1] == len(w), (T_.shape, w.shape)
    diag = {"n_draws": nd, "n_filter_parts": len(filt_p), "weights": w.tolist(),
            "lift": float(np.asarray(st["lift"]).ravel()[0])}
    if return_T:
        diag["T"] = T_
    if "comb" in st:
        name = str(np.asarray(st["comb"]).ravel()[0])
        cs = float(np.asarray(st["comb_scale"]).ravel()[0])
        diag["comb"], diag["comb_scale"] = name, cs
        return cs * COMBS[name](T_), diag
    return T_ @ w, diag


def main():
    out_dir, model_d = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    st = dict(np.load(os.path.join(model_d, "best9_model.npz"), allow_pickle=False))
    print(f"[*] best9_model.npz: {len(st)} arrays", flush=True)

    RES = os.environ.get("JP_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                "results"))
    feat_dir = os.environ.get("JP_FEATDIR", os.path.join(RES, "feat2_extract_s0"))
    b1_dir = os.environ.get("JP_B1DIR", os.path.join(RES, "pdps2_blocks_s0"))
    ref_path = os.environ.get("JP_REF", os.path.join(RES, "e253_hinge_compose_s0",
                                                     "scores_joint2_add.npy"))

    import features as F
    f1te = np.load(os.path.join(RES, "feat_extract_test_s0", "feat_test.npy")).astype(np.float64)
    psm = np.array([nm.startswith("logCl") for nm in F.feature_names()])
    arrays = dict(
        emb_te=np.load(os.path.join(RES, "bandH12a_test", "emb.npy")).astype(np.float64),
        ps_te=f1te[..., psm],
        f2te=np.load(os.path.join(feat_dir, "f2_test.npy")).astype(np.float64),
        scat_te=np.load(os.path.join(RES, "scat_test_s0", "scat.npy")).astype(np.float64),
        b1te=np.load(os.path.join(b1_dir, "b1_test_g48x6.npy")).astype(np.float64),
    )
    print("[*] test arrays  " + "  ".join(f"{k} {v.shape}" for k, v in arrays.items()), flush=True)
    masks = block_masks()
    print("[*] block masks: " + "  ".join(f"{k}={int(v.sum())}" for k, v in masks.items()),
          flush=True)

    v, diag = test_score(st, arrays["emb_te"], arrays["ps_te"], arrays["f2te"],
                         arrays["scat_te"], arrays["b1te"], masks)

    ref = np.load(ref_path).astype(np.float64)
    assert ref.shape == v.shape, (ref.shape, v.shape)
    d = float(np.abs(v - ref).max())
    rel = d / max(float(np.abs(ref).max()), 1e-300)
    ok = bool(d == 0.0)
    same_order = bool(np.array_equal(np.argsort(v), np.argsort(ref)))
    print(f"[{'+' if ok else '!'}] BEST9 DEPLOY GATE: max|deploy - jointprof| = {d:.3e} "
          f"(relative {rel:.3e}) argsort identical {same_order} -- "
          f"{'EXACT' if ok else 'MISMATCH'}", flush=True)

    idx = np.arange(777)
    v2, _ = test_score(st, arrays["emb_te"][idx], arrays["ps_te"][idx], arrays["f2te"][idx],
                       arrays["scat_te"][idx], arrays["b1te"][idx], masks)
    pure = bool(np.array_equal(v2, v[idx]))
    print(f"[{'+' if pure else '!'}] PER-ROW PURITY: 777 rows scored alone reproduce their values "
          f"from the full pass = {pure}", flush=True)

    # The internal reference the store carries, so a future run can self-check with no cache.
    d_self = float(np.abs(v - np.asarray(st["scores_ref"], float)).max())
    print(f"[*] vs the store's own scores_ref: max|d| = {d_self:.3e}", flush=True)

    # ---- CONTROL 1 (NO-OP / INERTNESS).  `scores_ref` was produced by the jointprof run that
    # carries the jpsave hooks; `ref` by the run that predates them (A141's cached vector).  If
    # the hooks perturbed anything -- an extra RNG draw, a mutated array, a reordered op -- this
    # is where it shows.  It is the only evidence that the edits are inert, and it must be EXACT.
    d_inert = float(np.abs(np.asarray(st["scores_ref"], float) - ref).max())
    inert = bool(d_inert == 0.0)
    print(f"[{'+' if inert else '!'}] CONTROL inertness: instrumented jointprof vs the pre-edit "
          f"cached vector max|d| = {d_inert:.3e} -- {'INERT' if inert else 'THE HOOKS CHANGED IT'}",
          flush=True)

    # ---- CONTROL 2 (POSITIVE / PLANTED EFFECT).  A gate that cannot FAIL is a dead pipeline, not
    # a null.  Push a 1e-9 relative perturbation into ONE stored constant of the heaviest column
    # (filter, w = 3.828) and demand the gate sees it.  If this returns 0.0, the exact match above
    # means nothing -- the path is ignoring the store.
    st_bad = dict(st)
    st_bad["f2ps.d0.A"] = st["f2ps.d0.A"] * (1.0 + 1e-9)
    v_bad, _ = test_score(st_bad, arrays["emb_te"], arrays["ps_te"], arrays["f2te"],
                          arrays["scat_te"], arrays["b1te"], masks)
    d_bad = float(np.abs(v_bad - v).max())
    caught = bool(d_bad > 0.0)
    print(f"[{'+' if caught else '!'}] CONTROL planted: a 1e-9 relative nudge to f2ps.d0.A moves "
          f"the score by {d_bad:.3e} -- {'THE GATE IS LIVE' if caught else 'THE GATE IS BLIND'}",
          flush=True)

    np.save(os.path.join(out_dir, "scores_best9deploy.npy"), v)
    json.dump({"n_store_arrays": len(st), "max_abs_diff_vs_jointprof": d, "relative_diff": rel,
               "exact": ok, "argsort_identical": same_order, "per_row_pure": pure,
               "max_abs_diff_vs_store_ref": d_self, "model_dir": model_d, "ref": ref_path,
               "n": int(len(v)), "ctl_inert_max_abs_diff": d_inert, "ctl_inert_pass": inert,
               "ctl_planted_max_abs_diff": d_bad, "ctl_planted_pass": caught, **diag},
              open(os.path.join(out_dir, "best9_deploy.json"), "w"), indent=1)
    print("[+] wrote scores_best9deploy.npy + best9_deploy.json", flush=True)
    assert caught, "the gate cannot see a perturbed stored constant -- it is not reading the store"
    assert inert, f"the jpsave hooks changed jointprof's own output (max|d|={d_inert})"
    assert pure, "a row's score depends on which other rows were scored with it (DQ-class)"
    assert ok, f"best9 deploy path does not reproduce the jointprof vector (max|d|={d})"


if __name__ == "__main__":
    main()
