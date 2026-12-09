"""e588_offgrid.py OUT -- OFF-GRID insurance for the shipped package's profiled best9 BASE, measured honestly (09-28).

QUESTION.  Every live best9 column (b1, cnn, cons, coh; the matched filter through its argmin) is a MINIMUM over the 101
training cosmologies.  If the private holdout's InD maps come from cosmologies OFF that grid, their profiled minima inflate
(E215/E385: leave-own-cosmology-out q99.9 exceedance 4.5x nominal on the base).  E217 claimed that 204 interpolated
MIDPOINT models (3-nearest-neighbour edges; mean = average of means, covariance = average of covariances, inverted) cut it
to nominal -- but E217 dropped only the map's own GRID model and KEPT the midpoints built from it, i.e. half of the held-out
cosmology leaked back into the dense set.  E385 then called the repair "unavailable" from a random-K control that keeps the
map's own cosmology.  Neither measured the honest contrast.  This does, on the WHOLE FUSED PACKAGE (L050 build), in the
metric's own units, on the e572 labelled population (2424 held-out InD training maps, realizations 232..255, plus 13
departure arms built on those same maps, so every map's true cosmology is known = row // 24 within its arm).

VARIANTS of the base (all other legs held at their shipped on-grid values; fused = ood_L050 - base_ship + base_variant):
  ship        101 grid models (the shipped base; KNOWN ANSWER: equals the bundle's base.npy, rel < 1e-9)
  loo         101 minus the map's own cosmology (the off-grid simulation, E385 K=1)
  dense       101 + midpoints of the full-grid 3-NN graph (the deployable dense model set), column re-centred (below)
  loo_dense   honest: own cosmology AND every midpoint touching it removed; midpoints of the LOO grid's own 3-NN graph kept
  loo_leaky   E217's protocol: own cosmology removed, the full-grid midpoints (incl. those built from it) kept
The matched filter keeps its argmin over GRID models in every variant (own cosmology excluded in the loo* variants): its
direction projects out the cosmology response, so it is the least grid-fragile column (E385 lift 2.0) and it is not
densified here.  DENSE COLUMN RE-CENTRING (training-only): each densified column is affinely mapped so its median/IQR on
the on-grid 'none' rows equals the shipped column's (min over a superset lowers every value; the fused weights must see
the same scale).  The same affine is applied to loo_dense / loo_leaky and to the test set.
READS: per variant, fused TPR grid mean per departure family vs that variant's own 'none' null (InD and OoD both off-grid
for loo*), m_det/w_det over e580's detectable set; InD deep-tail exceedance of each variant's 'none' over the SHIPPED
'none' quantiles; the same on the base alone.  TEST: the dense arm on the public 10k (L050 output - base + base_dense),
swaps vs the L050 output, packaged for a server read of the public cost.
KNOWN ANSWERS (asserted): ship base == bundle base.npy on arms and on test (rel < 1e-9); ship fused L050 m_det/w_det ==
e580's L050 row (abs < 1e-9); loo on a planted row set with NO exclusion == ship exactly.
Gate 1: every model, midpoint and re-centring constant comes from TRAINING maps; each output is a per-map function.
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
import e309_blindspot as BS  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import features as F1  # noqa: E402
import steinband as SB  # noqa: E402

R = os.path.join(HERE, "results")
ASSETS = os.path.join(os.path.dirname(HERE), "submission_bundle", "assets")
LABELS = os.path.join(os.environ.get("LENSING_DATA_DIR", "data"), "label_newrealization.npy")
BUND = os.environ.get("JP_BUNDLE_RUN", "e572_bundle_s0")
SRUN = os.environ.get("JP_STEIN_RUN", "e577_labedge_s0")
EAGG = "e575_edgeagg_spe20_s0"
NETAGG = "e551_bandspe20agg_p6_s0"
E580 = "e580_mixgrid_spe20_s0"
TEST_RUN = os.environ.get("JP_TEST_RUN", "e517_pkgfull_edgeL050_s0")
NSH = 8
NPER = 24
MULT = 0.85
A_L050 = (0.25, 0.5, 0.25)
VARIANTS = ("ship", "loo", "dense", "loo_dense", "loo_leaky")
DENSE_COLS = ("b1", "cnn", "cons", "coh")


def load_five(feat_dir, n):
    f1 = np.load(os.path.join(feat_dir, "feat_test.npy")).astype(np.float64)[:n]
    psm = np.array([nm.startswith("logCl") for nm in F1.feature_names()])
    return dict(emb=np.load(os.path.join(feat_dir, "emb.npy")).astype(np.float64)[:n], ps=f1[..., psm],
                f2=np.load(os.path.join(feat_dir, "f2_test.npy")).astype(np.float64)[:n],
                scat=np.load(os.path.join(feat_dir, "scat.npy")).astype(np.float64)[:n],
                b1=np.load(os.path.join(feat_dir, "b1_test_g48x6.npy")).astype(np.float64)[:n])


def knn_pairs(cz, idx, k=3):
    """Undirected 3-nearest-neighbour edges among the grid points `idx` (global indices)."""
    sub = cz[idx]
    D = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
    nb = np.argsort(D, 1)[:, 1:k + 1]
    return sorted({(min(int(idx[i]), int(idx[j])), max(int(idx[i]), int(idx[j]))) for i in range(len(idx)) for j in nb[i]})


def surfaces(det, X, pairs, icov_mid):
    """(N, 101 + len(pairs)) chi2 surface: grid models exactly as StoredDet.surface, then the midpoint models."""
    grid = det.surface(X)
    if not pairs:
        return grid
    z = (np.asarray(X).reshape(-1, det.d) - det.mu0) / det.sd0
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    mm = 0.5 * (det.means[a] + det.means[b])
    out = np.empty((len(z), len(pairs)))
    for j in range(len(pairs)):
        dv = z - mm[j]
        out[:, j] = ((dv @ icov_mid[j]) * dv).sum(1)
    return np.concatenate([grid, out], 1)


def mid_icovs(det, pairs):
    covs = np.linalg.inv(det.icovs)
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    return np.linalg.inv(0.5 * (covs[a] + covs[b]))


def zfilt_excl(st, name, X, excl):
    """best9deploy.zfilt with the argmin over grid models EXCLUDING excl[row] (-1 = none)."""
    det = B9.StoredDet(st, name)
    keep = st[f"{name}.keep"].astype(bool)
    Xk = np.asarray(X)[..., keep]
    z = (Xk.reshape(-1, det.d) - det.mu0) / det.sd0
    S = det.surface(Xk)
    rows = np.where(excl >= 0)[0]
    S[rows, excl[rows]] = np.inf
    cs = S.argmin(1)
    dv = z - det.means[cs]
    ft = np.abs(np.einsum("nd,nd->n", dv, st[f"{name}.A"][cs]))
    m, i = st[f"{name}.zc"]
    return (ft - m) / i


def base_columns(st, arr, masks, own, allowed_fns, pairs_all):
    """-> {variant: T (N, 9)} for every variant in allowed_fns.  allowed_fns[v](M) -> (N, M) bool of usable models
    (columns 0..100 grid, 101.. = pairs_all midpoints) or None for the shipped all-grid set.  Filter excl from own."""
    n = len(arr["f2"])
    nd = int(np.asarray(st["nd"]).ravel()[0])
    M = 101 + len(pairs_all)
    masks_v = {v: f(M) for v, f in allowed_fns.items()}
    loo_rows = {v: (own if v.startswith("loo") else np.full(n, -1)) for v in allowed_fns}

    def mn(S, v):
        mk = masks_v[v]
        if mk is None:
            return S[:, :101].min(1)
        return np.where(mk, S, np.inf).min(1)

    cols = {v: {} for v in allowed_fns}
    det_b1 = B9.StoredDet(st, "b1")
    Sb1 = surfaces(det_b1, arr["b1"], pairs_all, mid_icovs(det_b1, pairs_all) if pairs_all else None)
    m_, i_ = st["b1.zc"]
    for v in allowed_fns:
        cols[v]["b1"] = (mn(Sb1, v) - m_) / i_
    del Sb1
    parts = {v: {"cnn": [], "cons": [], "coh": [], "filt": []} for v in allowed_fns}
    for v in allowed_fns:
        parts[v]["filt"].append(zfilt_excl(st, "ps68", arr["ps"], loo_rows[v]))
    for k in range(nd):
        mc, sc = st[f"cnn.d{k}.surf"]
        dc = B9.StoredDet(st, f"cnn.d{k}")
        At = (surfaces(dc, arr["emb"], pairs_all, mid_icovs(dc, pairs_all) if pairs_all else None) - mc) / sc
        Tte = {}
        for nm in B9.K7:
            p = tuple(st[f"ridge.d{k}.{nm}.{j}"] for j in range(4))
            X = {"scat": arr["scat"], "cnn12": arr["emb"]}.get(nm)
            Tte[nm] = B9.ridge_pred(arr["f2"][..., masks[nm]] if X is None else X, p)
        Mte = np.mean([Tte[x] for x in B9.K7], 0)
        Dte = np.concatenate([Tte[x] - Mte for x in B9.K7[:-1]], -1)
        mk_, sk_ = st[f"cons.d{k}.surf"]
        dk = B9.StoredDet(st, f"cons.d{k}")
        Bt = (surfaces(dk, Dte, pairs_all, mid_icovs(dk, pairs_all) if pairs_all else None) - mk_) / sk_
        ma, ia = st[f"cnnmin.d{k}.zc"]
        mb, ib = st[f"consmin.d{k}.zc"]
        mj, ij = st[f"slot.coh.d{k}.zc"]
        for v in allowed_fns:
            parts[v]["cnn"].append((mn(At, v) - ma) / ia)
            parts[v]["cons"].append((mn(Bt, v) - mb) / ib)
            parts[v]["coh"].append((mn(At + Bt, v) - mj) / ij)
            parts[v]["filt"].append(zfilt_excl(st, f"f2ps.d{k}", arr["f2"][..., masks["ps"]], loo_rows[v]))
        del At, Bt
    out = {}
    for v in allowed_fns:
        def slot(tag, key):
            m, i = st[f"slot.{tag}.zc"]
            return (np.mean(parts[v][key], 0) - m) / i
        te7 = np.zeros((n, len(B9.KEYS)))
        te7[:, B9.KEYS.index("b1")] = cols[v]["b1"]
        te7[:, B9.KEYS.index("cnn")] = slot("cnn", "cnn")
        te7[:, B9.KEYS.index("cons")] = slot("cons", "cons")
        out[v] = np.concatenate([te7, slot("filt", "filt")[:, None], slot("coh", "coh")[:, None]], 1)
    return out


COLIDX = {"b1": B9.KEYS.index("b1"), "cnn": B9.KEYS.index("cnn"), "cons": B9.KEYS.index("cons"), "coh": 8}


def med_iqr(x):
    return float(np.median(x)), float(max(np.subtract(*np.percentile(x, [75, 25])), 1e-12))


def main(out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    st = dict(np.load(os.path.join(ASSETS, "best9_model.npz"), allow_pickle=False))
    w = np.asarray(st["weights"], float)
    masks = B9.block_masks()
    cosmo = np.load(LABELS)[:, 0, :2]
    cz = (cosmo - cosmo.mean(0)) / cosmo.std(0)
    full = knn_pairs(cz, np.arange(101))
    loo_graph = {c: knn_pairs(cz, np.array([i for i in range(101) if i != c])) for c in range(101)}
    union = sorted(set(full).union(*[set(p) for p in loo_graph.values()]))
    pidx = {p: 101 + j for j, p in enumerate(union)}
    print(f"[*] grid 101 · full-graph midpoints {len(full)} · union over LOO graphs {len(union)}", flush=True)

    # ---------------- labelled population (e572 bundle, spe20 build) + the L050 Stein leg ----------------
    bund = os.path.join(R, BUND)
    index = json.load(open(os.path.join(os.environ.get("JP_ARMDIR", "e572_arms"), "index.json")))
    shards = [os.path.join(bund, f"shard_{k}") for k in range(NSH)]
    ns = [len(np.load(os.path.join(s, "base.npy"))) for s in shards]
    arrs = [load_five(os.path.join(s, "feat"), n) for s, n in zip(shards, ns)]
    arr = {k: np.concatenate([a[k] for a in arrs], 0) for k in arrs[0]}
    base_b = np.concatenate([np.load(os.path.join(s, "base.npy")) for s in shards]).astype(np.float64)
    ood = np.concatenate([np.load(os.path.join(s, "ood_scores.npy")) for s in shards]).astype(np.float64)
    stb = np.concatenate([np.load(os.path.join(s, "stein.npy")) for s in shards]).astype(np.float64)
    N = len(ood)
    rows = {x["tag"]: (x["row0"], x["row1"]) for x in index["arms"]}
    own = np.empty(N, dtype=np.int64)
    for t, (r0, r1) in rows.items():
        own[r0:r1] = (np.arange(r1 - r0) // NPER)
    assert own.max() == 100 and (np.bincount(own[rows["none"][0]:rows["none"][1]]) == NPER).all()
    # L050 Stein leg on the labelled maps (e580's recipe; KA below)
    e5 = json.load(open(os.path.join(R, EAGG, "e575.json")))
    wst = {k: float(v) for k, v in e5["w"].items()}
    Fr = np.load(os.path.join(R, EAGG, "fedge_ref.npy")).astype(np.float64)
    mu, sd = float(Fr[:, 0].mean()), float(Fr[:, 0].std())
    em = Fr[:, 1:].mean(0)
    C = np.cov(Fr[:, 1:], rowvar=False)
    C = C + 1e-9 * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    eL = np.linalg.cholesky(np.linalg.inv(C))
    spec = json.load(open(os.path.join(R, NETAGG, "stein_spec.json")))
    fb = np.concatenate([np.load(os.path.join(R, SRUN, f"fb_spe20_{k}.npy")) for k in range(NSH)])
    fe = np.concatenate([np.load(os.path.join(R, SRUN, f"fe_spe20_{k}.npy")) for k in range(NSH)])
    _, z1a, mixa = SB.SteinBandStream.stat_from(fb, spec)
    ka = {"lab_specmix_vs_bundle_maxrel": float(np.max(np.abs(mixa - stb)) / np.max(np.abs(stb)))}
    zga = np.abs(fe[:, 0] - mu) / sd
    zea = np.sqrt((((fe[:, 1:] - em) @ eL) ** 2).sum(1))
    e580 = json.load(open(os.path.join(R, E580, "e580.json")))
    cL = float(e580["test"]["L050"]["c"])
    st_l050 = cL * (A_L050[0] * wst["zg"] * zga + A_L050[1] * wst["zb1"] * z1a + A_L050[2] * wst["ze"] * zea)
    ood_l = ood - MULT * stb + MULT * st_l050
    rest = ood_l - base_b                                  # every non-base leg, shipped and on-grid

    def allowed(variant, own_rows):
        n = len(own_rows)

        def f(M):
            if variant == "ship":
                return None
            mk = np.zeros((n, M), dtype=bool)
            mk[:, :101] = True
            if variant == "loo":
                mk[np.arange(n), own_rows] = False
                mk[:, 101:] = False
                return mk
            if variant == "dense":
                for p in full:
                    mk[:, pidx[p]] = True
                return mk
            mk[np.arange(n), own_rows] = False
            for c in range(101):
                r = np.where(own_rows == c)[0]
                if not len(r):
                    continue
                keep = loo_graph[c] if variant == "loo_dense" else [p for p in full]
                cols = [pidx[p] for p in keep]
                mk[np.ix_(r, cols)] = True
            return mk
        return f

    fns = {v: allowed(v, own) for v in VARIANTS}
    T = base_columns(st, arr, masks, own, fns, union)
    base_v = {v: T[v] @ w for v in VARIANTS}
    ka["ship_base_vs_bundle_maxrel"] = float(np.max(np.abs(base_v["ship"] - base_b)) / np.max(np.abs(base_b)))
    print(f"[ka] {ka}", flush=True)
    assert ka["lab_specmix_vs_bundle_maxrel"] < 1e-9 and ka["ship_base_vs_bundle_maxrel"] < 1e-9, ka

    # dense re-centring: map each densified column's on-grid 'none' median/IQR onto the shipped column's
    r0, r1 = rows["none"]
    aff = {}
    for c in DENSE_COLS:
        j = COLIDX[c]
        ms, is_ = med_iqr(T["ship"][r0:r1, j])
        md, id_ = med_iqr(T["dense"][r0:r1, j])
        aff[c] = (ms, is_, md, id_)
    for v in ("dense", "loo_dense", "loo_leaky"):
        for c, (ms, is_, md, id_) in aff.items():
            j = COLIDX[c]
            T[v][:, j] = (T[v][:, j] - md) / id_ * is_ + ms
        base_v[v] = T[v] @ w

    # ---------------- reads ----------------
    tags = [t for t in rows if t != "none"]
    detect = list(e580["detectable"])
    res = {"n_pairs_full": len(full), "n_pairs_union": len(union), "affine": aff, "ka": ka, "variants": {}}
    fused = {v: ood_l + (base_v[v] - base_v["ship"]) for v in VARIANTS}   # ship == ood_l exactly
    del rest
    for v in VARIANTS:
        rec = {}
        for kind, sc in (("fused", fused[v]), ("base", base_v[v])):
            null = sc[r0:r1]
            tab = {t: float(BS.tpr_curve(sc[rows[t][0]:rows[t][1]], null)["grid_mean"]) for t in tags}
            ref_null = (fused["ship"] if kind == "fused" else base_v["ship"])[r0:r1]
            exc = {f"p{q}": float((null > np.percentile(ref_null, q)).mean()) for q in (95, 99, 99.9)}
            fgrid = np.array(BS.FPR)
            thr = np.quantile(ref_null, 1.0 - fgrid)
            exc["grid_ratio"] = float(np.mean([(null > x).mean() / f for x, f in zip(thr, fgrid)]))
            rec[kind] = {"table": tab, "m_det": float(np.mean([tab[t] for t in detect])),
                         "w_det": float(min(tab[t] for t in detect)), "ind_exceed_vs_ship": exc}
        res["variants"][v] = rec
        print(f"[{v:9s}] fused m_det {rec['fused']['m_det']:.4f} w_det {rec['fused']['w_det']:.4f} "
              f"InD>ship p99 {rec['fused']['ind_exceed_vs_ship']['p99']:.4f} p99.9 "
              f"{rec['fused']['ind_exceed_vs_ship']['p99.9']:.4f} grid {rec['fused']['ind_exceed_vs_ship']['grid_ratio']:.3f}"
              f" | base m_det {rec['base']['m_det']:.4f} p99.9 {rec['base']['ind_exceed_vs_ship']['p99.9']:.4f}",
              flush=True)
    ka["ship_fused_mdet_vs_e580"] = abs(res["variants"]["ship"]["fused"]["m_det"]
                                        - e580["table"]["L050"]["_mean_detectable"])
    ka["ship_fused_wdet_vs_e580"] = abs(res["variants"]["ship"]["fused"]["w_det"]
                                        - e580["table"]["L050"]["_worst_detectable"])
    assert ka["ship_fused_mdet_vs_e580"] < 1e-9 and ka["ship_fused_wdet_vs_e580"] < 1e-9, ka
    # the loss from going off-grid and the share densification recovers (fused m_det, w_det)
    for key in ("m_det", "w_det"):
        s, l, d = (res["variants"][v]["fused"][key] for v in ("ship", "loo", "loo_dense"))
        res[f"offgrid_loss_{key}"] = s - l
        res[f"dense_recovery_{key}"] = d - l
        res[f"dense_recovery_share_{key}"] = (d - l) / (s - l) if abs(s - l) > 1e-12 else None
    res["dense_cost_ongrid_mdet"] = res["variants"]["dense"]["fused"]["m_det"] - res["variants"]["ship"]["fused"]["m_det"]
    print(f"[*] off-grid loss m_det {res['offgrid_loss_m_det']:+.4f} w_det {res['offgrid_loss_w_det']:+.4f} · "
          f"dense recovers {res['dense_recovery_m_det']:+.4f} / {res['dense_recovery_w_det']:+.4f} · "
          f"on-grid dense cost {res['dense_cost_ongrid_mdet']:+.4f}", flush=True)

    # ---------------- public test: the deployable dense arm ----------------
    tdir = os.path.join(R, TEST_RUN, "pkgout")
    base_t = np.load(os.path.join(tdir, "base.npy")).astype(np.float64)
    ood_t = np.load(os.path.join(tdir, "ood_scores.npy")).astype(np.float64)
    arr_t = load_five(os.path.join(tdir, "feat"), len(base_t))
    own_t = np.zeros(len(base_t), dtype=np.int64)
    Tt = base_columns(st, arr_t, masks, own_t, {v: allowed(v, own_t) for v in ("ship", "dense")}, union)
    ka["test_ship_base_vs_pkgout_maxrel"] = float(np.max(np.abs(Tt["ship"] @ w - base_t)) / np.max(np.abs(base_t)))
    assert ka["test_ship_base_vs_pkgout_maxrel"] < 1e-9, ka
    for c, (ms, is_, md, id_) in aff.items():
        j = COLIDX[c]
        Tt["dense"][:, j] = (Tt["dense"][:, j] - md) / id_ * is_ + ms
    arm = ood_t + (Tt["dense"] @ w - Tt["ship"] @ w)
    assert np.isfinite(arm).all()
    res["test"] = {"swaps_vs_L050": {str(K): int(((R9.rank_desc(arm) < K) & (R9.rank_desc(ood_t) >= K)).sum())
                                     for K in R9.KS},
                   "rho_vs_L050": R9.spear(arm, ood_t),
                   "base_col_shift_median": {c: float(np.median(Tt["dense"][:, COLIDX[c]] - Tt["ship"][:, COLIDX[c]]))
                                             for c in DENSE_COLS}}
    print(f"[test] dense arm swaps vs L050 {res['test']['swaps_vs_L050']} rho {res['test']['rho_vs_L050']:.6f}",
          flush=True)
    np.save(os.path.join(out, "dense_L050.npy"), arm)
    res["ka_ok"] = 1.0
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e588.json"), "w"), indent=1)
    try:                                                                  # packaging is non-fatal
        rel = os.path.basename(out.rstrip("/"))
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R, f"dense_L050={rel}/dense_L050.npy"],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-1200:])
        print(f"[*] package_any rc={r.returncode}", flush=True)
    except Exception as e:
        print(f"[!] package_any raised {e!r}", flush=True)
    print(f"[+] done {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
