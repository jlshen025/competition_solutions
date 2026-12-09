"""E174 — each feature block currently picks its OWN best cosmology.  Make them share one.

THE ARGUMENT (blinded cross-lab consult, 09-13, then checked against the register).  Every
per-cosmology block is scored as min over the 101 training cosmologies, and the blocks are combined
AFTER that minimisation.  So the deployed statistic is

    SUM_b  min_theta  chi2_b(theta)        and not        min_theta  SUM_b  chi2_b(theta),

and the first is always <= the second.  Each block is free to explain the map with a DIFFERENT
cosmology.  But the documented generator says one theta produces the power spectrum, the
non-Gaussian morphology and the learned representation TOGETHER, so a map that needs different
thetas to explain different blocks is exactly what OoD should look like.  The deployed system
throws that away and recovers only a shadow of it through the disagreement stream, which compares
7 point ESTIMATES rather than the likelihood surfaces.

WHY THIS IS NOT ALREADY DEAD IN THE REGISTER.  E148 killed a full-rank JOINT COVARIANCE over
concatenated blocks -- that is about cross-block correlation, and it is a different object.  E11
closed how the 101 Gaussians combine WITHIN one block.  Neither tested a shared ARGMIN across
blocks at block-diagonal covariance, which is what the generator actually licenses.

THE NULL, and it is exact.  Sum the blocks' chi2 surfaces after PERMUTING the cosmology axis of one
of them, so the blocks no longer agree on which cosmology is which.  That destroys precisely the
shared-theta structure the joint profile exploits and changes nothing else -- same surfaces, same
dimensions, same scaling, same minimisation.  If the permuted version scores as well, the gain is
not coming from theta agreement and the lever is dead.

ARMS (8 streams / 8 parameters; the joint stream REPLACES the blocks it absorbs)
  base            CONTROL = cf_m7, must reproduce OOR ~0.784
  joint2          shared-theta profile over {cnn, cons}
  joint3          shared-theta profile over {cnn, cons, ps}
  joint2_perm     THE NULL for joint2
  joint3_perm     THE NULL for joint3
  joint2_add      the joint stream ADDED alongside the separate blocks rather than replacing them

Block chi2 surfaces are standardised by their HELD-OUT TRAINING mean and sd before summing, so the
sum is not dominated by whichever block has the most dimensions.  Every constant is training-side.

PRE-REGISTERED READ, fixed before any number exists:
  · joint - joint_perm > +0.010 with out-of-half >=5/6 confirms that SHARING THETA is what pays;
  · joint above the cf_m7 base by more than max(+0.010, the perm null) promotes it;
  · joint ~= joint_perm closes the lever for zero slots, whatever the absolute numbers look like.

GATE 1: every null, surface, standardisation and weight is fitted on TRAINING maps only.
"""
import json, os, sys
import numpy as np

from predict_band import FIT_HI, LABELS, RES, zc
import features as F
import features2 as F2
import dimswap as DS
import tmshape as TM
from profshape2 import ridge_fit, ridge_pred
from pricing import three, MBAR, ANCHOR
from pricing2 import SUBSETS, NREF, nll_chunked
from optw import A_vec, optimise
from nullfix import stream
import altdir as AD
from ood import ChiSquareOoD
from jpsave import STORE as JPS      # INERT unless JP_SAVE names a directory

KEYS = ["cnn", "ps", "prior", "cons", "oop5", "oopnu", "b1"]
WARM = np.array([1.13, 1.67, 0.0, 3.23, 0.69, 0.80, 0.73])
NT, ND = 5, 8
K7 = ["ps", "pk", "pdf", "mn", "mom", "scat", "cnn12"]
V5 = ["ps", "pk", "pdf", "mn", "mom"]


def regroup(X, seed):
    Y = X.copy()
    f = X[:, :FIT_HI].reshape(-1, X.shape[-1])
    p = np.random.default_rng(seed).permutation(len(f))
    Y[:, :FIT_HI] = f[p].reshape(X.shape[0], FIT_HI, X.shape[-1])
    return Y


def main():
    out_dir, feat_dir, b1_dir, ckpt, cache_dir, draw_root = sys.argv[1:7]
    os.makedirs(out_dir, exist_ok=True)
    lab = np.load(LABELS)
    cosmo = lab[:, 0, :2]
    Y = lab[:, :FIT_HI, :NT].reshape(-1, NT)
    R = AD.extract(cache_dir, ckpt)
    C = TM.components(feat_dir)
    emb_tr, emb_te, _ = C["SRC"]["cnn"]
    ps_tr, ps_te, _ = C["SRC"]["ps"]
    dtr, dte, _ = C["SRC"]["cons"]
    d = emb_tr.shape[-1]
    rng0 = np.random.default_rng(0)

    def theta_streams(embk, THtr, THte):
        """prior / oop5 / oopnu for one draw, built exactly as the deployed pipeline does."""
        out = {}
        _, detk = three(embk, emb_te, 0.3, cosmo)
        gg = lambda X: DS.kde_nll(
            cosmo, cosmo[DS.qmat(detk, np.asarray(X).reshape(-1, d)).argmin(1)])
        ho = gg(embk[:, FIT_HI:])
        m, i = zc(ho)
        out["prior"] = ((gg(emb_te) - m) / i, (ho - m) / i)
        ttr = np.mean([THtr[v] for v in K7], 0)
        tte = np.mean([THte[v] for v in K7], 0)
        tfit = ttr[:, :FIT_HI].reshape(-1, NT)
        tho = ttr[:, FIT_HI:].reshape(-1, NT)
        ridx = rng0.choice(len(tfit), size=min(NREF, len(tfit)), replace=False)
        for nm in ("oop5", "oopnu"):
            cols = SUBSETS[nm]
            ref = tfit[np.ix_(ridx, cols)]
            bw = ref.std(0) * len(ref) ** (-1.0 / (4 + len(cols))) * 1.2
            h = nll_chunked(ref, tho[:, cols], bw)
            m, i = zc(h)
            out[nm] = ((nll_chunked(ref, tte[:, cols], bw) - m) / i, (h - m) / i)
        return out

    # ---------- the deployed 7-stream base, unchanged ----------
    FIX = {}
    _, det_cnn = three(emb_tr, emb_te, 0.3, cosmo)
    g = lambda X: DS.kde_nll(
        cosmo, cosmo[DS.qmat(det_cnn, np.asarray(X).reshape(-1, d)).argmin(1)])
    p_ho = g(emb_tr[:, FIT_HI:])
    mp, ip = zc(p_ho)
    FIX["prior"] = {"te": (g(emb_te) - mp) / ip, "ho": (p_ho - mp) / ip}
    TH_tr, TH_te = C["TH_tr"], C["TH_te"]
    th_tr = np.mean([TH_tr[v] for v in C["K7"]], 0)
    th_te = np.mean([TH_te[v] for v in C["K7"]], 0)
    th_fit = th_tr[:, :FIT_HI].reshape(-1, NT)
    th_ho = th_tr[:, FIT_HI:].reshape(-1, NT)
    ridx0 = np.random.default_rng(0).choice(len(th_fit), size=min(NREF, len(th_fit)),
                                            replace=False)
    for nm in ("oop5", "oopnu"):
        cols = SUBSETS[nm]
        ref = th_fit[np.ix_(ridx0, cols)]
        bw = ref.std(0) * len(ref) ** (-1.0 / (4 + len(cols))) * 1.2
        ho = nll_chunked(ref, th_ho[:, cols], bw)
        m, i = zc(ho)
        FIX[nm] = {"te": (nll_chunked(ref, th_te[:, cols], bw) - m) / i, "ho": (ho - m) / i}
    b1tr = np.load(os.path.join(b1_dir, "b1_train_g48x6.npy"))
    b1te = np.load(os.path.join(b1_dir, "b1_test_g48x6.npy"))
    S = dict(FIX)
    S["cnn"] = stream(emb_tr, emb_te, cosmo, 0.0, use_logdet=False)
    S["cons"] = stream(dtr, dte, cosmo, 0.0, use_logdet=False)
    S["ps"] = stream(ps_tr, ps_te, cosmo, 0.3, use_logdet=False)
    S["b1"] = stream(b1tr, b1te, cosmo, 0.3, use_logdet=False)
    JPS.det("b1", S["b1"]["det"]); JPS.zc("b1", *S["b1"]["zc"])
    TE7 = np.stack([S[k]["te"] for k in KEYS], 1)
    HO7 = np.stack([S[k]["ho"] for k in KEYS], 1)

    a = dict(FIX)
    a["cnn"] = three(emb_tr, emb_te, 0.3, cosmo)[0]
    a["cons"] = three(dtr, dte, 0.0, cosmo)[0]
    a["ps"] = three(ps_tr, ps_te, 0.3, cosmo)[0]
    a["b1"] = three(b1tr, b1te, 0.3, cosmo)[0]
    TEa = np.stack([a[k]["te"] for k in KEYS], 1)
    HOa = np.stack([a[k]["ho"] for k in KEYS], 1)
    anc, hw = {}, np.array([0.5, 0.5, 1.0, 2.0, 0, 0, 0.0])
    for nm, W in (("W0", 0.0), ("W1p5", 1.5), ("W2", 2.0), ("W3", 3.0)):
        w = hw.copy()
        w[3] = W
        anc[nm] = A_vec(TEa @ w, HOa @ w)
    anc["SOLO_cons"] = A_vec(a["cons"]["te"], a["cons"]["ho"])
    names = [n for n in ANCHOR if n in anc]
    s_ = np.array([ANCHOR[n] for n in names])
    u = s_ - MBAR
    pi = float((u * (np.array([anc[n] for n in names]) - MBAR)).sum() / (u * u).sum())
    price = lambda x: float((x - (1 - pi) * MBAR) / pi)
    print(f"[*] pi={pi:.4f}   deployed-weight control {price(anc['W2']):.5f}", flush=True)

    psm = np.array([n.startswith("logCl") for n in F.feature_names()])
    base_f = {b: R[f"none__{b}"] for b in ("f1", "f2")}
    B2 = F2.BLOCKS()

    def build_filter(Xtr0, Xte0, mask, raw_full, shrink, eig, project=False,
                     mode="abs", rec=None):
        sd = Xtr0[:, :FIT_HI].reshape(-1, Xtr0.shape[-1]).std(0)
        keep = sd > 1e-12
        Xtr, Xte = Xtr0[..., keep], Xte0[..., keep]
        det = ChiSquareOoD(shrink=shrink, use_logdet=False, eig_floor=eig).fit(
            Xtr[:, :FIT_HI], cosmo)
        G = AD.resp_dirs(Xtr, lab)
        raw = (raw_full if mask is None else raw_full[mask])[keep]
        A = AD.filters(det, np.tile(raw, (len(cosmo), 1)), G, project)
        dv_te, cs_te = AD.prep(det, Xte)
        dv_ho, cs_ho = AD.prep(det, Xtr[:, FIT_HI:])
        fte, fho = AD.filt(dv_te, cs_te, A), AD.filt(dv_ho, cs_ho, A)
        if mode == "abs":
            te, ho = np.abs(fte), np.abs(fho)
        elif mode == "pos":
            te, ho = fte, fho
        elif mode == "neg":
            te, ho = -fte, -fho
        else:
            raise ValueError(mode)
        m, i = zc(ho)
        if rec is not None:
            assert mode == "abs" and not project, (rec, mode, project)
            JPS.filt(rec, det, keep, A, m, i)
        return (te - m) / i, (ho - m) / i

    def build_filters_multi(Xtr0, Xte0, raws, shrink, eig):
        """E243: MANY DIRECTIONS through ONE detector.

        build_filter re-fits the per-cosmology detector and re-runs AD.prep for every direction,
        and both are identical across directions -- they are ~95% of the cost.  Here the detector,
        the argmin cosmologies and the residuals are computed once per (block, draw) and every
        direction reuses them.  Returns {name: (te, ho)} standardised exactly as build_filter
        does, so a single-direction call here is bit-identical to build_filter(mode="abs") at the
        same (shrink, eig) -- which is the reproduction control the E243 block asserts.
        `raws` values must ALREADY be restricted to the block."""
        sd_ = Xtr0[:, :FIT_HI].reshape(-1, Xtr0.shape[-1]).std(0)
        keep_ = sd_ > 1e-12
        Xtr, Xte = Xtr0[..., keep_], Xte0[..., keep_]
        det_ = ChiSquareOoD(shrink=shrink, use_logdet=False, eig_floor=eig).fit(
            Xtr[:, :FIT_HI], cosmo)
        G_ = AD.resp_dirs(Xtr, lab)
        dvt_, cst_ = AD.prep(det_, Xte)
        dvh_, csh_ = AD.prep(det_, Xtr[:, FIT_HI:])
        out_ = {}
        for nm_, raw_ in raws.items():
            A_ = AD.filters(det_, np.tile(np.asarray(raw_)[keep_], (len(cosmo), 1)), G_, False)
            te_ = np.abs(AD.filt(dvt_, cst_, A_))
            ho_ = np.abs(AD.filt(dvh_, csh_, A_))
            m_, i_ = zc(ho_)
            out_[nm_] = ((te_ - m_) / i_, (ho_ - m_) / i_)
        return out_

    PS68 = build_filter(ps_tr, ps_te, psm, (R["smoothA__f1"] - base_f["f1"]).mean(0), 0.3, 0.0,
                        rec="ps68")
    f2te = np.load(os.path.join(feat_dir, "f2_test.npy")).astype(np.float64)
    f2te_ps = f2te[..., B2["ps"]]
    raw_sharp = (R["sharpen__f2"] - base_f["f2"]).mean(0)[B2["ps"]]
    scat_te = np.load(f"{RES}/scat_test_s0/scat.npy").astype(np.float64)

    def union(pref):
        m = np.zeros_like(B2["ps"])
        for k, v in B2.items():
            if k.startswith(pref) and not k.endswith("_all4"):
                m |= v
        return m
    UN = {"ps": B2["ps"], "pk": union("pk"), "pdf": union("pdf"),
          "mn": union("mn"), "mom": B2["mom"]}

    from profshape2 import qmat

    # ---- E243 SETUP: a matched filter in the NON-GAUSSIAN bank blocks. -------------------------
    # E233 put the PS-space matched filter at weight 3.83 and -0.045 OOR -- more than cnn and coh
    # combined -- while the OMNIBUS chi2 on the same 68 power-spectrum features is one of the
    # weakest streams in the project (server 0.22245).  Targeting beats omnibus in THAT space by a
    # wide margin.  The non-Gaussian bank has never been asked the targeted question at all: its
    # omnibus chi2 is 0.26603 on the server and every use of it since has been omnibus (E159's
    # plain block streams, the ridge views inside `cons`).  The mechanism is published, not
    # invented here: baryonic feedback suppresses lensing PEAK COUNTS 5-30% at fixed kappa
    # (FLAMINGO), i.e. the peak/PDF response to a feedback-like radial multiplier is NOT parallel
    # to the (Om, S8) response the way the C_l response is -- exactly the asymmetry E241 measured
    # in the opposite direction for the CNN embedding, whose 64-d space IS a cosmology coordinate
    # and where the same filter LOST 0.009.
    # CONTROLS: (i) block `ps` with direction `sharpen` must reproduce the DEPLOYED SHARP column
    # exactly -- same detector, same params, so any drift is a harness bug; (ii) `none` is the
    # null direction (response of the unperturbed variant to itself = 0) and sets the floor;
    # (iii) four PERMUTED directions per block -- the same multiset of per-feature response
    # components in a random arrangement -- are the random pool the selection-inflation rule
    # requires (E154 kept 80% of a 7x-separated gain, E155 kept NONE of a 1.8x one).
    BK_ON = os.environ.get("JP_BANK", "") == "1"
    BK_BLOCKS = ["ps", "pk", "pdf", "mn", "mom", "scat"]
    BK_PHYS = ["smoothA", "sharpen", "nl", "peakcut", "none"]
    BK_NRAND = 4
    BK_RAWS, BK_COLS = {}, {}
    if BK_ON:
        _bkbase = {b_: R[f"none__{b_}"] for b_ in ("f2", "sc")}
        _bkrng = np.random.default_rng(20260914)
        for _bb in BK_BLOCKS:
            _src = "sc" if _bb == "scat" else "f2"
            _msk = None if _bb == "scat" else (B2["ps"] if _bb == "ps" else UN[_bb])
            _d = {}
            for _dd in BK_PHYS:
                _v = (R[f"{_dd}__{_src}"] - _bkbase[_src]).mean(0)
                _d[_dd] = _v if _msk is None else _v[_msk]
            _ref = _d["smoothA"]
            for _j in range(BK_NRAND):
                _d[f"rand{_j}"] = _bkrng.permutation(_ref) * _bkrng.choice([-1.0, 1.0], len(_ref))
            BK_RAWS[_bb] = _d
            BK_COLS.update({(_bb, k_): [] for k_ in _d})
            print(f"[*] E243 block {_bb}: dim={len(_ref)}, {len(_d)} directions", flush=True)

    F2M = [np.load(os.path.join(draw_root, f"m{k}", "f2_train.npy")).astype(np.float64)
           for k in range(ND)]
    EMBM = [np.load(os.path.join(draw_root, f"m{k}", "emb.npy")).astype(np.float64)
            for k in range(ND)]
    SCM = [np.load(os.path.join(draw_root, f"m{k}", "scat.npy")).astype(np.float64)
           for k in range(ND)]
    raw_sharp = (R["sharpen__f2"] - base_f["f2"]).mean(0)[B2["ps"]]

    def surfaces(det, Xte, Xho, rec=None):
        """(te, ho) per-cosmology chi2 surfaces, standardised by HELD-OUT TRAINING stats."""
        qt = qmat(det, np.asarray(Xte).reshape(-1, Xte.shape[-1]), False)
        qh = qmat(det, np.asarray(Xho).reshape(-1, Xho.shape[-1]), False)
        m, s = qh.mean(), qh.std()
        if rec is not None:
            JPS.put(f"{rec}.surf", np.array([float(m), float(s)], float))
        return (qt - m) / s, (qh - m) / s

    Q = {b: {"te": [], "ho": []} for b in ("cnn", "cons", "ps")}
    SHARP, CONS_STREAM, CNN_STREAM = [], [], []
    for k in range(ND):
        dcnn = ChiSquareOoD(shrink=0.0, use_logdet=False, eig_floor=0.0).fit(
            EMBM[k][:, :FIT_HI], cosmo)
        qt, qh = surfaces(dcnn, emb_te, EMBM[k][:, FIT_HI:], rec=f"cnn.d{k}")
        Q["cnn"]["te"].append(qt); Q["cnn"]["ho"].append(qh)
        m_, i_ = zc(qh.min(1)); CNN_STREAM.append(((qt.min(1) - m_) / i_, (qh.min(1) - m_) / i_))
        JPS.det(f"cnn.d{k}", dcnn); JPS.zc(f"cnnmin.d{k}", m_, i_)

        Ttr, Tte = {}, {}
        srcs = [(nm, F2M[k][..., msk], f2te[..., msk]) for nm, msk in UN.items()]
        srcs += [("scat", SCM[k], scat_te), ("cnn12", EMBM[k], emb_te)]
        for nm, Xtr, Xte_ in srcs:
            p = ridge_fit(Xtr[:, :FIT_HI].reshape(-1, Xtr.shape[-1]), Y)
            Ttr[nm] = ridge_pred(Xtr.reshape(-1, Xtr.shape[-1]), p).reshape(
                Xtr.shape[0], Xtr.shape[1], NT)
            Tte[nm] = ridge_pred(Xte_, p)
            JPS.ridge(f"ridge.d{k}.{nm}", p)
        Mtr = np.mean([Ttr[v] for v in K7], 0); Mte = np.mean([Tte[v] for v in K7], 0)
        Dtr = np.concatenate([Ttr[v] - Mtr for v in K7[:-1]], -1)
        Dte = np.concatenate([Tte[v] - Mte for v in K7[:-1]], -1)
        dcons = ChiSquareOoD(shrink=0.0, use_logdet=False, eig_floor=0.0).fit(
            Dtr[:, :FIT_HI], cosmo)
        qt, qh = surfaces(dcons, Dte, Dtr[:, FIT_HI:], rec=f"cons.d{k}")
        Q["cons"]["te"].append(qt); Q["cons"]["ho"].append(qh)
        m_, i_ = zc(qh.min(1)); CONS_STREAM.append(((qt.min(1) - m_) / i_, (qh.min(1) - m_) / i_))
        JPS.det(f"cons.d{k}", dcons); JPS.zc(f"consmin.d{k}", m_, i_)

        Xp = F2M[k][..., B2["ps"]]
        sdp = Xp[:, :FIT_HI].reshape(-1, Xp.shape[-1]).std(0); kp = sdp > 1e-12
        dps = ChiSquareOoD(shrink=0.3, use_logdet=False, eig_floor=1e-6).fit(
            Xp[:, :FIT_HI][..., kp], cosmo)
        qt, qh = surfaces(dps, f2te[..., B2["ps"]][..., kp], Xp[:, FIT_HI:][..., kp])
        Q["ps"]["te"].append(qt); Q["ps"]["ho"].append(qh)
        SHARP.append(build_filter(Xp, f2te[..., B2["ps"]], None, raw_sharp, 0.3, 1e-6,
                                  rec=f"f2ps.d{k}"))
        if BK_ON:
            for _bb in BK_BLOCKS:
                if _bb == "scat":
                    _Xtr, _Xte = SCM[k], scat_te
                else:
                    _m2 = B2["ps"] if _bb == "ps" else UN[_bb]
                    _Xtr, _Xte = F2M[k][..., _m2], f2te[..., _m2]
                _got = build_filters_multi(_Xtr, _Xte, BK_RAWS[_bb], 0.3, 1e-6)
                for k_, v_ in _got.items():
                    BK_COLS[(_bb, k_)].append(v_)
            print(f"[+] draw {k}: bank filters built", flush=True)
        print(f"[+] draw {k}: surfaces + filter built", flush=True)
    del F2M, EMBM, SCM

    def avg(parts, rec=None):
        te = np.mean([p[0] for p in parts], 0); ho = np.mean([p[1] for p in parts], 0)
        m, i = zc(ho)
        if rec is not None:
            JPS.zc(rec, m, i)
        return (te - m) / i, (ho - m) / i

    perm = np.random.default_rng(4321).permutation(len(cosmo))

    def joint(blocks, permute=False, rec=None):
        out = []
        for k in range(ND):
            st = np.zeros_like(Q[blocks[0]]["te"][k]); sh = np.zeros_like(Q[blocks[0]]["ho"][k])
            for bi, b in enumerate(blocks):
                idx = perm if (permute and bi > 0) else np.arange(len(cosmo))
                st = st + Q[b]["te"][k][:, idx]; sh = sh + Q[b]["ho"][k][:, idx]
            m, i = zc(sh.min(1))
            if rec is not None:
                JPS.zc(f"{rec}.d{k}", m, i)
            out.append(((st.min(1) - m) / i, (sh.min(1) - m) / i))
        return avg(out, rec=rec)

    FILT = avg([PS68] + SHARP, rec="slot.filt")
    cE, csE = avg(CNN_STREAM, rec="slot.cnn"), avg(CONS_STREAM, rec="slot.cons")

    nho, ncos = HO7.shape[0], len(cosmo)
    rc = np.repeat(np.arange(ncos), nho // ncos)

    def evaluate(T_, H_, w0_=None):
        w0 = w0_ if w0_ is not None else np.append(WARM, [1.0] * (T_.shape[1] - 7))
        w, ga = optimise(T_, H_, w0, None, iters=6, grid=9)
        oos, oor = [], []
        for rep in range(3):
            pm = np.random.default_rng(500 + rep).permutation(10000)
            Hh = [pm[:5000], pm[5000:]]
            for f in (0, 1):
                w2, _ = optimise(T_, H_, w0, Hh[f], iters=6, grid=9)
                oos.append(price(A_vec(T_ @ w2, H_ @ w2, Hh[1 - f])))
        for rep in range(4):
            pm = np.random.default_rng(900 + rep).permutation(ncos)
            HALF = [np.isin(rc, pm[:ncos // 2]), np.isin(rc, pm[ncos // 2:])]
            for f in (0, 1):
                w2, _ = optimise(T_, H_[HALF[f]], w0, None, iters=6, grid=9)
                oor.append(price(A_vec(T_ @ w2, H_[HALF[1 - f]] @ w2)))
        # ---- E247: the IN-DISTRIBUTION CALIBRATION this instrument has never made. -------------
        # A_vec reads the TEST exceedance at thresholds taken from a reference HALF (1212 maps).
        # The E127 relation A = pi*Score + (1-pi)*mbar assumes in-distribution TEST maps exceed
        # those thresholds at exactly the nominal grid rate mbar = 0.01266 -- which holds only if
        # the reference's extreme upper quantile is well estimated.  For a HEAVY-TAILED column it
        # is not (E158's mechanism), and the excess is pure in-distribution mass that A credits as
        # detection.  Measured by treating one reference half as "test" against the other.
        # CORRECTED price: replace mbar by the measured a_ind, i.e. subtract (1-pi)/pi*(a_ind-mbar).
        hv = H_ @ w
        ai = []
        for r_ in range(4):
            pm_ = np.random.default_rng(700 + r_).permutation(ncos)
            m1 = np.isin(rc, pm_[:ncos // 2])
            ai.append(A_vec(hv[m1], hv[~m1]))
            ai.append(A_vec(hv[~m1], hv[m1]))
        a_ind = float(np.mean(ai))
        cal = (1.0 - pi) / pi * (a_ind - MBAR)
        return dict(full=price(ga), oos=float(np.mean(oos)), oos_folds=[float(x) for x in oos],
                    oor=float(np.mean(oor)), oor_sd=float(np.std(oor)),
                    a_ind=a_ind, oor_cal=float(np.mean(oor)) - cal,
                    npar=int(T_.shape[1]), w=[float(x) for x in w]), T_ @ w, hv

    res, vecs, hovecs = {}, {}, {}

    def run(tag, sub, extra=None, zero=None, drop=None, filt=None):
        te7, ho7 = TE7.copy(), HO7.copy()
        for nm, e in sub.items():
            j = KEYS.index(nm)
            te7[:, j], ho7[:, j] = e[0], e[1]
        ex = [] if extra is None else (extra if isinstance(extra, list) else [extra])
        fl = FILT if filt is None else filt
        cols_t = [te7, fl[0][:, None]] + [e[0][:, None] for e in ex]
        cols_h = [ho7, fl[1][:, None]] + [e[1][:, None] for e in ex]
        Xt, Xh, w0_ = np.concatenate(cols_t, 1), np.concatenate(cols_h, 1), None
        if zero is not None:
            Xt, Xh = Xt.copy(), Xh.copy()
            Xt[:, zero] = 0.0
            Xh[:, zero] = 0.0
        if drop is not None:
            ds = set(drop) if isinstance(drop, (list, tuple, set)) else {drop}
            kc = [c for c in range(Xt.shape[1]) if c not in ds]
            Xt, Xh = Xt[:, kc], Xh[:, kc]
            w7 = np.array([WARM[c] for c in range(7) if c not in ds])
            w0_ = np.append(w7, [1.0] * (Xt.shape[1] - len(w7)))
        r, v, h = evaluate(Xt, Xh, w0_)
        res[tag], vecs[tag], hovecs[tag] = r, v, h
        print(f"{tag:14s} {r['npar']:5d} {r['full']:9.5f} {r['oos']:12.5f} "
              f"{r['oor']:11.5f} ±{r['oor_sd']:.5f}  aInD {r['a_ind']:.5f} "
              f"(x{r['a_ind']/MBAR:5.2f})  oorCAL {r['oor_cal']:8.5f}", flush=True)
        return r

    print(f"\n{'arm':14s} {'npar':>5s} {'full':>9s} {'out-of-half':>12s} {'OUT-OF-REF':>11s}",
          flush=True)
    ctl = run("base", {"cnn": cE, "cons": csE})
    print(f"[*] CONTROL base(cf_m7) OOR={ctl['oor']:.5f} (E171 0.78405)", flush=True)
    j2, j2p = joint(["cnn", "cons"], rec="slot.coh"), joint(["cnn", "cons"], True)
    j3, j3p = joint(["cnn", "cons", "ps"]), joint(["cnn", "cons", "ps"], True)
    run("joint2", {"cnn": j2, "cons": csE})
    run("joint2_perm", {"cnn": j2p, "cons": csE})
    run("joint3", {"cnn": j3, "cons": csE})
    run("joint3_perm", {"cnn": j3p, "cons": csE})
    run("joint2_add", {"cnn": cE, "cons": csE}, extra=j2)

    # ---- PERSISTENCE (JP_SAVE).  Recorded HERE, at the point the arm exists, and saved before
    # the long analysis tail: a crashed trailing step must not be able to void the bundle (E311
    # lost a passing gate exactly that way).  JP_SAVE_ONLY exits right after, which is what the
    # deploy gate wants -- the ablation/tier/E236/E247/E249 blocks below change nothing recorded.
    if JPS.on:
        _w9 = np.asarray(res["joint2_add"]["w"], float)
        assert _w9.shape == (9,), _w9.shape
        for _dead in ("ps", "prior", "oop5", "oopnu"):
            assert float(_w9[KEYS.index(_dead)]) == 0.0, (
                f"column {_dead} has weight {_w9[KEYS.index(_dead)]!r}; the best9 deploy path has "
                f"no code to compute it from test features")
        _bh = np.asarray(hovecs["joint2_add"], float)
        # The 9 COLUMNS the weights multiply, reconstructed exactly as the E249 block does and
        # asserted against the fitted vector.  Stored so the weight fit can be REPEATED against a
        # differently-constructed held-out reference (E325: this HO averages over the 8 noise draws
        # OF THE HELD-OUT MAPS, while the deployed statistic averages over the 8 REFERENCES).
        _Xt, _Xh = TE7.copy(), HO7.copy()
        for _sn, _se in (("cnn", cE), ("cons", csE)):
            _si = KEYS.index(_sn)
            _Xt[:, _si], _Xh[:, _si] = _se[0], _se[1]
        _Xt = np.concatenate([_Xt, FILT[0][:, None], j2[0][:, None]], 1)
        _Xh = np.concatenate([_Xh, FILT[1][:, None], j2[1][:, None]], 1)
        assert float(np.abs(_Xt @ _w9 - vecs["joint2_add"]).max()) < 1e-9, \
            "jpsave: could not reconstruct the best9 vector from its columns"
        JPS.put("TE_cols", _Xt)
        JPS.put("HO_cols", _Xh)
        JPS.put("weights", _w9)
        JPS.put("keys9", np.array(KEYS + ["filter", "coh"]))
        JPS.put("k7", np.array(K7))
        JPS.put("nd", np.array([ND]))
        JPS.put("lift", np.array([float(np.percentile(_bh, 99.9) - np.median(_bh))]))
        JPS.put("scores_ref", np.asarray(vecs["joint2_add"], float))
        JPS.put("ho_ref", _bh)
        JPS.save()
        if os.environ.get("JP_SAVE_ONLY", "").strip():
            print("[+] JP_SAVE_ONLY: model persisted, skipping the analysis tail", flush=True)
            return

    # ---- E229: does the aperture-mass column ADD to best9?  The screen's gate (c) used a random
    # PROJECTION pool, which inherits real signal (its median draw priced 0.164 against a 0.0125
    # floor), so it was never a null for this question.  E159's design is: add 8 RANDOM COLUMNS
    # built from the same material and require the real column to beat their best (recorded bar:
    # 8 random added streams gave mean -0.001, best +0.002).
    ap_dir = os.environ.get("JP_APDIR", "")   # E229 (family RULED-OUT); env, not argv
    if ap_dir:
        def _col(nm_):
            t_ = np.load(os.path.join(ap_dir, f"scores_{nm_}_te.npy"))
            h_ = np.load(os.path.join(ap_dir, f"scores_{nm_}_ho.npy"))
            assert t_.shape == TE7[:, 0].shape, (nm_, t_.shape, TE7[:, 0].shape)
            assert h_.shape == HO7[:, 0].shape, (nm_, h_.shape, HO7[:, 0].shape)
            return (t_, h_)
        AP, APLOW = _col("comp"), _col("low")
        run("j2add_apcomp", {"cnn": cE, "cons": csE}, extra=[j2, AP])
        run("j2add_aplow", {"cnn": cE, "cons": csE}, extra=[j2, APLOW])
        rnd_g = []
        for _j in range(8):
            rj = run(f"j2add_rnd{_j}", {"cnn": cE, "cons": csE}, extra=[j2, _col(f"rnd{_j}")])
            rnd_g.append(rj["oor"] - res["joint2_add"]["oor"])
        base_add = res["joint2_add"]["oor"]
        g_ap = res["j2add_apcomp"]["oor"] - base_add
        g_lo = res["j2add_aplow"]["oor"] - base_add
        rnd_g = np.array(rnd_g)
        fo_ap = sum(1 for i, x in enumerate(res["j2add_apcomp"]["oos_folds"])
                    if x > res["joint2_add"]["oos_folds"][i])
        print(f"\n[*] E229 ADDED-COLUMN TEST (base joint2_add/best9 OOR {base_add:.5f})", flush=True)
        print(f"      apmass comp   {g_ap:+.5f}   out-of-half {fo_ap}/6", flush=True)
        print(f"      apmass low    {g_lo:+.5f}   (compensation ablation)", flush=True)
        print(f"      RANDOM added columns (8): best {rnd_g.max():+.5f}  median "
              f"{np.median(rnd_g):+.5f}  sd {rnd_g.std():.5f}", flush=True)
        earns = (g_ap > rnd_g.max()) and (fo_ap >= 5)
        print(f"[*] E229 VERDICT: comp gain {g_ap:+.5f} vs best random {rnd_g.max():+.5f} and "
              f"{fo_ap}/6 folds -> {'EARNS A SLOT' if earns else 'DOES NOT ADD'}", flush=True)

    # ---- E233: LEAVE-ONE-COLUMN-OUT ABLATION of best9 (the §4 pipeline-ablation lever).
    # CORRECTION from the first run: zeroing a column and DROPPING it are IDENTICAL by
    # construction -- a zero column contributes w*0 = 0 for any w, and the run proved it
    # (cnn 0.77955 both ways, ps 0.79091 both ways).  So only `drop` is run here.  That also
    # corrects E232's mechanism: an added column costs nothing merely by EXISTING; the ~0.003
    # cost is fitting a WEIGHT to structure that does not generalise across reference halves.
    NAMES9 = KEYS + ["filter", "coh"]
    base9 = res["joint2_add"]["oor"]
    W9 = res["joint2_add"]["w"]
    print(f"\n[*] E233 best9 FITTED WEIGHTS (full-data fit, non-negative):", flush=True)
    for _n, _w in zip(NAMES9, W9):
        print(f"      {_n:10s} {_w:11.6f}{'   <- DEAD SLOT (weight 0)' if abs(_w) <= 1e-12 else ''}",
              flush=True)
    print(f"\n[*] E233 LEAVE-ONE-OUT ABLATION of best9 (OOR {base9:.5f}, 9 columns)", flush=True)
    print(f"    {'column':10s} {'weight':>11s} {'drop OOR':>10s} {'d_drop':>9s} {'folds':>7s}",
          flush=True)
    abl = {}
    for _j, _nm in enumerate(NAMES9):
        rd = run(f"drop_{_nm}", {"cnn": cE, "cons": csE}, extra=j2, drop=_j)
        assert rd["npar"] == 8, (_nm, rd["npar"])
        fd = sum(1 for i, x in enumerate(rd["oos_folds"]) if x > res["joint2_add"]["oos_folds"][i])
        abl[_nm] = {"w": W9[_j], "drop": rd["oor"], "d_drop": rd["oor"] - base9, "folds": fd}
        print(f"    {_nm:10s} {W9[_j]:11.6f} {rd['oor']:10.5f} {abl[_nm]['d_drop']:+9.5f} "
              f"{fd:5d}/6", flush=True)
    # global sanity: the machinery must move SOMETHING, else the drop path is inert.
    assert max(abs(abl[k]["d_drop"]) for k in abl) > 1e-6, "no column changed the OOR at all"
    dead = [k for k in abl if abs(abl[k]["d_drop"]) < 1e-9]
    print(f"\n[*] DEAD SLOTS (removing them changes the score by nothing): {dead if dead else 'none'}",
          flush=True)
    if dead:
        print(f"[*] -> best9 is really best{9-len(dead)}: the same score at "
              f"{9-len(dead)} public-fitted parameters instead of 9. Free under SPLIT.", flush=True)
    _best = max(abl, key=lambda k: abl[k]["d_drop"])
    print(f"[*] best drop: {_best} {abl[_best]['d_drop']:+.5f} at {abl[_best]['folds']}/6 folds -> "
          f"{'A REAL WIN, re-price and ship' if abl[_best]['d_drop'] > 0.005 and abl[_best]['folds'] >= 5 else 'no slot is worth removing for score'}",
          flush=True)
    _weak = min((k for k in abl if k not in dead), key=lambda k: -abl[k]["d_drop"])
    print(f"[*] WEAKEST LIVE SLOT (the replacement target, per E232): {_weak} "
          f"d_drop {abl[_weak]['d_drop']:+.5f}", flush=True)
    json.dump(abl, open(os.path.join(out_dir, "ablation9.json"), "w"), indent=1)

    # ---- E235: NESTED-TIER REDUCTION.  Not a 9-way search -- a single pre-registered ladder that
    # removes columns in the order the E233 table already ranked them (weakest d_drop first).
    # Under SPLIT the public-fitted parameter count IS the exposure, so an equal-OOR arm with
    # fewer columns is a strict win even with no score gain.
    ORDER = ["prior", "ps", "oop5", "oopnu", "b1", "cons"]
    TIERS = [ORDER[:k] for k in range(1, len(ORDER) + 1)]
    TIERS.append(["prior", "ps", "oop5", "oopnu", "cons"])   # keep b1, drop cons
    print(f"\n[*] E235 NESTED-TIER REDUCTION (base best9 OOR {base9:.5f}, 9 columns)", flush=True)
    print(f"    {'ncol':>4s}  {'dropped':44s} {'OOR':>9s} {'d':>9s} {'folds':>7s}", flush=True)
    tiers = {}
    for _t in TIERS:
        _idx = [NAMES9.index(x) for x in _t]
        _tag = "keep" + str(9 - len(_t))
        rt = run(f"tier_{'_'.join(_t)}", {"cnn": cE, "cons": csE}, extra=j2, drop=_idx)
        assert rt["npar"] == 9 - len(_t), (_t, rt["npar"])
        fd = sum(1 for i, x in enumerate(rt["oos_folds"]) if x > res["joint2_add"]["oos_folds"][i])
        tiers[",".join(_t)] = {"ncol": 9 - len(_t), "oor": rt["oor"],
                               "d": rt["oor"] - base9, "folds": fd, "w": rt["w"]}
        print(f"    {9-len(_t):4d}  {','.join(_t):44s} {rt['oor']:9.5f} "
              f"{rt['oor']-base9:+9.5f} {fd:5d}/6", flush=True)
    _bk = max(tiers, key=lambda k: tiers[k]["d"])
    _b = tiers[_bk]
    print(f"\n[*] BEST TIER: {_b['ncol']} columns (dropped {_bk}) OOR {_b['oor']:.5f} "
          f"d {_b['d']:+.5f} at {_b['folds']}/6 folds", flush=True)
    print(f"[*] READ IT AS: per-arm OOR noise is +-0.005 (E157) and this ladder has "
          f"{len(TIERS)} rungs, so a d below ~+0.005 is NOT a score win -- but an equal-OOR arm at "
          f"fewer columns IS a real SPLIT win on parameter count alone.", flush=True)
    json.dump(tiers, open(os.path.join(out_dir, "tiers.json"), "w"), indent=1)

    # ---- E236: REFINE THE DOMINANT COMPONENT.  E233 measured that the matched filter carries
    # weight 3.83 and -0.0446 of the OOR -- more than cnn and coh combined -- and it has never been
    # tuned.  It is currently avg(PS68[smoothA] + SHARP[sharpen]): only TWO of the ten alternative
    # directions already extracted in altdir_s0.  Tested on the REDUCED 3-column base (E235), i.e.
    # at the component's own operating point, not the old 9-column one.
    # CONTROLS, both already in the data: `none` is the null direction (base minus base = noise) and
    # sets the floor for both operations; `smoothB` is smooth at 2x strength, the linearity check.
    KK = ["smoothA", "smoothB", "sharpen", "nl", "sys", "phase", "step600", "step2000",
          "bump", "peakcut", "none"]
    DIRK = {k: build_filter(ps_tr, ps_te, psm, (R[f"{k}__f1"] - base_f["f1"]).mean(0), 0.3, 0.0)
            for k in KK}
    DROP3 = [NAMES9.index(x) for x in ["prior", "ps", "oop5", "oopnu", "b1", "cons"]]
    r3 = run("e236_base3", {"cnn": cE, "cons": csE}, extra=j2, drop=DROP3)
    b3 = r3["oor"]
    assert abs(b3 - tiers["prior,ps,oop5,oopnu,b1,cons"]["oor"]) < 1e-9, "base3 did not reproduce"

    # ---- E247: THE DEEP PIXEL TAIL AS A STREAM.  `features2.PDF_EDGES` stops at -3.5 sigma and
    # `_counts` bins with a half-open interval, so EVERY pixel below -3.5 sigma falls in no bin --
    # and an ordinary in-distribution map's minimum is already at -3.9 to -5.7 sigma.  The 344-
    # feature bank has discarded the deep negative tail of every map for the whole project.
    # E244/E245 measured what lives there: over 2424 held-out training maps the count of pixels
    # below -6 sigma is EXACTLY ZERO, every map, while 10.79% of test maps are non-zero and the
    # extreme pixels are SPATIALLY COMPACT (a 23x20-px blob reaching -1.41).  E246 adds the scan
    # statistic the compactness calls for.  OUT-OF-CONSTRUCTION CONTROL: the three ORGANIZER-noised
    # Phase-1 kit maps have n<-5sigma = n<-6sigma = 0 and n<-3.5sigma = 16/25/21 against my
    # reference's 22 per map, so the deep tail is NOT a noise-model mismatch.  Second internal
    # control: the scan MAXIMA are at nominal exceedance (0.09-0.26% at p99.9) -- the anomaly is
    # one-sided negative, exactly as a real population would be and a broken reference would not.
    # JP_TAIL = "name=<prefix>,name=<prefix>"; each prefix loads <prefix>_train.npy/_test.npy.
    tail_spec = os.environ.get("JP_TAIL", "")
    if tail_spec:
        from scipy.stats import spearmanr as _sp2
        _TF = {}
        for _item in tail_spec.split(","):
            _nm, _, _pref = _item.partition("=")
            _a = np.load(f"{_pref}_train.npy").astype(np.float64)
            _b = np.load(f"{_pref}_test.npy").astype(np.float64)
            assert _a.shape[:2] == (len(cosmo), 256) and _b.shape[0] == 10000, (_nm, _a.shape)
            _TF[_nm] = (_a, _b)
            print(f"[*] E247 {_nm}: train {_a.shape}, test {_b.shape}", flush=True)
        if len(_TF) > 1:
            _TF["both"] = (np.concatenate([v[0] for v in _TF.values()], -1),
                           np.concatenate([v[1] for v in _TF.values()], -1))
        _cols = {}
        for _nm, (_a, _b) in _TF.items():
            _s = stream(_a, _b, cosmo, 0.3, use_logdet=False)
            _cols[_nm] = (_s["te"], _s["ho"])
        # matched random pool: chi2 streams on random 7-d projections of the SAME material, which
        # carry real tail signal -- the conservative null E232's aperture-mass pool used.
        _rngq = np.random.default_rng(24247)
        _abig = _TF.get("both", list(_TF.values())[0])
        for _j in range(6):
            _P = _rngq.standard_normal((_abig[0].shape[-1], 7))
            _s = stream(_abig[0] @ _P, _abig[1] @ _P, cosmo, 0.3, use_logdet=False)
            _cols[f"rnd{_j}"] = (_s["te"], _s["ho"])
        print(f"\n[*] E247 SOLO implied server score of each new stream "
              f"(deployed best9 = 0.66553 on the server)", flush=True)
        for _nm, _c in _cols.items():
            print(f"    {_nm:8s} solo {price(A_vec(_c[0], _c[1])):8.5f}   "
                  f"rho vs base3 {float(_sp2(_c[0], vecs['e236_base3']).statistic):+.4f}", flush=True)
        print(f"\n[*] E247 ADDED AS A 4th COLUMN on the 3-column base (OOR {b3:.5f}) and as a 10th "
              f"on best9 (OOR {res['joint2_add']['oor']:.5f})", flush=True)
        e247 = {}
        _b9 = vecs["joint2_add"]
        _band = np.argsort(-_b9)[2500:4000]
        for _nm, _c in _cols.items():
            _r4 = run(f"e247_{_nm}_t3", {"cnn": cE, "cons": csE}, extra=[j2, _c], drop=DROP3)
            _r9 = run(f"e247_{_nm}_b9", {"cnn": cE, "cons": csE}, extra=[j2, _c])
            _f4 = sum(1 for i_, x_ in enumerate(_r4["oos_folds"]) if x_ > r3["oos_folds"][i_])
            _f9 = sum(1 for i_, x_ in enumerate(_r9["oos_folds"])
                      if x_ > res["joint2_add"]["oos_folds"][i_])
            _bs = float(_sp2(_b9[_band], vecs[f"e247_{_nm}_b9"][_band]).statistic)
            e247[_nm] = {"d_t3": _r4["oor"] - b3, "f_t3": _f4,
                         "d_b9": _r9["oor"] - res["joint2_add"]["oor"], "f_b9": _f9,
                         "dcal_b9": _r9["oor_cal"] - res["joint2_add"]["oor_cal"],
                         "a_ind": _r9["a_ind"], "band_spearman_vs_best9": _bs,
                         "w_b9": _r9["w"]}
            print(f"    {_nm:8s} base3 {_r4['oor']-b3:+8.5f} {_f4}/6 | best9 "
                  f"{_r9['oor']-res['joint2_add']['oor']:+8.5f} {_f9}/6 | CAL "
                  f"{e247[_nm]['dcal_b9']:+8.5f} | band-rho {_bs:+.4f}", flush=True)
        _rg = np.array([e247[f"rnd{j}"]["d_b9"] for j in range(6)])
        _real = [k for k in _TF]
        _bk = max(_real, key=lambda k: e247[k]["d_b9"])
        _sep = (e247[_bk]["d_b9"] - _rg.max()) / max(_rg.std(), 1e-9)
        print(f"\n[*] E247 RANDOM POOL (6 projections of the same material): best {_rg.max():+.5f} "
              f"median {np.median(_rg):+.5f} sd {_rg.std():.5f}", flush=True)
        print(f"[*] E247 BEST REAL STREAM: {_bk} {e247[_bk]['d_b9']:+.5f} at "
              f"{e247[_bk]['f_b9']}/6 folds, {_sep:.1f} sd over the pool best, band-Spearman "
              f"{e247[_bk]['band_spearman_vs_best9']:+.4f} -> "
              f"{'PROMOTE' if (e247[_bk]['d_b9'] > 0.010 and e247[_bk]['f_b9'] >= 5 and _sep >= 3.0) else 'NO'}",
              flush=True)
        print(f"[*] ESCAPE CONDITION (idea-2 post-mortem): band-Spearman over test ranks 2500-4000 "
              f"must be < 0.90 -> "
              f"{'PASS' if e247[_bk]['band_spearman_vs_best9'] < 0.90 else 'FAIL'}", flush=True)
        json.dump(e247, open(os.path.join(out_dir, "e247_tail.json"), "w"), indent=1)

    # ---- E249: THE HINGE ARM.  E247 priced the deep tail as a fused chi2 column and got only
    # +0.0033 -- because a linear weight must lift the flagged maps against the whole ranking.  The
    # tail is not that kind of evidence: it is a rule with an (almost) EMPTY in-distribution side.
    #   * `neg8 > 0` (a pixel below -8 sigma) triggers on 0 of 25,856 TRAINING maps; `neg6 > 0` on 2.
    #   * a rule "beyond the extreme of the 25,856-map training reference" has, by the order
    #     statistic alone, expected in-distribution test count 5389/25857 = 0.21 maps.
    # So the flagged maps can be LIFTED above the ranking at a cost of <1 false positive against an
    # FPR=0.001 budget of 5.4 in-distribution test maps.
    # THE INDEPENDENT PROOF THAT THE FLAGGED MAPS ARE OoD, and it needs no labels: best9 puts only
    # ~5 of the 5389 in-distribution test maps in its top 2956 (0.09%), so a flagged set of 1526
    # in-distribution maps would put ~1.4 of them there.  1369 are there.  The flagged set is
    # essentially pure OoD.
    # WHY THE INSTRUMENT STAYS VALID: every threshold comes from TRAINING maps and NO training map
    # triggers, so the A_vec reference quantiles are untouched by the lift and the only
    # uncorrected term is (1-pi)*p_flag_InD <= 2e-4, printed below.
    # CONTROL: `flagpos` is the same construction on the POSITIVE tail, which E244/E246 measured at
    # nominal exceedance at the window level -- it must pay far less, or the arm is just amplitude.
    hinge_spec = os.environ.get("JP_HINGE", "")
    if hinge_spec:
        from scipy.stats import spearmanr as _sp3
        _HF = {}
        for _item in hinge_spec.split(","):
            _nm, _, _pref = _item.partition("=")
            _HF[_nm] = (np.load(f"{_pref}_train.npy").astype(np.float64),
                        np.load(f"{_pref}_test.npy").astype(np.float64),
                        json.load(open(f"{_pref[:_pref.rfind('/')]}/"
                                       f"{'tailfeat' if _nm == 'tail' else 'tailord'}.json"))["names"])
        _negt = np.zeros(10000), np.zeros(2424)
        _NEG, _POS = [], []
        for _nm, (_a, _b, _cn) in _HF.items():
            _flat = _a.reshape(-1, _a.shape[-1])
            for _j, _c in enumerate(_cn):
                if _c.startswith(("neg", "exc")):
                    if _c.startswith("neg_k"):      # more negative than any training map
                        _NEG.append(_b[:, _j] < _flat[:, _j].min())
                    else:                            # a bigger count / more excess mass
                        _NEG.append(_b[:, _j] > _flat[:, _j].max())
                elif _c.startswith("pos"):
                    _POS.append(_b[:, _j] > _flat[:, _j].max())
        _NEG, _POS = np.array(_NEG), np.array(_POS)
        print(f"\n[*] E249 HINGE: {len(_NEG)} negative-tail rules, {len(_POS)} positive-tail "
              f"control rules, all thresholds from the {_HF['tail'][0].shape[0]*256}-map TRAINING "
              f"reference", flush=True)

        # `run` SUBSTITUTES the cnn and cons slots with the multi-draw averaged streams before it
        # fits; rebuilding from raw TE7 skips that and the control caught it at max|d| = 7.9e3.
        Xt, Xh = TE7.copy(), HO7.copy()
        for _sn, _se in (("cnn", cE), ("cons", csE)):
            _si = KEYS.index(_sn)
            Xt[:, _si], Xh[:, _si] = _se[0], _se[1]
        Xt = np.concatenate([Xt, FILT[0][:, None], j2[0][:, None]], 1)
        Xh = np.concatenate([Xh, FILT[1][:, None], j2[1][:, None]], 1)
        w9 = np.array(res["joint2_add"]["w"], float)
        bt, bh = Xt @ w9, Xh @ w9
        _dd = float(np.abs(bt - vecs["joint2_add"]).max())
        print(f"[ctl] E249 best9 reconstruction max|d| = {_dd:.3e}", flush=True)
        assert _dd < 1e-9, "E249: could not reconstruct the best9 vector from its columns"
        LIFT = float(np.percentile(bh, 99.9) - np.median(bh))     # a TRAINING-derived scale
        _pflag = 5389.0 / (_HF["tail"][0].shape[0] * 256 + 1) / 5389.0
        print(f"[*] E249 lift unit = {LIFT:.4f} (held-out p99.9 - median); uncorrected "
              f"in-distribution term (1-pi)*p_flag = {(1-pi)*_pflag:.2e}", flush=True)
        ARMS = {"flagbin": (_NEG.any(0)).astype(float),
                "flagcnt": _NEG.sum(0) / max(len(_NEG), 1),
                "flagpos": (_POS.any(0)).astype(float)}
        for _k, _v in ARMS.items():
            print(f"    {_k:8s}: {int((_v > 0).sum())} test maps flagged "
                  f"({float((_v > 0).mean())*100:.2f}%)", flush=True)
        _bandix = np.argsort(-bt)[2500:4000]
        _rk = np.empty(10000, int)
        _rk[np.argsort(-bt)] = np.arange(10000)
        _nf = ARMS["flagbin"] > 0
        print(f"[*] E249 PURITY ARITHMETIC: of {int(_nf.sum())} flagged test maps, "
              f"{int((_rk[_nf] < 2956).sum())} are in best9's top 2956; an in-distribution set of "
              f"that size would put ~{_nf.sum()*5.4/5389:.1f} there", flush=True)
        e249 = {}
        print(f"\n[*] E249 LIFT SWEEP (base best9 A-price {price(A_vec(bt, bh)):.5f})", flush=True)
        print(f"    {'arm':8s} {'lambda':>7s} {'implied':>9s} {'d':>9s} {'oor':>9s} {'d_oor':>9s} "
              f"{'band-rho':>9s}", flush=True)
        _base_imp = price(A_vec(bt, bh))
        _oor0 = []
        for _r in range(4):
            _pm = np.random.default_rng(900 + _r).permutation(ncos)
            for _f in (0, 1):
                _m = np.isin(rc, _pm[:ncos // 2] if _f else _pm[ncos // 2:])
                _oor0.append(price(A_vec(bt, bh[_m])))
        _oor0 = float(np.mean(_oor0))
        for _k, _v in ARMS.items():
            for _lam in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
                _new = bt + _lam * LIFT * _v
                _imp = price(A_vec(_new, bh))
                _oo = []
                for _r in range(4):
                    _pm = np.random.default_rng(900 + _r).permutation(ncos)
                    for _f in (0, 1):
                        _m = np.isin(rc, _pm[:ncos // 2] if _f else _pm[ncos // 2:])
                        _oo.append(price(A_vec(_new, bh[_m])))
                _oo = float(np.mean(_oo))
                _br = float(_sp3(bt[_bandix], _new[_bandix]).statistic)
                e249[f"{_k}|{_lam}"] = {"implied": _imp, "d": _imp - _base_imp, "oor": _oo,
                                        "d_oor": _oo - _oor0, "band_rho": _br}
                print(f"    {_k:8s} {_lam:7.2f} {_imp:9.5f} {_imp-_base_imp:+9.5f} {_oo:9.5f} "
                      f"{_oo-_oor0:+9.5f} {_br:+9.4f}", flush=True)
                np.save(os.path.join(out_dir, f"scores_hinge_{_k}_l{_lam:g}.npy"), _new)
            if _k == "flagbin":
                assert abs(e249["flagbin|0.0"]["d"]) < 1e-12, "E249 lambda=0 is not a no-op"
        json.dump(e249, open(os.path.join(out_dir, "e249_hinge.json"), "w"), indent=1)

    # ---- E243: price every bank-space matched filter as an ADDED 4th column on the 3-column base.
    if BK_ON:
        from scipy.stats import spearmanr as _spearmanr
        # REPRODUCTION CONTROL: the (ps, sharpen) cell IS the deployed SHARP column, reached
        # through a different code path at identical parameters.  Any drift is a harness bug.
        _sh_new, _sh_old = avg(BK_COLS[("ps", "sharpen")]), avg(SHARP)
        _dmax = max(float(np.abs(_sh_new[0] - _sh_old[0]).max()),
                    float(np.abs(_sh_new[1] - _sh_old[1]).max()))
        print(f"\n[ctl] E243 reproduction of the deployed SHARP column: max|d| = {_dmax:.3e}",
              flush=True)
        assert _dmax < 1e-9, "E243: build_filters_multi does NOT reproduce build_filter"
        print(f"\n[*] E243 BANK-SPACE MATCHED FILTER added as a 4th column to the 3-column base "
              f"(OOR {b3:.5f})", flush=True)
        print(f"    {'block':6s} {'dir':10s} {'OOR':>9s} {'d':>9s} {'f':>4s} {'rho_vs_base':>11s}",
              flush=True)
        e243, _RTAGS = {}, [f"rand{j}" for j in range(BK_NRAND)]
        for _bb in BK_BLOCKS:
            for _dd in BK_PHYS + _RTAGS:
                _col = avg(BK_COLS[(_bb, _dd)])
                _rr = run(f"e243_{_bb}_{_dd}", {"cnn": cE, "cons": csE}, extra=[j2, _col],
                          drop=DROP3)
                _ff = sum(1 for i_, x_ in enumerate(_rr["oos_folds"]) if x_ > r3["oos_folds"][i_])
                _rh = float(_spearmanr(_col[0], vecs["e236_base3"]).statistic)
                e243[f"{_bb}|{_dd}"] = {"oor": _rr["oor"], "d": _rr["oor"] - b3, "folds": _ff,
                                        "rho_col_vs_base": _rh, "w": _rr["w"]}
                print(f"    {_bb:6s} {_dd:10s} {_rr['oor']:9.5f} {_rr['oor']-b3:+9.5f} "
                      f"{_ff:2d}/6 {_rh:+11.4f}", flush=True)
        for _bb in BK_BLOCKS:
            _rd = [e243[f"{_bb}|{t_}"]["d"] for t_ in _RTAGS]
            _ph = {p_: e243[f"{_bb}|{p_}"]["d"] for p_ in BK_PHYS if p_ != "none"}
            _bp = max(_ph, key=lambda p_: _ph[p_])
            _sd = float(np.std(_rd))
            _sep = (_ph[_bp] - float(np.max(_rd))) / max(_sd, 1e-9)
            _ok = (_ph[_bp] > 0.010 and e243[f"{_bb}|{_bp}"]["folds"] >= 5 and _sep >= 3.0)
            print(f"[*] E243 {_bb:6s}: best phys {_bp} {_ph[_bp]:+.5f} ({e243[f'{_bb}|{_bp}']['folds']}/6)"
                  f" | null(none) {e243[f'{_bb}|none']['d']:+.5f}"
                  f" | random best {max(_rd):+.5f} sd {_sd:.5f} -> separation {_sep:.1f} sd"
                  f"  ==> {'PROMOTE' if _ok else 'NO'}", flush=True)
        json.dump(e243, open(os.path.join(out_dir, "e243_bankfilt.json"), "w"), indent=1)
    print(f"\n[*] E236 FILTER-DIRECTION REFINEMENT on the 3-column base (OOR {b3:.5f})", flush=True)
    print(f"    {'direction':10s} {'swapPS68':>10s} {'d':>9s} {'f':>4s} | {'added':>10s} "
          f"{'d':>9s} {'f':>4s}", flush=True)
    e236 = {}
    for _k in KK:
        rs = run(f"e236_swap_{_k}", {"cnn": cE, "cons": csE}, extra=j2, drop=DROP3,
                 filt=avg([DIRK[_k]] + SHARP))
        ra = run(f"e236_add_{_k}", {"cnn": cE, "cons": csE}, extra=j2, drop=DROP3,
                 filt=avg([PS68] + SHARP + [DIRK[_k]]))
        fs = sum(1 for i, x in enumerate(rs["oos_folds"]) if x > r3["oos_folds"][i])
        fa = sum(1 for i, x in enumerate(ra["oos_folds"]) if x > r3["oos_folds"][i])
        e236[_k] = {"swap": rs["oor"], "d_swap": rs["oor"] - b3, "f_swap": fs,
                    "add": ra["oor"], "d_add": ra["oor"] - b3, "f_add": fa}
        print(f"    {_k:10s} {rs['oor']:10.5f} {rs['oor']-b3:+9.5f} {fs:2d}/6 | "
              f"{ra['oor']:10.5f} {ra['oor']-b3:+9.5f} {fa:2d}/6", flush=True)
    _nl = e236["none"]
    print(f"\n[*] NULL DIRECTION `none` sets the floor: swap {_nl['d_swap']:+.5f}  "
          f"add {_nl['d_add']:+.5f}  -- nothing below these means anything", flush=True)
    print(f"[*] LINEARITY (smoothA vs smoothB, 2x strength): swap "
          f"{e236['smoothA']['d_swap']:+.5f} vs {e236['smoothB']['d_swap']:+.5f}", flush=True)
    _ba = max((k for k in KK if k != "none"), key=lambda k: e236[k]["d_add"])
    print(f"[*] BEST ADDED DIRECTION: {_ba} {e236[_ba]['d_add']:+.5f} at "
          f"{e236[_ba]['f_add']}/6 folds, vs null {_nl['d_add']:+.5f} -> "
          f"{'CANDIDATE' if e236[_ba]['d_add'] > _nl['d_add'] + 0.005 and e236[_ba]['f_add'] >= 5 else 'no direction beats the null'}",
          flush=True)
    json.dump(e236, open(os.path.join(out_dir, "e236_dirs.json"), "w"), indent=1)

    # ---- E237: BRACKET THE PERTURBATION STRENGTH of the dominant component's direction.
    # E236's linearity control FAILED: smooth at 0.75 scores +0.00000 but at 1.50 scores -0.00569,
    # so the direction ROTATES with amplitude and strength is a live, steep, never-swept axis.
    # A matched filter IS a score test, whose optimal direction is the LINEAR response, so the
    # prediction is that OOR improves as strength falls toward 0 and then plateaus.
    # FALSIFIER (two-sided, pre-registered): if smaller strengths are WORSE, the optimum is
    # interior near the deployed 0.75 and the nonlinear response is what matters.
    alt2 = os.environ.get("JP_ALT2", "")      # E237 strength sweep; env, not argv
    if alt2:
        R2 = AD.extract(alt2, ckpt)
        b2f = R2["none__f1"]
        tags2 = sorted({k.rsplit("__", 1)[0] for k in R2 if k.endswith("__f1")} - {"none"})
        print(f"\n[*] E237 STRENGTH BRACKET on the 3-column base (OOR {b3:.5f})", flush=True)
        d_dep = (R["smoothA__f1"] - base_f["f1"]).mean(0)
        print(f"    {'tag':10s} {'cos_vs_deployed':>16s} {'OOR':>9s} {'d':>9s} {'f':>4s}",
              flush=True)
        e237 = {}
        for _t in tags2:
            dvec = (R2[f"{_t}__f1"] - b2f).mean(0)
            cs = float(dvec @ d_dep / max(np.linalg.norm(dvec) * np.linalg.norm(d_dep), 1e-30))
            rr = run(f"e237_{_t}", {"cnn": cE, "cons": csE}, extra=j2, drop=DROP3,
                     filt=avg([build_filter(ps_tr, ps_te, psm, dvec, 0.3, 0.0)] + SHARP))
            ff = sum(1 for i, x in enumerate(rr["oos_folds"]) if x > r3["oos_folds"][i])
            e237[_t] = {"cos_vs_deployed": cs, "oor": rr["oor"], "d": rr["oor"] - b3, "folds": ff}
            print(f"    {_t:10s} {cs:16.4f} {rr['oor']:9.5f} {rr['oor']-b3:+9.5f} {ff:2d}/6",
                  flush=True)
        _rep = [t for t in tags2 if e237[t]["cos_vs_deployed"] > 0.999]
        _msg = str(_rep) if _rep else "NONE -- sweep does NOT reproduce the deployed direction"
        print(f"[*] reproduction controls (cos>0.999 vs deployed smoothA): {_msg}", flush=True)
        _bt = max(tags2, key=lambda t: e237[t]["d"])
        print(f"[*] BEST STRENGTH: {_bt} {e237[_bt]['d']:+.5f} at {e237[_bt]['folds']}/6 folds",
              flush=True)
        json.dump(e237, open(os.path.join(out_dir, "e237_strength.json"), "w"), indent=1)

    # ---- E239: the dominant component's four NEVER-SWEPT knobs.  E233 put the matched filter at
    # weight 3.83 and -0.045 OOR; E238 showed its direction bank is ONE axis and E237 closed the
    # amplitude.  What is left is HOW the filter is built, and every one of these was a default:
    #   project  -- build the filter ORTHOGONAL to the 5 in-distribution label responses.  This is
    #               degeneracy breaking: it removes the part of the alternative-physics signature
    #               that a change of cosmology/nuisance could mimic.  The flag exists in
    #               AD.filters and has ALWAYS been passed False.
    #   mode     -- |score| (deployed, two-sided) vs a ONE-SIDED test.  Real OoD physics is
    #               one-signed along this axis; abs() spends half the tail on the wrong side.
    #   shrink   -- covariance shrinkage inside the filter's own detector (deployed 0.3).
    #   eig      -- its eigenvalue floor (deployed 0.0).
    # Single-factor, each against the DEPLOYED direction so `noop` must reproduce base3 EXACTLY.
    D_DEP = (R["smoothA__f1"] - base_f["f1"]).mean(0)
    E239 = [("noop", dict(shrink=0.3, eig=0.0)),
            ("project", dict(shrink=0.3, eig=0.0, project=True)),
            ("signed_pos", dict(shrink=0.3, eig=0.0, mode="pos")),
            ("signed_neg", dict(shrink=0.3, eig=0.0, mode="neg")),
            ("shrink01", dict(shrink=0.1, eig=0.0)),
            ("shrink05", dict(shrink=0.5, eig=0.0)),
            ("eig1e6", dict(shrink=0.3, eig=1e-6))]
    print(f"\n[*] E239 FILTER-CONSTRUCTION KNOBS on the 3-column base (OOR {b3:.5f})", flush=True)
    print(f"    {'arm':12s} {'OOR':>9s} {'d':>9s} {'f':>4s}", flush=True)
    e239 = {}
    for _tag, _kw in E239:
        rr = run(f"e239_{_tag}", {"cnn": cE, "cons": csE}, extra=j2, drop=DROP3,
                 filt=avg([build_filter(ps_tr, ps_te, psm, D_DEP, **_kw)] + SHARP))
        ff = sum(1 for i, x in enumerate(rr["oos_folds"]) if x > r3["oos_folds"][i])
        e239[_tag] = {"oor": rr["oor"], "d": rr["oor"] - b3, "folds": ff}
        print(f"    {_tag:12s} {rr['oor']:9.5f} {rr['oor']-b3:+9.5f} {ff:2d}/6", flush=True)
    assert abs(e239["noop"]["d"]) < 1e-9, f"E239 noop did NOT reproduce base3 ({e239['noop']['d']:+.6f})"
    print(f"[*] no-op control reproduced base3 exactly -> the knob sweep is comparable", flush=True)
    _bk2 = max((k for k, _ in E239 if k != "noop"), key=lambda k: e239[k]["d"])
    print(f"[*] BEST KNOB: {_bk2} {e239[_bk2]['d']:+.5f} at {e239[_bk2]['folds']}/6 folds", flush=True)
    json.dump(e239, open(os.path.join(out_dir, "e239_knobs.json"), "w"), indent=1)

    # ---- E240: do the two surviving refinements COMPOSE?  A 2x2 factorial over the only two
    # knobs that came back positive: DIRECTION {deployed smooth-0.75, linear-limit smooth-0.25}
    # x MODE {|.|, one-sided positive}.  Two of the four cells are already measured (E237 sm025
    # abs = +0.00185, E239 deployed pos = +0.00112) so they double as internal consistency checks,
    # and the bar for the combined cell is measured INSIDE the design rather than assumed additive.
    if alt2:
        R2b = AD.extract(alt2, ckpt)
        D_LIN = (R2b["sm025__f1"] - R2b["none__f1"]).mean(0)
        print(f"\n[*] E240 2x2 FACTORIAL direction x mode on the 3-column base "
              f"(OOR {b3:.5f})", flush=True)
        print(f"    {'cell':18s} {'OOR':>9s} {'d':>9s} {'f':>4s}", flush=True)
        e240 = {}
        for _dn, _dv in (("dep075", D_DEP), ("lin025", D_LIN)):
            for _mn in ("abs", "pos"):
                rr = run(f"e240_{_dn}_{_mn}", {"cnn": cE, "cons": csE}, extra=j2, drop=DROP3,
                         filt=avg([build_filter(ps_tr, ps_te, psm, _dv, 0.3, 0.0, mode=_mn)]
                                  + SHARP))
                ff = sum(1 for i, x in enumerate(rr["oos_folds"]) if x > r3["oos_folds"][i])
                e240[f"{_dn}_{_mn}"] = {"oor": rr["oor"], "d": rr["oor"] - b3, "folds": ff}
                print(f"    {_dn + '_' + _mn:18s} {rr['oor']:9.5f} {rr['oor']-b3:+9.5f} "
                      f"{ff:2d}/6", flush=True)
        assert abs(e240["dep075_abs"]["d"]) < 1e-9, "E240 (dep,abs) cell is the base and must be 0"
        _add = e240["lin025_abs"]["d"] + e240["dep075_pos"]["d"]
        _joint = e240["lin025_pos"]["d"]
        print(f"[*] additivity: lin-alone {e240['lin025_abs']['d']:+.5f} + pos-alone "
              f"{e240['dep075_pos']['d']:+.5f} = {_add:+.5f} vs JOINT {_joint:+.5f} -> "
              f"{'they compose' if _joint > _add - 0.001 else 'they INTERFERE, take the better single knob'}",
              flush=True)
        json.dump(e240, open(os.path.join(out_dir, "e240_factorial.json"), "w"), indent=1)

    # ---- E241: A MATCHED FILTER IN THE CNN-EMBEDDING SPACE.  The strongest internal argument
    # available: in the 68-dim PS space the TARGETED score test (weight 3.83, -0.045 OOR) beat the
    # OMNIBUS ps chi2 so thoroughly that the omnibus column's fitted weight went to EXACTLY ZERO
    # (E233).  The CNN slot is still the omnibus form.  Same construction, same already-extracted
    # response directions (R[...__em], 64-dim) -- so this is nearly free.
    # REPLACE, not add: E232 showed an added column pays a ~0.003 non-generalising-weight cost and
    # that replacement at constant parameter count is the preferred route.  `run`'s `sub` argument
    # substitutes a stream column directly, so the swap needs no new plumbing.
    EMB_DEP = (R["smoothA__em"] - R["none__em"]).mean(0)
    E241 = [("ctl", None, None)]
    for _mn in ("abs", "pos"):
        E241.append((f"emb_swap_dep_{_mn}", EMB_DEP, _mn))
    if alt2:
        R2c = AD.extract(alt2, ckpt)
        if "sm025__em" in R2c:
            E241.append(("emb_swap_lin_pos",
                         (R2c["sm025__em"] - R2c["none__em"]).mean(0), "pos"))
    print(f"\n[*] E241 CNN-EMBEDDING MATCHED FILTER, replacing the omnibus cnn chi2 column "
          f"(base3 OOR {b3:.5f}, 3 columns)", flush=True)
    print(f"    {'arm':20s} {'OOR':>9s} {'d':>9s} {'f':>4s}", flush=True)
    e241 = {}
    for _tag, _dv, _mn in E241:
        if _dv is None:
            rr = run("e241_ctl", {"cnn": cE, "cons": csE}, extra=j2, drop=DROP3)
        else:
            EF = build_filter(emb_tr, emb_te, None, _dv, 0.3, 0.0, mode=_mn)
            rr = run(f"e241_{_tag}", {"cnn": EF, "cons": csE}, extra=j2, drop=DROP3)
        assert rr["npar"] == 3, (_tag, rr["npar"])
        ff = sum(1 for i, x in enumerate(rr["oos_folds"]) if x > r3["oos_folds"][i])
        e241[_tag] = {"oor": rr["oor"], "d": rr["oor"] - b3, "folds": ff}
        print(f"    {_tag:20s} {rr['oor']:9.5f} {rr['oor']-b3:+9.5f} {ff:2d}/6", flush=True)
    assert abs(e241["ctl"]["d"]) < 1e-9, "E241 control did not reproduce base3"
    _b41 = max((k for k in e241 if k != "ctl"), key=lambda k: e241[k]["d"])
    print(f"[*] E241 BEST: {_b41} {e241[_b41]['d']:+.5f} at {e241[_b41]['folds']}/6 folds -> "
          f"{'THE TARGETED FORM BEATS THE OMNIBUS ONE IN CNN SPACE TOO' if e241[_b41]['d'] > 0.005 and e241[_b41]['folds'] >= 5 else 'no -- the omnibus cnn chi2 stays'}",
          flush=True)
    json.dump(e241, open(os.path.join(out_dir, "e241_embfilt.json"), "w"), indent=1)

    b = ctl["oor"]; g = {k: res[k]["oor"] - b for k in res}
    fo = lambda k: sum(1 for i, x in enumerate(res[k]["oos_folds"]) if x > ctl["oos_folds"][i])
    print("\n[*] GAINS over cf_m7:", flush=True)
    for k in res:
        if k != "base":
            print(f"    {k:14s} {g[k]:+.5f}   out-of-half {fo(k)}/6", flush=True)
    d2 = res["joint2"]["oor"] - res["joint2_perm"]["oor"]
    d3 = res["joint3"]["oor"] - res["joint3_perm"]["oor"]
    print(f"\n[*] SHARED-THETA EFFECT (joint minus cosmology-permuted null):", flush=True)
    print(f"      2 blocks {d2:+.5f}    3 blocks {d3:+.5f}   (bar +0.010)", flush=True)
    live = max(d2, d3) > 0.010
    print(f"[*] verdict: {'SHARING THETA IS WHAT PAYS' if live else 'NOT the shared theta — lever closes for zero slots'}",
          flush=True)
    # ---- E253: compose the E249 hinge with EVERY arm this run built, not just best9. -----------
    # The hinge lifts a set the profiled detector is blind to, so its gain should be independent of
    # which base it sits on -- and `filtbest` (E240) is a better base than best9 by +0.00714 OOR.
    # This is the composition test the ship decision needs, and it is free: the lift is arithmetic
    # over vectors already in hand.  The held-out vector of every arm is now carried alongside its
    # test vector (hovecs), which also makes any future hinge priceable without re-running this.
    if hinge_spec:
        from scipy.stats import spearmanr as _sp4
        _LAM, _V = 2.0, ARMS["flagbin"]
        _tags = [t for t in ("joint2_add", "e236_base3", "e240_lin025_pos", "e240_lin025_abs",
                             "e236_swap_sharpen", "e237_sm025") if t in vecs]
        print(f"\n[*] E253 HINGE COMPOSED ON EVERY BASE (lambda={_LAM}, lift unit {LIFT:.4f})",
              flush=True)
        print(f"    {'base':22s} {'base price':>11s} {'+hinge':>9s} {'d':>9s} {'band-rho':>9s}",
              flush=True)
        e253 = {}
        for _t in _tags:
            _bt2, _bh2 = np.asarray(vecs[_t], float), np.asarray(hovecs[_t], float)
            _p0 = price(A_vec(_bt2, _bh2))
            _nw = _bt2 + _LAM * LIFT * _V
            _p1 = price(A_vec(_nw, _bh2))
            _bx = np.argsort(-_bt2)[2500:4000]
            _br2 = float(_sp4(_bt2[_bx], _nw[_bx]).statistic)
            e253[_t] = {"base": _p0, "hinge": _p1, "d": _p1 - _p0, "band_rho": _br2}
            print(f"    {_t:22s} {_p0:11.5f} {_p1:9.5f} {_p1-_p0:+9.5f} {_br2:+9.4f}", flush=True)
            np.save(os.path.join(out_dir, f"scores_hingeon_{_t}.npy"), _nw)
        _bb = max(e253, key=lambda t: e253[t]["hinge"])
        print(f"[*] E253 BEST COMPOSED ARM: {_bb} + hinge -> {e253[_bb]['hinge']:.5f} "
              f"(best9 + hinge = {e253.get('joint2_add', {}).get('hinge', float('nan')):.5f})",
              flush=True)
        json.dump(e253, open(os.path.join(out_dir, "e253_compose.json"), "w"), indent=1)

    for k in vecs:
        np.save(os.path.join(out_dir, f"scores_{k}.npy"), np.asarray(vecs[k], float))
        np.save(os.path.join(out_dir, f"ho_{k}.npy"), np.asarray(hovecs[k], float))
    json.dump(dict(pi=pi, base_oor=b, gains=g, d_shared2=d2, d_shared3=d3,
                   shared_theta_live=bool(live), cells=res),
              open(os.path.join(out_dir, "jointprof.json"), "w"), indent=1)
    print("[+] wrote jointprof.json", flush=True)


if __name__ == "__main__":
    main()
