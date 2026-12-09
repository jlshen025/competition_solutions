"""The principled nuisance-marginalised null: mixture components are REGRESSION MEANS, not draws.

E143 killed the obvious version and named its defect exactly.  Marginalising over raw training
REALIZATIONS integrates out cosmic variance along with the nuisances, which hands every test map
232 independent chances per cosmology to sit near SOME component — this project's own
escape-route lesson in a new place.  The fix separates the two:

    x  =  B phi(Om, S8, T_AGN, f_0, dz)  +  r,        r ~ N(0, Sigma)

Regress the feature vector on ALL FIVE parameters on the training fit split.  B phi(.) is the
systematic nuisance response; Sigma is the residual scatter, i.e. cosmic variance plus survey
noise, which is exactly what a null should measure against and is therefore KEPT.  Then

    L_c(x) = (1/M) sum_m N(x ; B phi(Om_c, S8_c, nu_m), Sigma)
    score  = -2 log max_c L_c(x)

profiles over the 101 cosmologies exactly as the incumbent does, and marginalises over the
nuisance prior using the training set's own nuisance draws — without ever integrating out cosmic
variance.  The components now lie on a smooth 3-D nuisance manifold instead of being scattered,
so there is no draw to hide beside.

BUILT-IN DOSE-RESPONSE CONTROL, which is what makes the reading interpretable either way: M is
swept 1, 8, 32, 128.  At M=1 the nuisance spread is ignored while Sigma has already had it
regressed out, so the null is too TIGHT and the arm must be clearly bad; as M grows the mixture
should restore the correct width and the price should rise and plateau.  A flat curve in M would
mean the nuisance response is not what limits the null, and would kill the idea rather than the
implementation.  Linear and quadratic phi are both run, since a response the regression cannot
express lands back in Sigma.
CONTROLS: the single-Gaussian base must reproduce final1's 0.69972 at 7 knots; NEGCTL_random at
the 0.0125 floor; tie blocks printed.
GATE 1: the regression, the nuisance draws, Sigma and every threshold come from TRAINING maps
only; each map's score is a function of that map alone.
"""
import json, os, sys
import numpy as np
import torch
from scipy.stats import spearmanr

from predict_band import FIT_HI, LABELS, zc
import dimswap as DS
import tmshape as TM
from pricing import three, A_of, FPR, MBAR, ANCHOR
from pricing2 import SUBSETS, NREF, nll_chunked
from optw import A_vec, optimise
from nullfix import stream
from gamopt import ramps

KEYS = ["cnn", "ps", "prior", "cons", "oop5", "oopnu", "b1"]
WARM = np.array([1.13, 1.67, 0.0, 3.23, 0.69, 0.80, 0.73])


def design(P, quad):
    """phi(theta) for the parameter matrix P (n,5)."""
    cols = [np.ones(len(P))] + [P[:, k] for k in range(P.shape[1])]
    if quad:
        for i in range(P.shape[1]):
            for j in range(i, P.shape[1]):
                cols.append(P[:, i] * P[:, j])
    return np.stack(cols, 1)


def regmix_stream(tr, te, lab, M, quad, ridge=1e-6, chunk=1024):
    """-2 log max_c mean_m N(x; B phi(Om_c,S8_c,nu_m), Sigma), all fitted on the fit split."""
    tr = np.asarray(tr, float)
    nc, ns, d = tr.shape
    X = tr[:, :FIT_HI].reshape(-1, d)
    P = lab[:, :FIT_HI, :5].reshape(-1, 5)
    mu0, sd0 = X.mean(0), X.std(0)
    sd0[sd0 < 1e-12] = 1.0
    Z = (X - mu0) / sd0
    Phi = design(P, quad)
    G = Phi.T @ Phi + ridge * np.eye(Phi.shape[1])
    B = np.linalg.solve(G, Phi.T @ Z)                      # (p,d)
    R = Z - Phi @ B
    S = R.T @ R / (len(R) - 1) + 1e-6 * np.eye(d)
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, 1e-3 * w[-1])
    W = V / np.sqrt(w)[None, :]

    rng = np.random.default_rng(0)
    nu_all = P[:, 2:5]
    nu = nu_all[rng.choice(len(nu_all), size=min(M, len(nu_all)), replace=False)]
    cos = lab[:, 0, :2]
    comp = np.empty((nc, len(nu), d))
    for c in range(nc):
        Pc = np.concatenate([np.repeat(cos[c][None], len(nu), 0), nu], 1)
        comp[c] = design(Pc, quad) @ B
    dev = torch.as_tensor(np.ascontiguousarray(comp.reshape(-1, d) @ W)).float()
    dev = dev.reshape(nc, len(nu), -1)
    if torch.cuda.is_available():
        dev = dev.cuda()

    def score(A):
        q = torch.as_tensor(np.ascontiguousarray(
            ((np.asarray(A, float).reshape(-1, d) - mu0) / sd0) @ W)).float()
        if torch.cuda.is_available():
            q = q.cuda()
        out = np.empty(len(q))
        for s in range(0, len(q), chunk):
            b = q[s:s + chunk]
            d2 = torch.cdist(b[None].expand(dev.shape[0], -1, -1), dev) ** 2
            lse = torch.logsumexp(-0.5 * d2, dim=2) - np.log(dev.shape[1])
            out[s:s + chunk] = (-2.0 * lse.max(0).values).cpu().numpy()
        return out

    ho = score(tr[:, FIT_HI:])
    m, i = zc(ho)
    return {"te": (score(te) - m) / i, "ho": (ho - m) / i}


def main():
    out_dir, feat_dir, b1_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    lab = np.load(LABELS)
    cosmo = lab[:, 0, :2]
    C = TM.components(feat_dir)
    print(f"[+] ctl_rebuild rho_vs_deployed="
          f"{float(spearmanr(C['deployed'], C['held_te']).statistic):+.6f}", flush=True)
    emb_tr, emb_te, _ = C["SRC"]["cnn"]
    ps_tr, ps_te, _ = C["SRC"]["ps"]
    dtr, dte, _ = C["SRC"]["cons"]
    d = emb_tr.shape[-1]

    S = {}
    S["cnn"] = stream(emb_tr, emb_te, cosmo, 0.0, use_logdet=False)
    S["cons"] = stream(dtr, dte, cosmo, 0.0, use_logdet=False)
    S["ps"] = stream(ps_tr, ps_te, cosmo, 0.3, use_logdet=False)
    _, det_cnn = three(emb_tr, emb_te, 0.3, cosmo)
    g = lambda X: DS.kde_nll(
        cosmo, cosmo[DS.qmat(det_cnn, np.asarray(X).reshape(-1, d)).argmin(1)])
    p_ho = g(emb_tr[:, FIT_HI:])
    mp, ip = zc(p_ho)
    S["prior"] = {"te": (g(emb_te) - mp) / ip, "ho": (p_ho - mp) / ip}
    TH_tr, TH_te, K7 = C["TH_tr"], C["TH_te"], C["K7"]
    th_tr = np.mean([TH_tr[v] for v in K7], 0)
    th_te = np.mean([TH_te[v] for v in K7], 0)
    NT = th_tr.shape[-1]
    th_fit, th_ho = th_tr[:, :FIT_HI].reshape(-1, NT), th_tr[:, FIT_HI:].reshape(-1, NT)
    rng = np.random.default_rng(0)
    ridx = rng.choice(len(th_fit), size=min(NREF, len(th_fit)), replace=False)
    for nm in ("oop5", "oopnu"):
        cols = SUBSETS[nm]
        ref = th_fit[np.ix_(ridx, cols)]
        bw = ref.std(0) * len(ref) ** (-1.0 / (4 + len(cols))) * 1.2
        ho = nll_chunked(ref, th_ho[:, cols], bw)
        m, i = zc(ho)
        S[nm] = {"te": (nll_chunked(ref, th_te[:, cols], bw) - m) / i, "ho": (ho - m) / i}
    b1tr = np.load(os.path.join(b1_dir, "b1_train_g48x6.npy"))
    b1te = np.load(os.path.join(b1_dir, "b1_test_g48x6.npy"))
    S["b1"] = stream(b1tr, b1te, cosmo, 0.3, use_logdet=False)

    a = dict(S)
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
    a_ = np.array([anc[n] for n in names])
    u = s_ - MBAR
    pi = float((u * (a_ - MBAR)).sum() / (u * u).sum())
    price = lambda x: float((x - (1 - pi) * MBAR) / pi)
    print(f"[*] pi={pi:.4f}; deployed-weight control {price(anc['W2']):.5f} (server 0.60260); "
          f"NEGCTL_random "
          f"{price(A_vec(rng.standard_normal(10000), rng.standard_normal(len(HOa)))):.5f}",
          flush=True)

    def fit_price(over=None, nk=7):
        S2 = dict(S)
        if over:
            S2.update(over)
        TE = np.stack([S2[k]["te"] for k in KEYS], 1)
        HO = np.stack([S2[k]["ho"] for k in KEYS], 1)
        lw, la = optimise(TE, HO, WARM, None, iters=6, grid=9)
        qs = np.linspace(50.0, 99.9, nk)
        Bt, Bh = [], []
        for j in range(TE.shape[1]):
            kn = np.percentile(HO[:, j], qs)
            kn = np.maximum.accumulate(kn + 1e-9 * np.arange(len(kn)))
            Bt.append(ramps(TE[:, j], kn))
            Bh.append(ramps(HO[:, j], kn))
        Bt, Bh = np.concatenate(Bt, 1), np.concatenate(Bh, 1)
        nb = Bt.shape[1] // len(KEYS)
        gw, ga = optimise(Bt, Bh, np.repeat(lw, nb), None, iters=6, grid=9)
        return price(la), price(ga), Bt @ gw

    bl, bg, _ = fit_price()
    print(f"\n[*] BASE (single Gaussian): linear {bl:.5f}  GAM {bg:.5f}   "
          f"(final1 7-knot reference 0.69972)", flush=True)

    res = {}
    for quad in (False, True):
        for M in (1, 8, 32, 128):
            mx_cnn = regmix_stream(emb_tr, emb_te, lab, M, quad)
            mx_con = regmix_stream(dtr, dte, lab, M, quad)
            for nm, over in (("cnn", {"cnn": mx_cnn}), ("cons", {"cons": mx_con}),
                             ("both", {"cnn": mx_cnn, "cons": mx_con})):
                lp, gp, v = fit_price(over)
                tie = int(np.unique(v, return_counts=True)[1].max())
                tag = f"{'q' if quad else 'l'}_M{M:03d}_{nm}"
                res[tag] = dict(lin=lp, gam=gp, tie=tie)
                print(f"      {'quad' if quad else 'lin '} M={M:<4} {nm:5s}  "
                      f"lin {lp:.5f}   GAM {gp:.5f}  ({gp-bg:+.5f})  tie {tie}", flush=True)
                np.save(os.path.join(out_dir, f"scores_{tag}.npy"), np.asarray(v, float))

    best = max(res, key=lambda t: res[t]["gam"])
    print(f"\n[*] best {best}  GAM {res[best]['gam']:.5f}  ({res[best]['gam']-bg:+.5f} vs base)",
          flush=True)
    print("[*] DOSE-RESPONSE CHECK: the price must RISE with M and plateau. A flat curve means "
          "the nuisance response is not what limits the null.", flush=True)
    json.dump(dict(pi=pi, base_lin=bl, base_gam=bg, arms=res, best=best),
              open(os.path.join(out_dir, "nuisreg.json"), "w"), indent=1)
    print("[+] wrote nuisreg.json", flush=True)


if __name__ == "__main__":
    main()
