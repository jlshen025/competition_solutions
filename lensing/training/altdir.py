"""E151 — a MATCHED FILTER against NAMED physical alternatives: the first stream in this
project that asks a different QUESTION rather than a better version of the same one.

WHY THIS AND NOT ANOTHER REPRESENTATION.  Five independent closes since E140 say the current
family is finished at ~0.700: null-shaping exhausted (E146), combiner capacity plateaued (E147),
cross-block covariance null (E148), nine alternative encoders add nothing (E149), nuisance-
direction projection negative (E150).  The single number running through all of them is rho vs
the deployed CNN chi2: profile-shape 0.81, aeS1 0.87, joint cross-block 0.89-0.94, alternative
encoders 0.81-0.97 (a different SEED alone gives 0.87).  Every one of those streams asks "HOW FAR
is this map from the in-distribution manifold?" and they all converge.  The only term that ever
paid asked something structurally different.

THE NEW QUESTION: *is the deviation in a physically plausible OoD DIRECTION?*  A chi2 is an
omnibus test -- it spends 64 degrees of freedom to notice a departure that, if the OoD really is
"a different physical model", lives in a handful of them.  A score test (the locally most powerful
test against a named alternative) puts all of its power in that direction.  Two concrete reasons
it can pay where the chi2 cannot, both specific to THIS metric:
  1. DILUTION.  chi2_64 spreads a 1-d signal over 64 dims.  The metric reads FPR [0.001, 0.05],
     where the null's 63 irrelevant dimensions are exactly what fills the tail with in-distribution
     maps.  A 1-dof filter's null tail is far thinner.
  2. SIGN.  chi2 is two-sided.  Feedback-like physics SUPPRESSES small-scale power; a one-sided
     filter refuses to flag an in-distribution map that fluctuated the other way.

WHY THE DIRECTIONS ARE KNOWABLE WITHOUT SEEING ANY OoD MAP.  The white paper pins the generative
model: gravity-only ray tracing times an HMcode transfer function T(k; T_AGN, f_0), plus Delta_z.
Baryons therefore enter an in-distribution map ONLY as a smooth isotropic radial multiplier, which
cannot change Fourier phases.  So the response of the feature vector to any candidate alternative
physics is measurable ON TRAINING MAPS by applying the modification and differencing -- and the
part of that response which is in-distribution is exactly the span of the five label-response
directions, which we project out.  What is left is, by construction, the component of the
alternative that the training family cannot produce.

DIRECTIONS.  Radial multipliers outside the HMcode shape (`smooth`, `sharpen`, `step600`,
`step2000`, `bump`) and genuinely phase-changing operators (`nl`, `peakcut`, `phase`, `sys`).
`smooth` is run at two strengths purely as a LINEARITY CONTROL: the direction must be the same
(cosine ~1) or the response is not a direction at all and every arm below is meaningless.

GATE 1.  Every modification is applied to TRAINING maps only; the directions, the nulls, the
projections and the normalisations are all fitted on the training fit split.  A test map's score
is a fixed linear functional of its own feature vector at its own argmin cosmology -- a pure
per-map function, evaluated on test maps and nothing else.

PRE-REGISTERED DECIDING READ, written before the run:
  PRIMARY   out-of-half price of base+arm minus base alone, over the SAME 3 x 2 split-half
            protocol as E147 (base 0.69950 +- 0.00937).  PROMOTE only if the out-of-half gain is
            > +0.005 AND positive in at least 5 of the 6 half-folds.
  CONTROL   RANDOM directions run through the identical machinery.  If a random direction's
            matched filter prices anywhere near a physical one, the filter inherits its score from
            the chi2 machinery and no physical arm below means anything.  This is the control that
            decides whether the experiment is interpretable at all.
  CONTROL   the zero-weight arm must reproduce the base price EXACTLY.
  DIAGNOSTIC rho vs the base score and vs the CNN chi2.  rho >= 0.85 with a null gain is the
            sixth confirmation that the question, not the representation, is saturated -- a
            family-scope kill, not another inconclusive arm.
"""
import json, os, sys, time
import numpy as np
import torch
from scipy.stats import spearmanr

from ood import ChiSquareOoD
from predict_band import FIT_HI, LABELS, RES, zc
import features as F
import features2 as F2
import perturb as P
import scattering as SC
import dimswap as DS
import tmshape as TM
from profshape2 import ridge_fit, ridge_pred
from pricing import three, FPR, MBAR, ANCHOR
from pricing2 import SUBSETS, NREF, nll_chunked
from optw import A_vec, optimise
from nullfix import stream
from gamopt import ramps
from nuisreg import design

DATA = os.environ.get("LENSING_DATA_DIR", "data")
KEYS = ["cnn", "ps", "prior", "cons", "oop5", "oopnu", "b1"]
WARM = np.array([1.13, 1.67, 0.0, 3.23, 0.69, 0.80, 0.73])
NT = 5
SMOKE = int(os.environ.get("ALTDIR_SMOKE", "0"))
N_REAL = 8 if SMOKE else 48     # realizations 0..N-1, inside the FIT split (0..231)

# (tag, kind, strength).  `smooth` twice = the linearity control.
KINDS = [("smoothA", "smooth", 0.75), ("smoothB", "smooth", 1.50),
         ("sharpen", "sharpen", 0.75), ("nl", "nl", 0.04), ("sys", "sys", 0.02),
         ("phase", "phase", 0.04), ("step600", "step600", 0.03),
         ("step2000", "step2000", 0.05), ("bump", "bump", 0.04),
         ("peakcut", "peakcut", 0.06)]

# E237: allow a STRENGTH SWEEP without touching the deployed bank.  ALTDIR_KINDS="tag:kind:a,..."
# replaces KINDS wholesale; extract() caches per out_dir, so a sweep goes to its OWN directory and
# the hashed altdir_s0/resp.npz every earlier run used stays byte-identical.
_KO = os.environ.get("ALTDIR_KINDS", "").strip()
if _KO:
    KINDS = [(t, k, float(a)) for t, k, a in
             (x.split(":") for x in _KO.split(",") if x.strip())]
    print(f"[*] altdir: KINDS overridden by ALTDIR_KINDS -> {KINDS}", flush=True)


def apply_mod(img, kind, a, k, mask_t, gen):
    """Perturbation dispatch.  The four extra kinds are defined HERE, not in perturb.py, so the
    shared library every earlier run hashed stays byte-identical."""
    if kind in ("smooth", "sharpen", "nl", "sys", "phase", "none"):
        return P.apply_perturbation(img, kind, a, k, mask_t, gen)
    xk = torch.fft.rfft2(img)
    if kind in ("step600", "step2000"):
        l0 = 600.0 if kind == "step600" else 2000.0
        t = 1.0 - a * k**2 / (k**2 + l0**2)          # saturating suppression, ell >> l0
        return torch.fft.irfft2(xk * t[None], s=img.shape[-2:])
    if kind == "bump":
        lg = torch.log(k.clamp_min(1.0) / 1500.0)
        t = 1.0 + a * torch.exp(-0.5 * (lg / 0.5) ** 2)
        return torch.fft.irfft2(xk * t[None], s=img.shape[-2:])
    if kind == "peakcut":
        n = mask_t.sum()
        s = ((img**2 * mask_t[None]).sum((1, 2), keepdim=True) / n).clamp_min(1e-30).sqrt()
        return img - a * torch.relu(img - 2.0 * s)   # compress high peaks: phase-changing
    if kind.startswith("baryo"):
        # MAP-LEVEL BARYONIFICATION (arXiv:2505.07949), compensated.  AGN feedback does not delete
        # mass from a halo, it DISPLACES it outward, so the honest operator takes the halo part
        # h = relu(x - 2 sigma) and replaces it by its own smoothed version at angular scale theta.
        # Smoothing conserves the integral, so (h - smooth(h)) has ZERO total mass: this changes the
        # PROFILE SHAPE at fixed mass.  Unlike an HMcode T(k) radial multiplier it is
        # position-dependent and phase-changing, which is exactly E238's recorded reopen condition.
        # `peakcut` is the uncompensated cousin (it removes the mass instead of moving it).
        th = (8.0 if kind == "baryo8" else 4.0) / 60.0 * np.pi / 180.0
        n = mask_t.sum()
        s = ((img**2 * mask_t[None]).sum((1, 2), keepdim=True) / n).clamp_min(1e-30).sqrt()
        hp = torch.relu(img - 2.0 * s) * mask_t[None]
        g = torch.exp(-0.5 * (th * k) ** 2)
        sm = torch.fft.irfft2(torch.fft.rfft2(hp) * g[None], s=img.shape[-2:])
        return img - a * (hp - sm)
    raise ValueError(kind)


# --------------------------------------------------------------------------- extraction
def extract(out_dir, ckpt, batch=32):
    """Per-cosmology MEAN feature vectors for the baseline and every modification.

    Noise is drawn from its OWN generator, re-seeded identically for every variant, so the
    difference between two variants is the pure response of the feature map -- no noise term at
    all.  Differencing also cancels the cosmic variance of the realization.
    """
    cache = os.path.join(out_dir, "resp_smoke.npz" if SMOKE else "resp.npz")
    if os.path.exists(cache):
        print(f"[*] reusing {cache}", flush=True)
        return dict(np.load(cache))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_mask.npy")
    ex1 = F.Extractor(mask, dev)                       # 68 feats: the DEPLOYED ps block lives here
    ex2 = F2.Extractor2(mask, dev, json.load(
        open(f"{RES}/feat2_extract_s0/sigma_ref_features2.json"))["sigma_ref"])
    sca = SC.Scatter(mask, dev)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    a_ck = ck["args"]
    from train_cnn import Net
    from bandpass import apply_band
    net = Net(emb=a_ck["emb"], width=a_ck["width"],
              nout=a_ck.get("nout", a_ck.get("n_labels", 5))).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    assert ck.get("whiten_ref", None) is None, "deployed encoder has no radial whitening"
    mask_t = torch.as_tensor(mask, device=dev, dtype=torch.float64)
    mask_f = mask_t.float()
    midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
    ny, nx = mask.shape

    @torch.no_grad()
    def embed(img64):
        img = apply_band(img64.float(), "high", 12.0, sigma_lo=0.0) * mask_f[None]
        with torch.amp.autocast(dev):
            return net.embed(img[:, None]).float().cpu().numpy()

    arr = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_newrealization.npy", mmap_mode="r")
    nc = arr.shape[0]
    tags = ["none"] + [t for t, _, _ in KINDS]
    n1, n2, nsc, nem = len(F.feature_names()), len(F2.feature_names()), len(SC.names()), 64
    acc = {t: dict(f1=np.zeros((nc, n1)), f2=np.zeros((nc, n2)),
                   sc=np.zeros((nc, nsc)), em=np.zeros((nc, nem))) for t in tags}
    t0 = time.time()
    for i in range(nc):
        block = np.asarray(arr[i, :N_REAL], dtype=np.float32)
        for s in range(0, N_REAL, batch):
            sl = slice(s, min(s + batch, N_REAL))
            v = torch.as_tensor(block[sl], device=dev).to(torch.float64)
            img0 = torch.zeros(v.shape[0], ny * nx, device=dev, dtype=torch.float64)
            img0[:, midx] = v
            img0 = img0.view(-1, ny, nx) * mask_t[None]
            gn = torch.Generator(device=dev)
            gn.manual_seed(31337 + i * 131 + s)
            noise = torch.randn(img0.shape, generator=gn, device=dev,
                                dtype=torch.float64) * F.NOISE_SIGMA
            for tag, kind, a in [("none", "none", 0.0)] + KINDS:
                gp = torch.Generator(device=dev)
                gp.manual_seed(777 + i * 131 + s)     # same for every variant that uses randomness
                im = apply_mod(img0, kind, a, ex1.k, mask_t, gp) * mask_t[None]
                x = (im + noise) * mask_t[None]
                acc[tag]["f1"][i] += ex1(x).sum(0).cpu().numpy()
                acc[tag]["f2"][i] += ex2(x).sum(0).cpu().numpy()
                acc[tag]["sc"][i] += sca(x).sum(0).cpu().numpy()
                acc[tag]["em"][i] += embed(x).sum(0)
        if i % 20 == 0:
            print(f"    cosmo {i}/{nc}  {time.time()-t0:.0f}s", flush=True)
    out = {}
    for t in tags:
        for b in ("f1", "f2", "sc", "em"):
            out[f"{t}__{b}"] = acc[t][b] / N_REAL
    np.savez(cache, **out)
    print(f"[+] extraction done in {time.time()-t0:.0f}s -> {cache}", flush=True)
    return out


# --------------------------------------------------------------------------- matched filter
def prep(det, X, chunk=2000):
    """The part of the score test that does NOT depend on the direction: each map's argmin
    cosmology and its residual there.  Computed once per block, reused by every direction."""
    d = det.d
    z = (np.asarray(X).reshape(-1, d) - det.mu0) / det.sd0
    cs = np.empty(len(z), dtype=np.int64)
    for s in range(0, len(z), chunk):
        dv = z[s:s + chunk, None, :] - det.means[None]
        q = np.einsum("nci,cij,ncj->nc", dv, det.icovs, dv)
        if det.use_logdet:
            q = q + det.logdets[None]
        cs[s:s + chunk] = q.argmin(1)
    return z - det.means[cs], cs


def filters(det, dmat, G, project):
    """-> A (nc, d): the unit-variance score-test filter at every cosmology.

    G: (d, 5) label-response directions in RAW feature units.  The projection is taken in the
    icov_c metric, the only inner product under which "orthogonal to the in-distribution
    response" means anything.
    """
    A = np.zeros_like(dmat)
    Gt = None if G is None else G / det.sd0[:, None]
    for c in range(dmat.shape[0]):
        dt = dmat[c] / det.sd0
        ic = det.icovs[c]
        if project and Gt is not None:
            M = Gt.T @ ic @ Gt + 1e-10 * np.eye(Gt.shape[1])
            dt = dt - Gt @ np.linalg.solve(M, Gt.T @ (ic @ dt))
        nrm = float(dt @ ic @ dt)
        A[c] = (ic @ dt) / max(nrm, 1e-300) ** 0.5
    return A


def filt(dv, cs, A):
    return np.einsum("nd,nd->n", dv, A[cs])


def resp_dirs(tr, lab):
    """The 5 label-response directions of a block, fitted on the fit split (raw units)."""
    d = tr.shape[-1]
    X = tr[:, :FIT_HI].reshape(-1, d)
    Phi = design(lab[:, :FIT_HI, :5].reshape(-1, 5), False)
    B = np.linalg.solve(Phi.T @ Phi + 1e-6 * np.eye(Phi.shape[1]), Phi.T @ X)
    return B[1:6, :].T                                   # (d, 5)


def main():
    out_dir, feat_dir, b1_dir, ckpt = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    lab = np.load(LABELS)
    cosmo = lab[:, 0, :2]
    R = extract(out_dir, ckpt)

    C = TM.components(feat_dir)
    print(f"[+] ctl_rebuild rho_vs_deployed="
          f"{float(spearmanr(C['deployed'], C['held_te']).statistic):+.6f}", flush=True)
    emb_tr, emb_te, _ = C["SRC"]["cnn"]
    ps_tr, ps_te, _ = C["SRC"]["ps"]
    dtr, dte, _ = C["SRC"]["cons"]
    d = emb_tr.shape[-1]

    # ---------------- the deployed E142 base, rebuilt exactly as final1 does ----------------
    FIX = {}
    _, det_cnn03 = three(emb_tr, emb_te, 0.3, cosmo)
    g = lambda X: DS.kde_nll(
        cosmo, cosmo[DS.qmat(det_cnn03, np.asarray(X).reshape(-1, d)).argmin(1)])
    p_ho = g(emb_tr[:, FIT_HI:])
    mp, ip = zc(p_ho)
    FIX["prior"] = {"te": (g(emb_te) - mp) / ip, "ho": (p_ho - mp) / ip}
    TH_tr, TH_te, K7 = C["TH_tr"], C["TH_te"], C["K7"]
    th_tr = np.mean([TH_tr[v] for v in K7], 0)
    th_te = np.mean([TH_te[v] for v in K7], 0)
    th_fit = th_tr[:, :FIT_HI].reshape(-1, NT)
    th_ho = th_tr[:, FIT_HI:].reshape(-1, NT)
    rng = np.random.default_rng(0)
    ridx = rng.choice(len(th_fit), size=min(NREF, len(th_fit)), replace=False)
    for nm in ("oop5", "oopnu"):
        cols = SUBSETS[nm]
        ref = th_fit[np.ix_(ridx, cols)]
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
    TE = np.stack([S[k]["te"] for k in KEYS], 1)
    HO = np.stack([S[k]["ho"] for k in KEYS], 1)

    # pi, anchored on the DEPLOYED streams exactly as every previous run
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
    print(f"[*] pi={pi:.4f}   deployed-weight control {price(anc['W2']):.5f} (server 0.60260)",
          flush=True)

    # ---------------- block directions from the measured responses ----------------
    psm = np.array([n.startswith("logCl") for n in F.feature_names()])
    B2 = F2.BLOCKS()

    def union(pref):
        m = np.zeros_like(B2["ps"])
        for k, v in B2.items():
            if k.startswith(pref) and not k.endswith("_all4"):
                m |= v
        return m
    VIEWM = {"ps": B2["ps"], "pk": union("pk"), "pdf": union("pdf"),
             "mn": union("mn"), "mom": B2["mom"]}
    # frozen ridge predictors, refit exactly as tmshape does
    Y = lab[:, :FIT_HI, :NT].reshape(-1, NT)
    f2tr = np.load(os.path.join(feat_dir, "f2_train.npy")).astype(np.float64)
    scat_tr = np.load(f"{RES}/scat_train_s0/scat.npy").astype(np.float64)
    RAW = {k: f2tr[..., m] for k, m in VIEWM.items()}
    RAW["scat"], RAW["cnn12"] = scat_tr, emb_tr
    PR = {k: ridge_fit(v[:, :FIT_HI].reshape(-1, v.shape[-1]), Y) for k, v in RAW.items()}

    base = {b: R[f"none__{b}"] for b in ("f1", "f2", "sc", "em")}

    def dirs_for(tag):
        """-> per-cosmology direction (nc,dim) for each of the three deployed blocks."""
        D = {b: R[f"{tag}__{b}"] - base[b] for b in base}
        out = {"cnn": D["em"], "ps": D["f1"][:, psm]}
        dth = {}
        for k in RAW:
            src = {"scat": D["sc"], "cnn12": D["em"]}.get(k, None)
            df = src if src is not None else D["f2"][:, VIEWM[k]]
            W, b_, mu, sd = PR[k]
            dth[k] = (df / sd) @ W                       # ridge is affine -> exact response
        M = np.mean([dth[v] for v in K7], 0)
        out["cons"] = np.concatenate([dth[v] - M for v in K7[:-1]], -1)
        return out

    DET = {"cnn": ChiSquareOoD(shrink=0.0, use_logdet=False, eig_floor=0.0).fit(
               emb_tr[:, :FIT_HI], cosmo),
           "ps": ChiSquareOoD(shrink=0.3, use_logdet=False, eig_floor=0.0).fit(
               ps_tr[:, :FIT_HI], cosmo),
           "cons": ChiSquareOoD(shrink=0.0, use_logdet=False, eig_floor=0.0).fit(
               dtr[:, :FIT_HI], cosmo)}
    SRCB = {"cnn": (emb_tr, emb_te), "ps": (ps_tr, ps_te), "cons": (dtr, dte)}
    GRESP = {b: resp_dirs(SRCB[b][0], lab) for b in SRCB}

    # linearity control: the two `smooth` strengths must give the SAME direction
    dA, dB = dirs_for("smoothA"), dirs_for("smoothB")
    for b in ("cnn", "ps", "cons"):
        x, y = dA[b].ravel(), dB[b].ravel()
        cs = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-300))
        print(f"[ctl] linearity {b:5s}: cos(d[0.75], d[1.50]) = {cs:+.4f}", flush=True)

    # ---------------- solo pricing of every arm ----------------
    ARMS, rows = {}, []
    r2 = np.random.default_rng(7)
    CAND = [t for t, _, _ in KINDS if t != "smoothB"]
    # The five LABEL directions are the out-of-prior likelihood-ratio arms: "does a better
    # explanation of this map lie along the T_AGN / f_0 / Delta_z / Om / S8 axis than the grid
    # allows?".  E150 measured that these directions CARRY OoD signal, so this is the arm its
    # result predicts.  For them the projection removes the OTHER four labels only -- that is the
    # profile score test for the named parameter, not an annihilation of the direction itself.
    LABTAGS = ["dOm", "dS8", "dTAGN", "df0", "ddz"]
    RTAGS = [f"RANDCTL{i}" for i in range(5)]
    DIRS = {t: dirs_for(t) for t in CAND}
    for b in ("cnn", "ps", "cons"):
        det = DET[b]
        tr_b, te_b = SRCB[b]
        dimb = tr_b.shape[-1]
        dv_te, cs_te = prep(det, te_b)
        dv_ho, cs_ho = prep(det, tr_b[:, FIT_HI:])
        print(f"[*] block {b}: d={dimb}, argmin-cosmology entropy "
              f"{len(np.unique(cs_te))}/101 distinct on test", flush=True)
        for tag in CAND + LABTAGS + RTAGS:
            Gb = GRESP[b]
            if tag.startswith("RANDCTL"):
                raw = r2.standard_normal((len(cosmo), dimb)) * det.sd0[None]
            elif tag in LABTAGS:
                j = LABTAGS.index(tag)
                raw = np.tile(GRESP[b][:, j], (len(cosmo), 1))
                Gb = np.delete(GRESP[b], j, axis=1)
            else:
                raw = DIRS[tag][b]
            # G = one direction shared by every cosmology (robust: 101 x 48 paired maps behind
            # it); C = the per-cosmology response (48 maps each, so noisier but able to track a
            # cosmology-dependent signature).
            for dmode, dm in (("G", np.tile(raw.mean(0), (len(cosmo), 1))), ("C", raw)):
                for proj in (True, False):
                    A = filters(det, dm, Gb, proj)
                    te = filt(dv_te, cs_te, A)
                    ho = filt(dv_ho, cs_ho, A)
                    for orient, fn in (("pos", lambda v: v), ("neg", lambda v: -v),
                                       ("abs", np.abs)):
                        m, i = zc(fn(ho))
                        v_te, v_ho = (fn(te) - m) / i, (fn(ho) - m) / i
                        nm = f"{b}.{tag}.{dmode}{'P' if proj else 'R'}.{orient}"
                        ARMS[nm] = (v_te, v_ho)
                        rows.append(dict(arm=nm, solo=price(A_vec(v_te, v_ho)),
                                         rho_base=float(spearmanr(v_te, TE @ WARM).statistic),
                                         rho_cnn=float(spearmanr(v_te,
                                                                 S["cnn"]["te"]).statistic)))
    rows.sort(key=lambda r: -r["solo"])
    print(f"\n[*] SOLO price of every arm (random floor 0.0125), best first:", flush=True)
    for r in rows[:28]:
        print(f"      {r['arm']:28s} solo {r['solo']:+.5f}   rho_base {r['rho_base']:+.4f}   "
              f"rho_cnn {r['rho_cnn']:+.4f}", flush=True)
    rc = [r for r in rows if "RANDCTL" in r["arm"]]
    print(f"\n[ctl] RANDOM directions: solo max {max(r['solo'] for r in rc):+.5f}, "
          f"median {np.median([r['solo'] for r in rc]):+.5f}  <-- any physical arm must clear this",
          flush=True)

    # ---------------- GAM stage: the pre-registered deciding read ----------------
    def basis(T_, H_, nk=11):
        qs = np.linspace(50.0, 99.9, nk)
        Bt, Bh = [], []
        for j in range(T_.shape[1]):
            kn = np.percentile(H_[:, j], qs)
            kn = np.maximum.accumulate(kn + 1e-9 * np.arange(len(kn)))
            Bt.append(ramps(T_[:, j], kn))
            Bh.append(ramps(H_[:, j], kn))
        return np.concatenate(Bt, 1), np.concatenate(Bh, 1)

    def gam(T_, H_, w0, idx=None):
        lw, _ = optimise(T_, H_, w0, idx, iters=6, grid=9)
        Bt, Bh = basis(T_, H_)
        nb = Bt.shape[1] // T_.shape[1]
        gw, ga = optimise(Bt, Bh, np.repeat(lw, nb), idx, iters=6, grid=9)
        return Bt, Bh, gw, ga

    def evaluate(T_, H_, w0):
        Bt, Bh, gw, ga = gam(T_, H_, w0)
        oos = []
        for rep in range(1 if SMOKE else 3):
            rr = np.random.default_rng(500 + rep)
            perm = rr.permutation(10000)
            Hh = [perm[:5000], perm[5000:]]
            for f in (0, 1):
                b2, b3, w2, _ = gam(T_, H_, w0, Hh[f])
                oos.append(price(A_vec(b2 @ w2, b3 @ w2, Hh[1 - f])))
        return price(ga), np.array(oos), Bt @ gw

    t1 = time.time()
    full0, oos0, v0 = evaluate(TE, HO, WARM)
    print(f"\n[base] full {full0:.5f}   OUT-OF-HALF {oos0.mean():.5f}±{oos0.std():.5f}   "
          f"({time.time()-t1:.0f}s)", flush=True)

    # candidates: best solo per (block, tag) family, plus every random control, capped at 12
    seen, short = set(), []
    for r in rows:
        b, tag = r["arm"].split(".")[0], r["arm"].split(".")[1]
        if (b, tag) in seen or "RANDCTL" in tag:
            continue
        seen.add((b, tag))
        short.append(r["arm"])
        if len(short) >= (2 if SMOKE else 8):
            break
    # the sign of a physical response is not known a priori, so the SIGN-AGNOSTIC |t| arm of
    # each block is force-included: without it the shortlist is a 2x orientation search on the
    # public set and the promote rule would be reading that search, not the physics.
    for b in (() if SMOKE else ("cnn", "ps", "cons")):
        cands = [r for r in rows if r["arm"].startswith(b + ".")
                 and r["arm"].endswith(".abs") and "RANDCTL" not in r["arm"]]
        if cands and cands[0]["arm"] not in short:
            short.append(cands[0]["arm"])
    if rc and rc[0]["arm"] not in short:
        short.append(rc[0]["arm"])
    res = {}
    for nm in short:
        v_te, v_ho = ARMS[nm]
        T2 = np.concatenate([TE, v_te[:, None]], 1)
        H2 = np.concatenate([HO, v_ho[:, None]], 1)
        f2_, o2, v2 = evaluate(T2, H2, np.append(WARM, 1.0))
        wins = int((o2 > oos0).sum())
        res[nm] = dict(full=f2_, oos=float(o2.mean()), sd=float(o2.std()),
                       d_full=f2_ - full0, d_oos=float(o2.mean() - oos0.mean()), wins=wins,
                       rho_base=float(spearmanr(v2, v0).statistic))
        print(f"  + {nm:28s} full {f2_:.5f} ({f2_-full0:+.5f})   "
              f"OUT-OF-HALF {o2.mean():.5f}±{o2.std():.5f} ({o2.mean()-oos0.mean():+.5f})   "
              f"folds won {wins}/6   rho_vs_base {res[nm]['rho_base']:+.5f}", flush=True)
        np.save(os.path.join(out_dir, f"scores_{nm.replace('.', '_')}.npy"), np.asarray(v2, float))

    best = max(res, key=lambda n: res[n]["d_oos"])
    ok = res[best]["d_oos"] > 0.005 and res[best]["wins"] >= 5
    print(f"\n[*] best arm {best}: d_oos {res[best]['d_oos']:+.5f}, folds {res[best]['wins']}/6 "
          f"-> pre-registered promote rule {'MET' if ok else 'NOT MET'}", flush=True)
    json.dump(dict(pi=pi, base_full=full0, base_oos=float(oos0.mean()), solo=rows, gam=res,
                   best=best, promote=bool(ok)),
              open(os.path.join(out_dir, "altdir.json"), "w"), indent=1)
    print("[+] wrote altdir.json", flush=True)


if __name__ == "__main__":
    main()
