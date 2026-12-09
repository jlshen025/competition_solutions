"""Add the PRIOR term the profiled chi2 throws away, and test it against out-of-prior OoD.

TWO THINGS MOTIVATE THIS.

(1) A statistical gap in the current detector. The Bayesian evidence is
        p(x) = int p(x|theta) pi(theta) dtheta  ~  p(x|theta_hat) * pi(theta_hat) * vol,
    but the shipped score keeps only the RESIDUAL min_theta chi2(x,theta) and discards
    WHERE the fit landed. A map whose best fit sits at the very edge of the training prior
    is suspicious even when it fits well there. E11 tested marginalising over the 101-point
    empirical grid, which cannot express "outside the prior" at all -- so that null result
    does not cover this term.

(2) A hypothesis about what the hidden OoD actually is. arXiv:2605.14791, which uses this
    exact competition as a benchmark, describes it as "maps simulated with parameter
    distributions different from those used in the training set". The competition's own
    white paper says "different physical assumptions", which is not the same claim, so this
    is a HYPOTHESIS to test, not a fact to build on. If it is right, out-of-prior parameter
    values are the target and theta_hat's LOCATION is the natural discriminator; the
    goodness-of-fit residual is then close to blind, because such a map fits fine at the
    nearest in-prior cosmology -- which is exactly the E12 absorption mechanism.

The hedge is to keep both terms: residual (covers different-physics OoD) plus prior (covers
out-of-prior-parameter OoD). lam=0 is the no-op control and must reproduce the shipped score.

VALIDATION SPLIT. Out-of-prior OoD is built for free from the training set: fit the detector
on INTERIOR cosmologies only, then score held-out realisations of the OUTER-shell
cosmologies as OoD and held-out realisations of interior ones as InD. No new simulation.

DQ: prior, detector and penalty are all fit on training data; a map's score uses only that map.
"""
import argparse, json, os
import numpy as np

from ood import ChiSquareOoD
from scorer import phase2_score

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LABELS = os.path.join(os.environ.get("LENSING_DATA_DIR", "data"), "label_newrealization.npy")
FIT_HI = 232


def kde_nll(train_pts, q, bw=None):
    """-log KDE density of the training cosmologies, evaluated at q."""
    sd = train_pts.std(0)
    if bw is None:
        bw = sd * len(train_pts) ** (-1.0 / 6.0) * 1.2
    z = (q[:, None, :] - train_pts[None]) / bw[None, None]
    e = -0.5 * (z**2).sum(2)
    m = e.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(e - m).sum(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-block", default="cnnA")
    ap.add_argument("--outer-frac", type=float, default=0.25,
                    help="fraction of cosmologies (furthest from the prior centroid) held "
                         "out as the OUT-OF-PRIOR OoD set")
    ap.add_argument("--n-real", type=int, default=24)
    ap.add_argument("--lams", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--fams", nargs="+",
                    default=["phase_str03", "nl_str005", "smooth_str05", "sharpen_str05",
                             "smooth_str1", "sharpen_str1", "sys_str015"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cosmo = np.load(LABELS)[:, 0, :2]
    emb = np.load(f"{RES}/{args.emb_block}_train/emb.npy")
    d = emb.shape[2]

    # ---- outer shell = furthest from the prior centroid in standardised units -----
    cz = (cosmo - cosmo.mean(0)) / cosmo.std(0)
    rad = np.linalg.norm(cz, axis=1)
    n_out = int(round(args.outer_frac * len(cosmo)))
    outer = np.argsort(-rad)[:n_out]
    inner = np.setdiff1d(np.arange(len(cosmo)), outer)
    print(f"[*] {len(inner)} interior / {len(outer)} outer cosmologies "
          f"(radius cut at {rad[outer].min():.2f} sigma)", flush=True)

    det = ChiSquareOoD(shrink=0.3).fit(emb[np.ix_(inner)][:, :FIT_HI], cosmo[inner])
    prior_pts = cosmo[inner]

    def stats(E):
        z = (E.reshape(-1, d) - det.mu0) / det.sd0
        dv = z[:, None, :] - det.means[None]
        q = np.einsum("nci,cij,ncj->nc", dv, det.icovs, dv) + det.logdets[None]
        j = q.argmin(1)
        return q.min(1), kde_nll(prior_pts, prior_pts[j])

    # training reference for standardising both terms (interior fit realisations)
    qtr, ptr = stats(emb[np.ix_(inner)][:, :FIT_HI])
    zq = lambda v: (v - np.median(qtr)) / max(np.subtract(*np.percentile(qtr, [75, 25])), 1e-12)
    zp = lambda v: (v - np.median(ptr)) / max(np.subtract(*np.percentile(ptr, [75, 25])), 1e-12)

    # ---- setting A: OUT-OF-PRIOR OoD (held-out outer cosmologies) ------------------
    ind_A = stats(emb[np.ix_(inner)][:, FIT_HI:FIT_HI + args.n_real])
    ood_A = stats(emb[np.ix_(outer)][:, FIT_HI:FIT_HI + args.n_real])

    # ---- setting B: the usual map-perturbation families (interior cosmologies only) -
    ctrl = np.load(f"{RES}/{args.emb_block}pert_none_str0_s777/emb.npy")[np.ix_(inner)][:, :args.n_real]
    ind_B = stats(ctrl)
    ood_B = {}
    for f in args.fams:
        p = f"{RES}/{args.emb_block}pert_{f}_s777/emb.npy"
        if os.path.exists(p):
            ood_B[f] = stats(np.load(p)[np.ix_(inner)][:, :args.n_real])

    sc = lambda a, b: phase2_score(np.r_[np.zeros(a.size), np.ones(b.size)], np.r_[a, b])
    rows = []
    for lam in args.lams:
        f = lambda s: zq(s[0]) + lam * zp(s[1])
        a = sc(f(ind_A), f(ood_A))
        per = {k: sc(f(ind_B), f(v)) for k, v in ood_B.items()}
        mB = float(np.mean(list(per.values())))
        h = len(f(ind_B)) // 2
        ctl = sc(f(ind_B)[:h], f(ind_B)[h:])
        rows.append(dict(lam=lam, out_of_prior=a, pert_mean=mB, control=ctl, per_family=per))
        print(f"lam={lam:5.2f} ctrl={ctl:.4f}  OUT-OF-PRIOR={a:.4f}   pert_mean={mB:.4f}  " +
              "  ".join(f"{k.split('_')[0][:5]}{k.split('_')[1]}={per[k]:.3f}" for k in per),
              flush=True)

    print("\n[read] lam=0 is the no-op control (current shipped statistic). A prior term that "
          "lifts OUT-OF-PRIOR without costing pert_mean is a free hedge against the "
          "arXiv:2605.14791 reading of the hidden OoD.")
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
