"""Test-set score vectors for the high-pass base (E26) and its ensembles.

E26 is the first replicated positive in this project: training the SAME CNN on the
high-pass map beats the raw map by +0.0437 on f0_high and +0.0247 on cosmo_edge, both 1.7x
the measured per-arm seed sd and same-signed on all 3 matched seeds, with the negative
control (O12) confirming the battery does not fabricate separation.

But its SERVER value is unknown - the physical battery has no server anchors - so these go
out as slot experiments, not as a promotion.

Candidates, each isolating one thing:
  bandhi_prior1        the new base alone, the exact analogue of the held-best recipe
  bandhi_cnnA_prior1   score-fusion of the two STRONG structurally-different streams.  This
                       is E21's own reopen condition: fusion was refuted there because base
                       (0.011-0.024) and scat (0.005-0.045) sat at the random floor on
                       physical OoD, so they imported false positives and no signal.  bandHi
                       is at 0.435 on f0 - a stream with its own signal, which is exactly the
                       case E21 left open.
  bandhi3_prior1       the 3 high-pass seeds ensembled (tests whether seed-ensembling helps
                       on this base, where it did NOT on the raw base)

`held_recheck` reproduces sub 914286 and must return rho=+1.0000 as the no-op control.
Gate 1: every constant fit on TRAINING data; each map's score is a pure function of that map.
"""
import argparse, json, os
import numpy as np

from ood import ChiSquareOoD
from prior_term import kde_nll

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LABELS = os.path.join(os.environ.get("LENSING_DATA_DIR", "data"), "label_newrealization.npy")
FIT_HI = 232


def zc(v):
    return float(np.median(v)), float(max(np.subtract(*np.percentile(v, [75, 25])), 1e-12))


def stream(tag, cosmo):
    """-> (z_test, z_prior_test) for one embedding block, normalised on held-out InD."""
    tr = np.load(f"{RES}/{tag}_train/emb.npy")
    te = np.load(f"{RES}/{tag}_test/emb.npy")
    d = tr.shape[-1]
    det = ChiSquareOoD(shrink=0.3, use_logdet=True, eig_floor=0.0).fit(tr[:, :FIT_HI], cosmo)

    def q(E):
        z = (E.reshape(-1, d) - det.mu0) / det.sd0
        dv = z[:, None, :] - det.means[None]
        m = np.einsum("nci,cij,ncj->nc", dv, det.icovs, dv) + det.logdets[None]
        return m.min(1), m.argmin(1)

    q_ho, j_ho = q(tr[:, FIT_HI:])
    q_te, j_te = q(te)
    mq, iq = zc(q_ho)
    mp, ip = zc(kde_nll(cosmo, cosmo[j_ho]))
    return ((q_te - mq) / iq,
            (kde_nll(cosmo, cosmo[j_te]) - mp) / ip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    cosmo = np.load(LABELS)[:, 0, :2]

    S = {}
    for t in ("cnnA", "bandHi", "bandHi1", "bandHi2", "bandH4a", "bandH4b"):
        S[t] = stream(t, cosmo)
        print(f"[*] {t:8s} z[{S[t][0].min():7.2f},{S[t][0].max():8.2f}]", flush=True)

    held = S["cnnA"][0] + 1.0 * S["cnnA"][1]          # == sub 914286
    zp = S["bandHi"][1]
    zp4 = S["bandH4a"][1]
    hi3 = (S["bandHi"][0] + S["bandHi1"][0] + S["bandHi2"][0]) / 3
    h4_2 = .5 * (S["bandH4a"][0] + S["bandH4b"][0])
    out = {
        "held_recheck":       held,
        "bandhi_prior1":      S["bandHi"][0] + zp,
        "bandhi_cnnA_prior1": .5 * (S["bandHi"][0] + S["cnnA"][0]) + zp,
        "bandhi3_prior1":     hi3 + zp,
        # sigma=4 arcmin: the swept optimum, ~2x the sigma=8 paired gain on f0/cosmo_edge
        "bandh4_prior1":      S["bandH4a"][0] + zp4,
        "bandh4_cnnA_prior1": .5 * (S["bandH4a"][0] + S["cnnA"][0]) + zp4,
        "bandh4x2_prior1":    h4_2 + zp4,
    }

    from scipy.stats import spearmanr
    meta = {}
    for k, v in out.items():
        v = np.asarray(v, float)
        assert v.shape == (10000,) and np.isfinite(v).all(), (k, v.shape)
        np.save(os.path.join(args.out_dir, f"scores_{k}.npy"), v)
        r = float(spearmanr(held, v).statistic)
        meta[k] = dict(rho_vs_heldbest=r, unique=int(len(np.unique(v))))
        flag = "  <-- NEAR-DUPLICATE, do not spend a slot" if r > 0.999 else ""
        print(f"[+] {k:22s} rho_vs_held={r:+.4f} uniq={meta[k]['unique']}{flag}", flush=True)
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
