"""e472_actgram.py OUT -- a SECOND readout of the CNN's internal activations: cross-channel
CORRELATION (Gram) structure, where E470's winning stream read only per-channel mean/log-std.

WHY A NEW QUESTION, NOT A RE-READ.  cnn_pca4 (E470, +0.00793) summarises each stage by the
DIAGONAL of its channel second moments.  Co-activation of different learned filters -- which
texture elements occur TOGETHER -- lives off the diagonal and was never read (Sastry & Oore 2020,
Gram-matrix OOD detection).  Channels are mixed by a FIXED seeded Gaussian projection to 32 per
stage (no fit), then per stage: masked covariance of the 32 projected channels -> log-variances
(32) + correlations (496).  Readouts gram_pca4 / gram_pca8: per-stage PCA (fit on the TRAINING
reference), per-cosmology Gaussian, profiled min over 101 -- the house readout.

Same inputs/protocol as e471 (reference 101x232 + kit noise seed 1000+c; null 232..255 seed
424242; independent no-op seed 525252; 6 labelled synthetic families; 4000 organizer-noised
Phase-1 InD maps; 10k public test maps scored one by one).  Fusion reads (nothing fitted on test):
w = op_spread(best9 held-out null)/op_spread(stream null); fused swaps at K in {2900..3800} vs
941857 (the deployed act arm, 0.71042) for (a) replace: 940921 + 0.85 w g, (b) average: 940921 +
0.85 mean(w g, w_act act), (c) add: 941857 + m w g at m 0.25/0.5.  Also band rho vs the act stream.
CONTROL (asserted): the no-op arm must sit at the grid floor (<0.02); the mixing projection is
seeded and saved so a deployment can reproduce it.
GATE 1: every fitted quantity comes from TRAINING maps; each test map is scored alone.
"""
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actdeploy as AD  # noqa: E402
import e309_blindspot as BS  # noqa: E402
import e389_msma as MS  # noqa: E402
import e466_actstream as A  # noqa: E402
from bandpass import apply_band, radial_whiten  # noqa: E402
from train_cnn import Net  # noqa: E402

R = os.path.join(HERE, "results")
PROJ = os.path.dirname(HERE)
SUB = os.path.join(PROJ, "submission", "codabench")
P1_NOISY = os.path.join(os.environ.get("LENSING_DATA_DIR", "data"), "phase1/WIDE12H_bin2_2arcmin_kappa_noisy_test.npy")
NET = os.environ.get("JP_NET", "cnnband_high12_w32_e12_s0")
NPROJ = 32
ARMS = [("none", 0.0), ("phaseband", 0.35), ("postborn", 0.4), ("clippeak", 0.01),
        ("nlpos", 0.15), ("aniso", 0.08), ("compactneg", 8.0)]
KS = (2900, 3048, 3312, 3800)
QS = (0.99, 0.995, 0.999)
SMOKE = int(os.environ.get("JP_SMOKE", "0"))


class GramTaps:
    """Hooks: stage output -> fixed channel projection -> masked [log-var(32), corr-offdiag(496)]."""

    def __init__(self, modules, chans, mask_t, dev):
        self.mask = mask_t[None, None].float()
        self.out = []
        self.P = []
        for li, c in enumerate(chans):
            g = torch.Generator(device="cpu").manual_seed(4720 + li)
            if c <= NPROJ:
                P = torch.eye(c)
            else:
                P = torch.randn(NPROJ, c, generator=g) / np.sqrt(c)
            self.P.append(P.to(dev))
        self.iu = torch.triu_indices(NPROJ, NPROJ, offset=1, device=dev)
        self.hs = [m.register_forward_hook(self._mk(i)) for i, m in enumerate(modules)]
        self.wcache = {}

    def _w(self, H, W):
        k = (H, W)
        if k not in self.wcache:
            self.wcache[k] = Fn.interpolate(self.mask, size=(H, W), mode="area")
        return self.wcache[k]

    def _mk(self, li):
        def hook(mod, inp, out):
            h = torch.einsum("kc,bchw->bkhw", self.P[li], out.float())
            w = self._w(h.shape[-2], h.shape[-1])
            ws = w.sum()
            mu = (h * w).sum((2, 3), keepdim=True) / ws
            d = (h - mu) * w.sqrt()
            B, K = d.shape[:2]
            d = d.reshape(B, K, -1)
            cov = d @ d.transpose(1, 2) / ws                                 # (B, K, K)
            var = torch.diagonal(cov, dim1=1, dim2=2).clamp_min(1e-12)
            corr = cov / torch.sqrt(var[:, :, None] * var[:, None, :])
            self.out.append(torch.cat([0.5 * torch.log(var), corr[:, self.iu[0], self.iu[1]]], 1))
        return hook

    def pop(self):
        o = self.out
        self.out = []
        return o


class Tap:
    def __init__(self, ckpt, mask, dev):
        self.dev = dev
        self.shape = mask.shape
        self.mask_t = torch.as_tensor(mask, device=dev)
        self.midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
        cc = torch.load(ckpt, map_location=dev, weights_only=False)
        a = cc["args"]
        self.a = a
        self.net = Net(emb=a["emb"], width=a["width"], nout=a.get("nout", a.get("n_labels", 5))).to(dev)
        self.net.load_state_dict(cc["model"])
        self.net.eval()
        wr = cc.get("whiten_ref", None)
        self.wref = None if wr is None else torch.as_tensor(wr, device=dev, dtype=torch.float32)
        self.band = a.get("band", "none")
        self.bs, self.bslo = float(a.get("band_sigma", 8.0)), float(a.get("band_sigma_lo", 0.0))
        chans = [self.net.body[i - 1].num_features for i in AD.TAPS]
        self.taps = GramTaps([self.net.body[i] for i in AD.TAPS], chans, self.mask_t, dev)
        k = min(NPROJ, chans[0])
        self.dims = [min(NPROJ, c) + min(NPROJ, c) * (min(NPROJ, c) - 1) // 2 for c in chans]
        assert k == NPROJ

    @torch.no_grad()
    def feats(self, vecs):
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % AD.BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        mt = self.mask_t[None].float()
        out = []
        for i in range(0, len(v), AD.BATCH):
            x = MS.to_img(v[i:i + AD.BATCH], self.midx, self.shape, self.dev) * self.mask_t[None, None].float()
            img = x[:, 0]
            if self.wref is not None and float(self.a.get("whiten_alpha", 0.0)) > 0:
                img = radial_whiten(img, self.wref, float(self.a["whiten_alpha"]),
                                    int(self.a.get("whiten_bins", 48))) * mt
            if self.band != "none":
                img = apply_band(img, self.band, self.bs, sigma_lo=self.bslo) * mt
            self.net.body(img[:, None])
            out.append(torch.cat(self.taps.pop(), 1).cpu().numpy().astype(np.float32))
        return np.concatenate(out)[:n]


def op_spread(x):
    return float(np.quantile(x, 0.999) - np.quantile(x, 0.95))


def rank_desc(v):
    return (-v).argsort(kind="stable").argsort(kind="stable")


def spear(a, b):
    return float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1])


def zvec(p):
    with zipfile.ZipFile(p) as z:
        return np.asarray(json.load(z.open("result.json"))["ood_scores"], dtype=np.float64)


def chunked(tap, arr, lo, hi, step=480):
    return np.concatenate([tap.feats(np.asarray(arr[i:min(i + step, hi)], dtype=np.float32))
                           for i in range(lo, hi, step)])


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    torch.manual_seed(0)
    mask = np.load(A.MASK).astype(bool)
    mask_t = torch.as_tensor(mask, device=dev)
    kmm = np.load(A.TRAIN, mmap_mode="r")
    ncos, ntr, ntest = kmm.shape[0], A.NTR, 10000
    if SMOKE:
        ncos, ntr, ntest = 6, 24, 480
    tap = Tap(os.path.join(R, NET, "cnn.pt"), mask, dev)
    ref = np.concatenate([tap.feats(np.asarray(kmm[c, :ntr], dtype=np.float32)
                                    + np.random.default_rng(1000 + c).standard_normal(
                                        (ntr, kmm.shape[-1])).astype(np.float32) * A.SIGMA)
                          for c in range(ncos)]).astype(np.float64)
    print(f"[*] reference {ref.shape} {time.time()-t0:.0f}s", flush=True)
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
    vec0 = khold.reshape(-1, khold.shape[-1])
    del khold
    noise = (np.random.default_rng(424242).standard_normal(vec0.shape) * A.SIGMA).astype(np.float32)
    null_f = chunked(tap, vec0 + noise, 0, len(vec0)).astype(np.float64)
    arm_f = {}
    for kind, amp in ARMS:
        tag = f"{kind}_{amp:g}"
        if kind == "none":
            mp = vec0 + (np.random.default_rng(525252).standard_normal(vec0.shape) * A.SIGMA).astype(np.float32)
        else:
            m_, _ = BS.build_arm(vec0, mask_t, kind, amp, noise, seed=7 + int(amp * 1000), dev=dev)
            mp = np.asarray(m_, dtype=np.float32)
        arm_f[tag] = chunked(tap, mp, 0, len(mp)).astype(np.float64)
    del noise
    p1 = np.load(P1_NOISY, mmap_mode="r")
    org_f = chunked(tap, p1, 0, 480 if SMOKE else len(p1)).astype(np.float64)
    tv = np.load(A.TEST, mmap_mode="r")
    test_f = chunked(tap, tv, 0, ntest).astype(np.float64)
    print(f"[*] features done {time.time()-t0:.0f}s", flush=True)
    cos_id = np.repeat(np.arange(ncos), BS.R_HI - BS.R_LO)

    bn = np.load(A.BASE_NULL).astype(np.float64)
    ship_noact = zvec(os.path.join(SUB, "940921__pkgfull.zip"))[:ntest]
    ship_act = zvec(os.path.join(SUB, "941857__icn_p4_085.zip"))[:ntest]
    act_t = np.load(os.path.join(R, "e466_actstream_s0", "cnn_pca4_test.npy")).astype(np.float64)[:ntest]
    act_w = 0.5017445107825195
    rs1 = rank_desc(ship_act)
    band = (rs1 >= 2900) & (rs1 < 3800)
    sl = A.layer_slices(tap.dims)
    rng = np.random.default_rng(7)
    res = {"net": NET, "nproj": NPROJ, "dims": tap.dims, "readouts": {}, "smoke": SMOKE}
    for k in (4, 8):
        name = f"gram_pca{k}"
        ps = [A.fit_pca(ref[:, s], k) for s in sl]

        def tr(Z, ps=ps):
            return np.concatenate([A.apply_pca(Z[:, s], p) for s, p in zip(sl, ps)], 1)
        mus, ic = MS.fit_models(tr(ref), ncos, ntr, ridge=1e-6)
        params = {"layer_idx": np.arange(len(sl)), "layer_bounds": np.array([[s.start, s.stop] for s in sl])}
        for j, p in enumerate(ps):
            params[f"mu{j}"], params[f"sd{j}"], params[f"V{j}"] = p
        for j, P in enumerate(tap.taps.P):
            params[f"proj{j}"] = P.cpu().numpy()
        np.savez_compressed(os.path.join(out, f"{name}_model.npz"), mus=mus, icovs=ic,
                            pooled=np.array(False), **params)
        null = A.profiled_gpu(tr(null_f), mus, ic, dev)
        row = {}
        for tag, f in arm_f.items():
            row[tag] = BS.tpr_curve(A.profiled_gpu(tr(f), mus, ic, dev), null)["grid_mean"]
        org = A.profiled_gpu(tr(org_f), mus, ic, dev)
        ts = A.profiled_gpu(tr(test_f), mus, ic, dev)
        row["org_exceed"] = {str(q): float((org > np.quantile(null, q)).mean()) for q in QS}
        Zn = tr(null_f)
        own, rnd = np.empty(len(cos_id)), np.empty(len(cos_id))
        other = np.array([rng.choice([c2 for c2 in range(ncos) if c2 != c]) for c in range(ncos)])
        for c in range(ncos):
            s_ = cos_id == c
            keep = np.array([c2 for c2 in range(ncos) if c2 != c])
            keep_r = np.array([c2 for c2 in range(ncos) if c2 != other[c]])
            own[s_] = A.profiled_gpu(Zn[s_], mus[keep], ic[keep], dev)
            rnd[s_] = A.profiled_gpu(Zn[s_], mus[keep_r], ic[keep_r], dev)
        thr = np.quantile(null, 0.999)
        row["loo_lift"] = float(((own > thr).mean() + 1 / len(own)) / ((rnd > thr).mean() + 1 / len(own)))
        w = op_spread(bn) / op_spread(null)
        row["w_train"] = w
        row["band_rho_vs_act"] = spear(ts[band], act_t[band]) if band.any() else None
        row["band_rho_vs_shipped"] = spear(ts[band], ship_act[band]) if band.any() else None
        arms = {"replace_085": ship_noact + 0.85 * w * ts,
                "avg_085": ship_noact + 0.85 * 0.5 * (w * ts + act_w * act_t),
                "add_025": ship_act + 0.25 * w * ts,
                "add_05": ship_act + 0.5 * w * ts}
        row["swaps_vs_941857"] = {}
        for an, f in arms.items():
            rf = rank_desc(f)
            row["swaps_vs_941857"][an] = {str(K): int(((rf < K) & (rs1 >= K)).sum()) for K in KS}
            np.save(os.path.join(out, f"{name}_{an}.npy"), f)
        np.save(os.path.join(out, f"{name}_test.npy"), ts)
        np.save(os.path.join(out, f"{name}_null.npy"), null)
        np.save(os.path.join(out, f"{name}_org.npy"), org)
        res["readouts"][name] = row
        print(f"[+] {name}: none {row['none_0']:.4f} postb {row['postborn_0.4']:.3f} clip "
              f"{row['clippeak_0.01']:.3f} nlpos {row['nlpos_0.15']:.3f} aniso {row['aniso_0.08']:.3f} "
              f"compneg {row['compactneg_8']:.3f} pb.35 {row['phaseband_0.35']:.3f} · org q999 "
              f"{row['org_exceed']['0.999']:.4f} · loo {row['loo_lift']:.2f} · band-rho act "
              f"{row['band_rho_vs_act']} · swaps K3048 "
              + " ".join(f"{an}:{v['3048']}" for an, v in row["swaps_vs_941857"].items()), flush=True)
    res["ctl_none_max"] = max(r["none_0"] for r in res["readouts"].values())
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e472.json"), "w"), indent=1)
    if not SMOKE:
        assert res["ctl_none_max"] < 0.02, "no-op arm off the grid floor"
    print(f"[+] done {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
