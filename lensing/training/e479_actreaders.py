"""e479_actreaders.py OUT -- screen a THIRD member for the act leg: more readouts of CNN internals,
each fused as the 3rd member of the dose-normalised average that scored 0.71314 (942028).

The act leg's two members (E470 moments, E478 Gram) both paid; both read the SUPERVISED CNN's
stage outputs.  Candidate third readouts, all from ONE forward pass per net (hooks on the 5
stage-end GELUs, fp32, fixed batch 32, survey-mask area weights):
  gramB   Gram as E478 but a DIFFERENT fixed 32-channel projection (seed 4790+j)   -- same question,
          new random view (tests whether E478's gain is projection-specific)
  gram64  Gram on a 64-channel projection (stages with <=64 channels use identity)   -- more of it
  xstage  cross-STAGE correlations: stage j's 32-projected channels area-pooled to stage j+1's
          grid, correlated with stage j+1's 32-projected channels (4 pairs x 1024)   -- coupling
          ACROSS scales, which no member reads (the non-Gaussian mode-coupling question)
  hmom    per-channel masked skewness + excess kurtosis                               -- the 3rd/4th
          moments the moments member (mean, log-std) does not read
and, on the noise-augmented net (`cnnband_high12_aug15_w32_e12_s0`, E475's one distinct net):
  aug_mom / aug_gram  its moments + Gram readouts.
Readout per candidate: per-stage (per-pair) standardise + PCA-8 on the TRAINING reference, a
per-cosmology Gaussian chi2 minimised over the 101 cosmologies (the house readout).

Protocol identical to e471/e472: reference 101 x 232 + kit noise seed 1000+c; null 232..255 +
noise 424242 (the SAME draw as the members' nulls, so paired averages are exact); independent
no-op draw 525252; 6 labelled families; 4000 organizer-noised Phase-1 InD maps; 10k public maps.
Fusion (nothing fitted on test): v = mean(w_act act, w_g8 g8, w_x x), w_c = op_spread(best9 null)
/ op_spread(mean of the w-scaled nulls), fused = 940921 + 0.85 w_c v; swaps vs 942028 at 4 K's;
also the 2-member arm rebuilt here must reproduce 942028 (CONTROL, asserted, 0 swaps).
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
SHIPPED = "cnnband_high12_w32_e12_s0"
AUG = "cnnband_high12_aug15_w32_e12_s0"
ARMS = [("none", 0.0), ("phaseband", 0.35), ("postborn", 0.4), ("clippeak", 0.01),
        ("nlpos", 0.15), ("aniso", 0.08), ("compactneg", 8.0)]
KS = (2900, 3048, 3312, 3800)
QS = (0.99, 0.995, 0.999)
SMOKE = int(os.environ.get("JP_SMOKE", "0"))
W_ACT, W_G8 = 0.5017445107825195, 0.24512777603199565


def proj_mats(chans, k, seed0):
    out = []
    for j, c in enumerate(chans):
        if c <= k:
            out.append(torch.eye(c))
        else:
            g = torch.Generator(device="cpu").manual_seed(seed0 + j)
            out.append(torch.randn(k, c, generator=g) / np.sqrt(c))
    return out


class Reader:
    """Collects, per forward pass, one readout's per-map statistics from the 5 stage outputs."""

    def __init__(self, kind, chans, dev, k=32, seed0=0):
        self.kind, self.dev = kind, dev
        self.P = [p.to(dev) for p in proj_mats(chans, k, seed0)] if kind in ("gram", "xstage") else None
        self.k = [min(k, c) for c in chans]
        if kind == "gram":
            self.dims = [kk + kk * (kk - 1) // 2 for kk in self.k]
        elif kind == "xstage":
            self.dims = [self.k[j] * self.k[j + 1] for j in range(len(chans) - 1)]
        elif kind == "hmom":
            self.dims = [2 * c for c in chans]
        elif kind == "mom":
            self.dims = [2 * c for c in chans]
        else:
            raise ValueError(kind)

    def __call__(self, hs, ws):
        """hs: list of 5 (B,C,H,W) fp32 stage outputs; ws: matching (1,1,H,W) area mask weights."""
        feats = []
        if self.kind == "mom":
            for h, w in zip(hs, ws):
                s = w.sum()
                mu = (h * w).sum((2, 3)) / s
                var = (((h - mu[:, :, None, None]) ** 2) * w).sum((2, 3)) / s
                feats.append(torch.cat([mu, 0.5 * torch.log(var + 1e-12)], 1))
        elif self.kind == "hmom":
            for h, w in zip(hs, ws):
                s = w.sum()
                mu = (h * w).sum((2, 3), keepdim=True) / s
                d = h - mu
                m2 = ((d ** 2) * w).sum((2, 3)) / s
                m3 = ((d ** 3) * w).sum((2, 3)) / s
                m4 = ((d ** 4) * w).sum((2, 3)) / s
                sd = torch.sqrt(m2 + 1e-12)
                feats.append(torch.cat([m3 / sd ** 3, m4 / (m2 ** 2 + 1e-24) - 3.0], 1))
        elif self.kind == "gram":
            for j, (h, w) in enumerate(zip(hs, ws)):
                z = torch.einsum("kc,bchw->bkhw", self.P[j], h)
                s = w.sum()
                mu = (z * w).sum((2, 3), keepdim=True) / s
                d = ((z - mu) * w.sqrt()).reshape(z.shape[0], z.shape[1], -1)
                cov = d @ d.transpose(1, 2) / s
                var = torch.diagonal(cov, dim1=1, dim2=2).clamp_min(1e-12)
                corr = cov / torch.sqrt(var[:, :, None] * var[:, None, :])
                iu = torch.triu_indices(z.shape[1], z.shape[1], offset=1, device=h.device)
                feats.append(torch.cat([0.5 * torch.log(var), corr[:, iu[0], iu[1]]], 1))
        elif self.kind == "xstage":
            zs = [torch.einsum("kc,bchw->bkhw", self.P[j], h) for j, h in enumerate(hs)]
            for j in range(len(hs) - 1):
                a, b = zs[j], zs[j + 1]
                a = Fn.adaptive_avg_pool2d(a * ws[j], b.shape[-2:])
                wa = Fn.adaptive_avg_pool2d(ws[j], b.shape[-2:]).clamp_min(1e-12)
                a = a / wa
                w = ws[j + 1]
                s = w.sum()
                am = (a * w).sum((2, 3), keepdim=True) / s
                bm = (b * w).sum((2, 3), keepdim=True) / s
                da = ((a - am) * w.sqrt()).reshape(a.shape[0], a.shape[1], -1)
                db = ((b - bm) * w.sqrt()).reshape(b.shape[0], b.shape[1], -1)
                cov = da @ db.transpose(1, 2) / s
                va = (da ** 2).sum(2) / s
                vb = (db ** 2).sum(2) / s
                corr = cov / torch.sqrt(va[:, :, None].clamp_min(1e-12) * vb[:, None, :].clamp_min(1e-12))
                feats.append(corr.reshape(corr.shape[0], -1))
        return torch.cat(feats, 1)


class Net5:
    def __init__(self, run, mask, dev):
        self.dev = dev
        self.shape = mask.shape
        self.mask_t = torch.as_tensor(mask, device=dev)
        self.midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
        cc = torch.load(os.path.join(R, run, "cnn.pt"), map_location=dev, weights_only=False)
        a = cc["args"]
        self.a = a
        self.net = Net(emb=a["emb"], width=a["width"], nout=a.get("nout", a.get("n_labels", 5))).to(dev)
        self.net.load_state_dict(cc["model"])
        self.net.eval()
        wr = cc.get("whiten_ref", None)
        self.wref = None if wr is None else torch.as_tensor(wr, device=dev, dtype=torch.float32)
        self.band = a.get("band", "none")
        self.bs, self.bslo = float(a.get("band_sigma", 8.0)), float(a.get("band_sigma_lo", 0.0))
        self.chans = [self.net.body[i - 1].num_features for i in AD.TAPS]
        self.buf = []
        for i in AD.TAPS:
            self.net.body[i].register_forward_hook(lambda m, inp, out: self.buf.append(out.float()))
        self.wcache = {}

    def _w(self, H, W):
        if (H, W) not in self.wcache:
            self.wcache[(H, W)] = Fn.interpolate(self.mask_t[None, None].float(), size=(H, W), mode="area")
        return self.wcache[(H, W)]

    @torch.no_grad()
    def feats(self, vecs, readers):
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % AD.BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        mt = self.mask_t[None].float()
        outs = {k: [] for k in readers}
        for i in range(0, len(v), AD.BATCH):
            x = MS.to_img(v[i:i + AD.BATCH], self.midx, self.shape, self.dev) * self.mask_t[None, None].float()
            img = x[:, 0]
            if self.wref is not None and float(self.a.get("whiten_alpha", 0.0)) > 0:
                img = radial_whiten(img, self.wref, float(self.a["whiten_alpha"]),
                                    int(self.a.get("whiten_bins", 48))) * mt
            if self.band != "none":
                img = apply_band(img, self.band, self.bs, sigma_lo=self.bslo) * mt
            self.buf = []
            self.net.body(img[:, None])
            hs = self.buf
            ws = [self._w(h.shape[-2], h.shape[-1]) for h in hs]
            for k, rd in readers.items():
                outs[k].append(rd(hs, ws).cpu().numpy().astype(np.float32))
        return {k: np.concatenate(o)[:n] for k, o in outs.items()}


def op_spread(x):
    return float(np.quantile(x, 0.999) - np.quantile(x, 0.95))


def rank_desc(v):
    return (-v).argsort(kind="stable").argsort(kind="stable")


def spear(a, b):
    return float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1])


def zvec(p):
    with zipfile.ZipFile(p) as z:
        return np.asarray(json.load(z.open("result.json"))["ood_scores"], dtype=np.float64)


def run_pops(net, readers, kmm, ncos, ntr, pops):
    """features for every population, per reader: {reader: {pop: array}}"""
    res = {k: {} for k in readers}
    ref = {k: [] for k in readers}
    for c in range(ncos):
        v = (np.asarray(kmm[c, :ntr], dtype=np.float32) + np.random.default_rng(1000 + c)
             .standard_normal((ntr, kmm.shape[-1])).astype(np.float32) * A.SIGMA)
        f = net.feats(v, readers)
        for k in readers:
            ref[k].append(f[k])
    for k in readers:
        res[k]["ref"] = np.concatenate(ref[k])
    for pname, arr, n in pops:
        parts = {k: [] for k in readers}
        for i in range(0, n, 480):
            f = net.feats(np.asarray(arr[i:min(i + 480, n)], dtype=np.float32), readers)
            for k in readers:
                parts[k].append(f[k])
        for k in readers:
            res[k][pname] = np.concatenate(parts[k])
    return res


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
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
    vec0 = khold.reshape(-1, khold.shape[-1])
    del khold
    noise = (np.random.default_rng(424242).standard_normal(vec0.shape) * A.SIGMA).astype(np.float32)
    pops = [("null", vec0 + noise, len(vec0))]
    for kind, amp in ARMS:
        tag = f"{kind}_{amp:g}"
        if kind == "none":
            mp = vec0 + (np.random.default_rng(525252).standard_normal(vec0.shape) * A.SIGMA).astype(np.float32)
        else:
            m_, _ = BS.build_arm(vec0, mask_t, kind, amp, noise, seed=7 + int(amp * 1000), dev=dev)
            mp = np.asarray(m_, dtype=np.float32)
        pops.append((tag, mp, len(mp)))
    p1 = np.load(P1_NOISY, mmap_mode="r")
    tv = np.load(A.TEST, mmap_mode="r")
    pops += [("org", p1, 480 if SMOKE else len(p1)), ("test", tv, ntest)]

    feats = {}
    ns = Net5(SHIPPED, mask, dev)
    rd = {"gramB": Reader("gram", ns.chans, dev, 32, 4790), "gram64": Reader("gram", ns.chans, dev, 64, 4800),
          "xstage": Reader("xstage", ns.chans, dev, 32, 4720), "hmom": Reader("hmom", ns.chans, dev)}
    F = run_pops(ns, rd, kmm, ncos, ntr, pops)
    feats.update({k: (F[k], rd[k].dims) for k in rd})
    print(f"[*] shipped-net features {time.time()-t0:.0f}s", flush=True)
    del ns, F
    na = Net5(AUG, mask, dev)
    rda = {"aug_mom": Reader("mom", na.chans, dev), "aug_gram": Reader("gram", na.chans, dev, 32, 4720)}
    F = run_pops(na, rda, kmm, ncos, ntr, pops)
    feats.update({k: (F[k], rda[k].dims) for k in rda})
    print(f"[*] aug-net features {time.time()-t0:.0f}s", flush=True)
    del na, F

    bn = np.load(A.BASE_NULL).astype(np.float64)
    b0 = zvec(os.path.join(SUB, "940921__pkgfull.zip"))[:ntest]
    b2 = zvec(os.path.join(SUB, "942028__g8n_085.zip"))[:ntest]
    rs2 = rank_desc(b2)
    band = (rs2 >= 2900) & (rs2 < 3800)
    act_t = np.load(os.path.join(R, "e466_actstream_s0", "cnn_pca4_test.npy")).astype(np.float64)[:ntest]
    act_n = np.load(os.path.join(R, "e466_actstream_s0", "cnn_pca4_null.npy")).astype(np.float64)
    g8_t = np.load(os.path.join(R, "e472_actgram_s0", "gram_pca8_test.npy")).astype(np.float64)[:ntest]
    g8_n = np.load(os.path.join(R, "e472_actgram_s0", "gram_pca8_null.npy")).astype(np.float64)
    act_o = np.load(os.path.join(R, "e469_actrobust_s0", "cnn_pca4_org.npy")).astype(np.float64)
    g8_o = np.load(os.path.join(R, "e472_actgram_s0", "gram_pca8_org.npy")).astype(np.float64)
    two_n = 0.5 * (W_ACT * act_n + W_G8 * g8_n)
    two_t = 0.5 * (W_ACT * act_t + W_G8 * g8_t)
    wc2 = op_spread(bn) / op_spread(two_n) if not SMOKE else 1.0
    res = {"wc2": wc2, "readouts": {}, "smoke": SMOKE}
    if not SMOKE:
        ctl = rank_desc(b0 + 0.85 * wc2 * two_t)
        res["ctl_2member_swaps_vs_942028"] = {str(K): int(((ctl < K) & (rs2 >= K)).sum()) for K in KS}
        print(f"[*] CONTROL 2-member rebuild vs 942028: {res['ctl_2member_swaps_vs_942028']} "
              f"(wc2 {wc2:.10f})", flush=True)
    cos_id = np.repeat(np.arange(ncos), BS.R_HI - BS.R_LO)
    rng = np.random.default_rng(7)
    for name, (P, dims) in feats.items():
        sl = A.layer_slices(dims)
        ref = P["ref"].astype(np.float64)
        ps = [A.fit_pca(ref[:, s], 8) for s in sl]

        def tr(Z, ps=ps, sl=sl):
            Z = Z.astype(np.float64)
            return np.concatenate([A.apply_pca(Z[:, s], p) for s, p in zip(sl, ps)], 1)
        mus, ic = MS.fit_models(tr(ref), ncos, ntr, ridge=1e-6)
        del ref
        sc = {pn: A.profiled_gpu(tr(P[pn]), mus, ic, dev) for pn in P if pn != "ref"}
        null = sc["null"]
        row = {"d_raw": int(sum(dims))}
        for kind, amp in ARMS:
            tag = f"{kind}_{amp:g}"
            row[tag] = BS.tpr_curve(sc[tag], null)["grid_mean"]
        row["org_exceed"] = {str(q): float((sc["org"] > np.quantile(null, q)).mean()) for q in QS}
        Zn = tr(P["null"])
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
        ts = sc["test"]
        row["band_rho_vs_act"] = spear(ts[band], act_t[band]) if band.any() else None
        row["band_rho_vs_g8"] = spear(ts[band], g8_t[band]) if band.any() else None
        nn_, no_ = len(null), len(sc["org"])      # == 2424 / 4000 except in the smoke
        assert SMOKE or (nn_ == len(act_n) and no_ == len(act_o)), (nn_, no_)
        three_n = (W_ACT * act_n[:nn_] + W_G8 * g8_n[:nn_] + w * null) / 3.0
        three_t = (W_ACT * act_t + W_G8 * g8_t + w * ts) / 3.0
        three_o = (W_ACT * act_o[:no_] + W_G8 * g8_o[:no_] + w * sc["org"]) / 3.0
        wc3 = op_spread(bn) / op_spread(three_n)
        row["wc3"] = wc3
        row["three_org_q999"] = float((three_o > np.quantile(three_n, 0.999)).mean())
        row["swaps_vs_942028"] = {}
        for m in (0.85, 1.0):
            f = b0 + m * wc3 * three_t
            rf = rank_desc(f)
            row["swaps_vs_942028"][f"m{m:g}"] = {str(K): int(((rf < K) & (rs2 >= K)).sum()) for K in KS}
            np.save(os.path.join(out, f"three_{name}_m{m:g}.npy"), f)
        np.save(os.path.join(out, f"{name}_test.npy"), ts)
        np.save(os.path.join(out, f"{name}_null.npy"), null)
        np.save(os.path.join(out, f"{name}_org.npy"), sc["org"])
        params = {"layer_idx": np.arange(len(sl)), "layer_bounds": np.array([[s.start, s.stop] for s in sl])}
        for j, p in enumerate(ps):
            params[f"mu{j}"], params[f"sd{j}"], params[f"V{j}"] = p
        np.savez_compressed(os.path.join(out, f"{name}_model.npz"), mus=mus, icovs=ic,
                            pooled=np.array(False), **params)
        res["readouts"][name] = row
        print(f"[+] {name:>9s} none {row['none_0']:.4f} postb {row['postborn_0.4']:.3f} clip "
              f"{row['clippeak_0.01']:.3f} nlpos {row['nlpos_0.15']:.3f} pb.35 {row['phaseband_0.35']:.3f} "
              f"· org q999 {row['org_exceed']['0.999']:.4f} (3-mem {row['three_org_q999']:.4f}) · loo "
              f"{row['loo_lift']:.2f} · rho act {row['band_rho_vs_act']} g8 {row['band_rho_vs_g8']} · "
              f"3-member swaps vs 942028 K3048 m.85 {row['swaps_vs_942028']['m0.85']['3048']} "
              f"m1 {row['swaps_vs_942028']['m1']['3048']}", flush=True)
        json.dump(res, open(os.path.join(out, "e479.json"), "w"), indent=1)
    res["ctl_none_max"] = max(r["none_0"] for r in res["readouts"].values())
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e479.json"), "w"), indent=1)
    if not SMOKE:
        assert all(v == 0 for v in res["ctl_2member_swaps_vs_942028"].values()), "2-member control failed"
        assert res["ctl_none_max"] < 0.02, "no-op arm off the grid floor"
    print(f"[+] done {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
