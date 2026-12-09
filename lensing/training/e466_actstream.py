"""e466_actstream.py OUT -- NEW-FAMILY PROBE: INTERNAL-ACTIVATION statistics of the two trained
networks the package already ships, read as per-cosmology profiled Gaussian streams.

WHY THIS IS A DIFFERENT QUANTITY FROM EVERY SHIPPED VIEW.  Every live view reads either a
hand-built summary (filter / cons / coh / b1 / k1s6 hinge), the CNN's 64-d SUPERVISED head output
(cnn), or the msma denoiser's OUTPUT field statistics (eps_hat / xhat0 moments, band powers,
profile).  Neither network's INTERNAL representation has ever been read:
  * the CNN body is trained only to serve a theta-regression head, and E32 found its LAST pooled
    layer (512-d) loses to the head -- but E32 never read the EARLIER stages, whose receptive fields
    are local and whose statistics are a learned multiscale texture bank;
  * the msma UNet is trained GENERATIVELY (denoising), so its encoder/bottleneck/decoder features
    model the whole field, not the theta-relevant subspace -- the property that made msma the one
    stream ever to break A150 (band-rho 0.33 vs the base, E391).
Per layer and channel: the masked spatial MEAN and log-STD of the activation.  Deterministic at the
survey sigma (msma level 1.0 needs no added noise), so there is no draw noise to average away.

READOUTS (training maps only; 101 cosmologies x realizations 0..231 = the reference):
  pcaK   per-layer PCA (fit on the reference) keeping K components, concatenated, then the project's
         standard per-cosmology Gaussian + profiled min over the 101 grid (fit_models/profiled_chi2
         as msma).  d = K x n_layers.
  pooled all layers z-scored, PCA-D on the reference, per-cosmology MEANS with ONE pooled
         within-cosmology covariance (n=23,432 supports D=256 at full rank), profiled min.

CONTROLS, fixed before any number exists (asserted where marked):
  * NO-OP arm `none_0` (held-out InD, amplitude 0) must land near the 0.0127 grid floor (<0.02).
  * POSITIVE arm `phaseband_1` must be detected (>0.9) by at least one msma readout.
  * fusion no-op: mult 0 reproduces the shipped 940921 vector exactly (asserted).
  * the per-layer mask weights are a partition-of-unity check: layer-0 weight == the mask (asserted).

READ (the escape bar, A153 / idea-14 post-mortem): fused top-3048 swaps vs the shipped 940921 at a
training-derived scale w = spread(base null)/spread(stream null), mult 0.5 and 1.0; a stream needs
>= 60 swaps above the 12-swap K=4 redraw floor to be worth a server read.  Also band-rho vs the
shipped vector and vs the shipped msma leg, so a stream that is merely msma again is visible.

GATE 1: every reference, PCA basis, covariance and scale is fitted on TRAINING maps; each test map's
score is a function of its own pixels only (deterministic, no added noise at test).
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
import e309_blindspot as BS  # noqa: E402
import e389_msma as MS  # noqa: E402
from bandpass import apply_band, radial_whiten  # noqa: E402
from train_cnn import Net  # noqa: E402

R = os.path.join(HERE, "results")
PROJ = os.path.dirname(HERE)
DATA = os.environ.get("LENSING_DATA_DIR", "data")
TRAIN = os.path.join(DATA, "WIDE12H_bin2_2arcmin_kappa_newrealization.npy")
TEST = os.path.join(DATA, "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy")
MASK = os.path.join(DATA, "WIDE12H_bin2_2arcmin_mask.npy")
SIGMA = MS.SIGMA
NTR = 232
MSMA_CKPT = os.path.join(R, "e395_msmacap_s0", "score.pt")
CNN_CKPT = os.path.join(PROJ, "submission_bundle", "assets", "cnn.pt")
REF_ZIP = os.path.join(PROJ, "submission", "codabench", "940921__pkgfull.zip")
BASE_NULL = os.path.join(R, "e309_blindspot_s0", "arm_none", "ood_scores.npy")
ARMS = [("none", 0.0), ("phaseband", 1.0), ("phaseband", 0.35), ("postborn", 0.4),
        ("clippeak", 0.01), ("nlpos", 0.15), ("aniso", 0.08), ("compactneg", 8.0)]
SMOKE = int(os.environ.get("JP_SMOKE", "0"))


def op_spread(x):
    return float(np.quantile(x, 0.999) - np.quantile(x, 0.95))


class Taps:
    """Forward hooks that turn each tapped module's output into masked per-channel mean/logstd."""

    def __init__(self, modules, mask_t):
        self.mask = mask_t[None, None].float()
        self.out = []
        self.hs = [m.register_forward_hook(self._hook) for m in modules]
        self.wcache = {}

    def _w(self, H, W):
        k = (H, W)
        if k not in self.wcache:
            self.wcache[k] = Fn.interpolate(self.mask, size=(H, W), mode="area")
        return self.wcache[k]

    def _hook(self, mod, inp, out):
        h = out.float()
        w = self._w(h.shape[-2], h.shape[-1])
        ws = w.sum()
        mu = (h * w).sum((2, 3)) / ws
        var = (((h - mu[:, :, None, None]) ** 2) * w).sum((2, 3)) / ws
        self.out.append(torch.cat([mu, 0.5 * torch.log(var + 1e-12)], 1))

    def pop(self):
        o = self.out
        self.out = []
        return o


def build_nets(dev, mask_t):
    ck = torch.load(MSMA_CKPT, map_location=dev, weights_only=False)
    ms = MS.ScoreNet(width=int(ck["width"])).to(dev)
    ms.load_state_dict(ck["model"])
    ms.eval()
    ms_mods = [ms.inp] + list(ms.down) + [ms.mid] + list(ms.up)
    cc = torch.load(CNN_CKPT, map_location=dev, weights_only=False)
    a = cc["args"]
    cn = Net(emb=a["emb"], width=a["width"], nout=a.get("nout", a.get("n_labels", 5))).to(dev)
    cn.load_state_dict(cc["model"])
    cn.eval()
    cn_mods = [cn.body[i] for i in (5, 11, 17, 23, 29)]
    wr = cc.get("whiten_ref", None)
    wref = None if wr is None else torch.as_tensor(wr, device=dev, dtype=torch.float32)
    return (ms, Taps(ms_mods, mask_t)), (cn, Taps(cn_mods, mask_t), a, wref)


@torch.no_grad()
def feats(vec, nets, mask_t, midx, dev, batch=32):
    """(N,P) noised masked vectors -> (msma (N,Dm), cnn (N,Dc)).  Pure per-map function."""
    (ms, tm), (cn, tc, a, wref) = nets
    ny, nx = mask_t.shape
    mt = mask_t[None, None].float()
    om, oc = [], []
    for i in range(0, vec.shape[0], batch):
        x = MS.to_img(vec[i:i + batch], midx, (ny, nx), dev) * mt
        ls = torch.full((x.shape[0],), float(np.log(SIGMA)), device=dev)
        ms(x / SIGMA, ls)
        om.append(torch.cat(tm.pop(), 1).cpu().numpy())
        img = x[:, 0]
        if wref is not None and float(a.get("whiten_alpha", 0.0)) > 0:
            img = radial_whiten(img, wref, float(a["whiten_alpha"]),
                                int(a.get("whiten_bins", 48))) * mask_t[None].float()
        img = apply_band(img, "high", 12.0, sigma_lo=0.0) * mask_t[None].float()
        cn.body(img[:, None])
        oc.append(torch.cat(tc.pop(), 1).cpu().numpy())
    return np.concatenate(om).astype(np.float64), np.concatenate(oc).astype(np.float64)


def layer_slices(dims):
    s, out = 0, []
    for d in dims:
        out.append(slice(s, s + d))
        s += d
    return out


def fit_pca(X, k):
    mu = X.mean(0)
    sd = X.std(0) + 1e-12
    Z = (X - mu) / sd
    _, _, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    return mu, sd, vt[:k].T


def apply_pca(X, p):
    mu, sd, V = p
    return ((X - mu) / sd) @ V


def pooled_models(f, ncos, nreal, ridge=1e-6):
    f = f.reshape(ncos, nreal, -1)
    mus = f.mean(1)
    d = (f - mus[:, None]).reshape(-1, f.shape[2])
    cov = d.T @ d / (d.shape[0] - ncos)
    cov += ridge * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    return mus, np.linalg.inv(cov)


def profiled_gpu(feat, mus, icovs, dev, pooled=False, chunk=4096):
    F_ = torch.as_tensor(feat, device=dev, dtype=torch.float64)
    M = torch.as_tensor(mus, device=dev, dtype=torch.float64)
    I = torch.as_tensor(icovs, device=dev, dtype=torch.float64)
    out = torch.empty(F_.shape[0], device=dev, dtype=torch.float64)
    for i in range(0, F_.shape[0], chunk):
        f = F_[i:i + chunk]
        best = None
        for c in range(M.shape[0]):
            d = f - M[c]
            ic = I if pooled else I[c]
            q = ((d @ ic) * d).sum(1)
            best = q if best is None else torch.minimum(best, q)
        out[i:i + chunk] = best
    return out.cpu().numpy()


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    torch.manual_seed(0)
    mask = np.load(MASK).astype(bool)
    mask_t = torch.as_tensor(mask, device=dev)
    midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
    nets = build_nets(dev, mask_t)

    # layer-0 weight must reproduce the mask exactly (the taps' partition-of-unity check)
    w0 = nets[0][1]._w(mask.shape[0], mask.shape[1])[0, 0].bool().cpu().numpy()
    assert np.array_equal(w0, mask), "full-resolution tap weight != survey mask"

    kmm = np.load(TRAIN, mmap_mode="r")
    ncos = kmm.shape[0]
    ntr = NTR
    if SMOKE:
        ncos, ntr = 6, 24
    res = {"smoke": SMOKE, "ncos": ncos, "ntr": ntr}

    # ---- reference: realizations 0..231, msma's noise convention (seed 1000+c) --------------
    refm, refc = [], []
    for c in range(ncos):
        v = np.asarray(kmm[c, :ntr], dtype=np.float32)
        v = v + np.random.default_rng(1000 + c).standard_normal(v.shape).astype(np.float32) * SIGMA
        fm, fc = feats(v, nets, mask_t, midx, dev)
        refm.append(fm)
        refc.append(fc)
        if c % 20 == 0:
            print(f"    ref cosmology {c}/{ncos}  {time.time()-t0:.0f}s", flush=True)
    refm, refc = np.concatenate(refm), np.concatenate(refc)
    print(f"[*] reference msma {refm.shape} cnn {refc.shape}  {time.time()-t0:.0f}s", flush=True)

    # ---- held-out InD (232..255) with msma's null noise seed, and the labelled arms ----------
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
    vec0 = khold.reshape(-1, khold.shape[-1])
    noise = (np.random.default_rng(424242).standard_normal(vec0.shape) * SIGMA).astype(np.float32)
    fm0, fc0 = feats(vec0 + noise, nets, mask_t, midx, dev)
    nullf = {"msma": fm0, "cnn": fc0}
    armfeat = {}
    for kind, amp in ARMS:
        tag = f"{kind}_{amp:g}"
        if kind == "none":
            # an INDEPENDENT noise draw of the same held-out maps: a no-op arm built from the
            # null's own draw would read the floor by construction and certify nothing
            maps = vec0 + (np.random.default_rng(525252).standard_normal(vec0.shape)
                           * SIGMA).astype(np.float32)
        else:
            maps, _ = BS.build_arm(vec0, mask_t, kind, amp, noise, seed=7 + int(amp * 1000), dev=dev)
        armfeat[tag] = feats(np.asarray(maps, dtype=np.float32), nets, mask_t, midx, dev)
        print(f"    arm {tag}  {time.time()-t0:.0f}s", flush=True)

    # ---- public test maps (deterministic: no noise added) -------------------------------------
    tv = np.load(TEST, mmap_mode="r")
    ntest = 512 if SMOKE else tv.shape[0]
    tm_, tc_ = [], []
    for i in range(0, ntest, 500):
        fm, fc = feats(np.asarray(tv[i:min(i + 500, ntest)], dtype=np.float32), nets, mask_t, midx, dev)
        tm_.append(fm)
        tc_.append(fc)
    testf = {"msma": np.concatenate(tm_), "cnn": np.concatenate(tc_)}
    print(f"[*] test features {testf['msma'].shape} {testf['cnn'].shape}  {time.time()-t0:.0f}s", flush=True)

    # layer dims from the tap order: msma = inp, down x3, mid, up x3; cnn = 5 stages
    ms, cn = nets[0][0], nets[1][0]
    dm = [2 * ms.inp.out_channels] + [2 * b.c2.out_channels for b in ms.down] + \
         [2 * ms.mid.c2.out_channels] + [2 * b.c2.out_channels for b in ms.up]
    dc = [2 * cn.body[i - 1].num_features for i in (5, 11, 17, 23, 29)]
    assert sum(dm) == refm.shape[1] and sum(dc) == refc.shape[1], (dm, dc, refm.shape, refc.shape)
    res["dims"] = {"msma": dm, "cnn": dc}

    # ---- readouts ------------------------------------------------------------------------------
    ref_all = {"msma": refm, "cnn": refc}
    arm_all = {t: {"msma": f[0], "cnn": f[1]} for t, f in armfeat.items()}
    with zipfile.ZipFile(REF_ZIP) as z:
        shipped = np.asarray(json.load(z.open("result.json"))["ood_scores"], dtype=np.float64)
    bn = np.load(BASE_NULL).astype(np.float64)
    spec = json.load(open(os.path.join(HERE, "package", "msma_spec.json")))
    msma_test = np.mean([np.load(os.path.join(R, r, "test_score.npy")).astype(np.float64)
                         for r in spec["source_runs"]], axis=0)
    # smoke runs the SAME fusion path on the first ntest maps, so no branch ships untested
    shipped, msma_test = shipped[:ntest], msma_test[:ntest]
    rs = (-shipped).argsort().argsort()
    band = (rs >= 2900) & (rs < 3800)

    def rho(a, b):
        ra, rb = a.argsort().argsort(), b.argsort().argsort()
        return float(np.corrcoef(ra, rb)[0, 1])

    readouts = {}
    for net in ("msma", "cnn"):
        dims = dm if net == "msma" else dc
        sl = layer_slices(dims)
        X = ref_all[net]
        for k in (4, 8):
            ps = [fit_pca(X[:, s], k) for s in sl]
            # bind sl/ps NOW: the readouts run after this loop has re-bound both to the CNN
            # (smoke s0 scored msma features through CNN slices -- a late-binding closure)
            tr = (lambda A, sl=sl, ps=ps:
                  np.concatenate([apply_pca(A[:, s], p) for s, p in zip(sl, ps)], 1))
            readouts[f"{net}_pca{k}"] = (tr, False)
        for D in (64, 256):
            p = fit_pca(X, D)
            readouts[f"{net}_pooled{D}"] = ((lambda A, p=p: apply_pca(A, p)), True)
        # layer subsets for the msma net: encoder only / decoder only (pca8)
        if net == "msma":
            for nm, idx in (("enc", [0, 1, 2, 3]), ("dec", [5, 6, 7])):
                ps2 = [fit_pca(X[:, sl[j]], 8) for j in idx]
                tr2 = (lambda A, idx=idx, ps2=ps2, sl=sl:
                       np.concatenate([apply_pca(A[:, sl[j]], p) for j, p in zip(idx, ps2)], 1))
                readouts[f"msma_{nm}_pca8"] = (tr2, False)

    res["streams"] = {}
    for name, (tr, pooled) in readouts.items():
        net = name.split("_")[0]
        Z = tr(ref_all[net])
        nl = {"msma": len(dm), "cnn": len(dc)}[net]
        exp_d = {"pca4": 4 * nl, "pca8": 8 * nl, "pooled64": 64, "pooled256": 256,
                 "enc": 32, "dec": 24}[name.split("_")[1]]
        assert Z.shape[1] == min(exp_d, Z.shape[0]), (name, Z.shape, exp_d)
        if pooled:
            mus, ic = pooled_models(Z, ncos, ntr)
        else:
            mus, ic = MS.fit_models(Z, ncos, ntr, ridge=1e-6)
        score = lambda A: profiled_gpu(tr(A), mus, ic, dev, pooled=pooled)
        null = score(nullf[net])
        row = {"d": int(Z.shape[1])}
        for tag in arm_all:
            row[tag] = BS.tpr_curve(score(arm_all[tag][net]), null)["grid_mean"]
        ts = score(testf[net])
        row["test_frac_above_null_q999"] = float((ts > np.quantile(null, 0.999)).mean())
        if True:
            w = op_spread(bn) / op_spread(null)
            row["w_train"] = w
            row["band_rho_vs_shipped"] = rho(ts[band], shipped[band])
            row["band_rho_vs_msma"] = rho(ts[band], msma_test[band])
            row["test_rho_vs_msma"] = rho(ts, msma_test)
            above = rs < 3048
            for m in (0.0, 0.5, 1.0):
                v = shipped + m * w * ts
                if m == 0.0:
                    assert float(np.abs(v - shipped).max()) == 0.0, "fusion no-op failed"
                    continue
                rv = (-v).argsort().argsort()
                row[f"swaps_m{m:g}"] = {str(K): int(((rv < K) & (rs >= K)).sum())
                                        for K in (2900, 3048, 3312, 3800)}
            np.save(os.path.join(out_dir, f"{name}_test.npy"), ts)
            np.save(os.path.join(out_dir, f"{name}_null.npy"), null)
        res["streams"][name] = row
        print(f"[+] {name:>18s} d={row['d']:3d} none {row['none_0']:.4f} pb1 "
              f"{row['phaseband_1']:.3f} pb.35 {row['phaseband_0.35']:.3f} postb.4 "
              f"{row['postborn_0.4']:.3f} clip.01 {row['clippeak_0.01']:.3f} nlpos "
              f"{row['nlpos_0.15']:.3f} aniso {row['aniso_0.08']:.3f} test>q999 "
              f"{row['test_frac_above_null_q999']:.4f} "
              + f"swaps(m1,K3048) {row['swaps_m1']['3048']} "
              f"band-rho ship {row['band_rho_vs_shipped']:+.3f} msma {row['band_rho_vs_msma']:+.3f}",
              flush=True)

    best_sw = max((r.get("swaps_m1", {}).get("3048", 0) for r in res["streams"].values()), default=0)
    res["best_swaps_m1_K3048"] = int(best_sw)
    res["ctl_none_max"] = max(r["none_0"] for r in res["streams"].values())
    res["ctl_phaseband1_max_msma"] = max(r["phaseband_1"] for n, r in res["streams"].items()
                                         if n.startswith("msma"))
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(out_dir, "e466.json"), "w"), indent=2)
    print(f"[*] controls: none max {res['ctl_none_max']:.4f} (want <0.02) · phaseband_1 msma max "
          f"{res['ctl_phaseband1_max_msma']:.3f} (want >0.9) · best swaps {best_sw}", flush=True)
    if not SMOKE:
        assert res["ctl_none_max"] < 0.02, "no-op arm off the floor"
    print(f"[+] done {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
