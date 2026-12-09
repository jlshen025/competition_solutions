"""e598_steinnlw.py OUT -- NONLINEAR Stein witnesses of the shipped spe20 score net (10-02), screened as add-ons to the
shipped L050 readout and to the probe-free rWL050 readout.

IDENTITY.  u = x / sigma (unit-variance noise n in u); on in-distribution maps eps_hat(u) ~ E[n | u], and Gaussian
Stein's identity gives E[n . g(u)] = E[div g(u)] for ANY smooth witness g -- so E[eps_hat . g - div g] = 0 InD.  e595's
dilation witness is the LINEAR g = M P u (the identity is then a statement about the Fourier/edge spectrum of
eps_hat); here g is NONLINEAR, so the gap tests whether the InD denoiser is calibrated in the field's PEAKS and VOIDS:
    g(u) = M K phi(K u / s_K),  K = a symmetric (periodic) Gaussian smoothing of width sig_K px, s_K = ||k||_2,
    div g = sum_j phi'(v_j / s_K) / s_K * w_j,  v = K u,  w = (k o k) * M  (sum over masked i of K_ij^2).
FEATURES per map: G[phi, sig_K] = (eps_hat . g - div g) / P for phi in {t (linear CONTROL), t^2/2, t^3/3, tanh t} and
sig_K in {0, 1, 2, 4} px  (16 columns; sig_K = 0 is the identity, s = 1, w = M).
POPULATIONS (e595's exactly): ref = training realizations 0..159 (noise seed 1000+c) · null = held-out realizations
R_LO..R_HI (noise seed 424242) · org = 4000 organizer-noised Phase-1 maps · test = the 10k public maps.
AGG: streams zn_<phi> = Maha over the 4 scales of one phi; zn_nl = Maha over the 12 NONLINEAR columns (ref mean/cov);
w = op_spread(base null)/op_spread(stream null).  Add-on arms on the shipped L050 mix (e595's dose rule) and on the
rWL050 mix (e595 feats of the same maps).  Gauges: org q99.9 / test>q999 at the mix's null q99.9, top-K swaps vs L050.
KNOWN ANSWERS (asserted): G[t, 0] == W_tot - 1 of e595's feats on the same null maps (rel 1e-9); the closed-form
divergence equals autograd's d g_i / d u_i on 24 sampled pixels per scale and phi (rel 1e-9); repeat of a chunk == 0;
a = 0 add-on reproduces e587's L050 arm exactly.
Gate 1: every quantity is a per-map function; all constants from TRAINING maps; nothing fitted on test.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

import detmode

detmode.enable()
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402
import e389_msma as M  # noqa: E402
import e466_actstream as A  # noqa: E402
import e479_actreaders as R9  # noqa: E402
import e587_seedL050 as E7  # noqa: E402
import steindeploy as SD  # noqa: E402

R = os.path.join(HERE, "results")
CKPT = os.environ.get("JP_CKPT", os.path.join(R, "e535_spec_p1_e20_s0", "score_raw.pt"))
MODE = os.environ.get("JP_MODE", "feats")
FEATRUN = os.environ.get("JP_FEATRUN", "")
DILRUN = os.environ.get("JP_DILRUN", "e595_steindil_feats_spe20_s0")
DILAGG = os.environ.get("JP_DILAGG", "e595_steindil_agg2_spe20_s0")
NTR = 160
MULT = 0.85
SIGS = (0.0, 1.0, 2.0, 4.0)
PHIS = ("lin", "sq", "cube", "tanh")
NCOL = len(PHIS) * len(SIGS)
AS = [float(a) for a in os.environ.get("JP_AS", "0,0.125,0.25,0.5").split(",")]


def phi(name, t):
    if name == "lin":
        return t, torch.ones_like(t)
    if name == "sq":
        return 0.5 * t * t, t
    if name == "cube":
        return t * t * t / 3.0, t * t
    th = torch.tanh(t)
    return th, 1.0 - th * th


class NLWStream(SD.SteinStream):
    def __init__(self, ckpts, mask, dev):
        super().__init__(ckpts, mask, dev, nprobe=1, delta=1e-2)
        ny, nx = self.shape
        ky = torch.fft.fftfreq(ny, device=self.dev, dtype=torch.float64)[:, None]
        kx = torch.fft.fftfreq(nx, device=self.dev, dtype=torch.float64)[None, :]
        m = self.mask_t.double()
        self.Kh, self.s, self.w = [], [], []
        for sg in SIGS:
            if sg == 0.0:
                self.Kh.append(None)
                self.s.append(1.0)
                self.w.append(m)
                continue
            kh = torch.exp(-2.0 * np.pi ** 2 * sg ** 2 * (ky ** 2 + kx ** 2))      # real, symmetric multiplier
            k = torch.fft.ifft2(kh).real                                          # periodic real-space kernel
            self.Kh.append(kh)
            self.s.append(float(torch.sqrt((k ** 2).sum())))
            self.w.append(torch.fft.ifft2(torch.fft.fft2(m) * torch.fft.fft2(k ** 2)).real)

    def conv(self, j, x):
        return x if self.Kh[j] is None else torch.fft.ifft2(torch.fft.fft2(x) * self.Kh[j]).real

    def gap_terms(self, ud, e):
        """ud, e: (B, ny, nx) float64 masked u and eps_hat -> (B, NCOL) G = (eps.g - div g)/P."""
        m = self.mask_t.double()
        cols = []
        for pn in PHIS:
            for j in range(len(SIGS)):
                v = self.conv(j, ud)
                f, fp = phi(pn, v / self.s[j])
                g = m * self.conv(j, f)
                div = (fp / self.s[j] * self.w[j]).sum((1, 2))
                cols.append(((e * g).sum((1, 2)) - div) / self.P)
        return torch.stack(cols, 1)

    def feats(self, vecs, chunk=800):
        v = np.asarray(vecs)
        with SD._fp32():
            return np.concatenate([self._feats(v[i:i + chunk]) for i in range(0, len(v), chunk)])

    @torch.no_grad()
    def _feats(self, vecs):
        v = np.asarray(vecs, dtype=np.float32)
        n = len(v)
        pad = (-n) % SD.BATCH
        if pad:
            v = np.concatenate([v, np.repeat(v[:1], pad, 0)], 0)
        out = np.zeros((len(v), NCOL))
        sig = M.SIGMA
        for i in range(0, len(v), SD.BATCH):
            x = M.to_img(v[i:i + SD.BATCH], self.midx, self.shape, self.dev) * self.mt
            u = x / sig
            ls = torch.full((u.shape[0],), float(np.log(sig)), device=self.dev)
            acc = np.zeros((u.shape[0], NCOL))
            for mdl in self.models:
                e = (mdl(u, ls) * self.mt).double()[:, 0]
                acc += self.gap_terms(u.double()[:, 0], e).cpu().numpy()
            out[i:i + SD.BATCH] = acc / len(self.models)
        return out[:n]

    def div_autograd_ka(self, vec, npix=24, seed=7):
        """closed-form div vs autograd d g_i/d u_i on sampled masked pixels (one map) -> max rel err."""
        x = M.to_img(np.asarray(vec[None], dtype=np.float32), self.midx, self.shape, self.dev) * self.mt
        u0 = (x / M.SIGMA).double()[0, 0]
        m = self.mask_t.double()
        idx = np.random.default_rng(seed).choice(self.midx.cpu().numpy(), npix, replace=False)
        worst = 0.0
        for pn in PHIS:
            for j in range(len(SIGS)):
                u = u0.clone().requires_grad_(True)
                v = self.conv(j, (u * m)[None])[0]
                f, fp = phi(pn, v / self.s[j])
                g = (m * self.conv(j, f[None])[0]).reshape(-1)
                # closed-form diagonal: sum_j K_ij^2 phi'(v_j)/s at pixel i
                kk = (self.Kh[j] is None)
                for p in idx:
                    gi = torch.autograd.grad(g[p], u, retain_graph=True)[0].reshape(-1)[p].item()
                    if kk:
                        cf = float((fp.reshape(-1)[p] / self.s[j]).item())
                    else:
                        k = torch.fft.ifft2(self.Kh[j]).real
                        py, px = divmod(int(p), self.shape[1])
                        kr = torch.roll(torch.roll(k, py, 0), px, 1)                # K_{p, .}
                        cf = float(((kr ** 2) * fp.detach() / self.s[j]).sum().item())
                    worst = max(worst, abs(gi - cf) / max(abs(cf), 1e-12))
        return worst


def mode_feats(out):
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    mask = np.load(A.MASK).astype(bool)
    st = NLWStream([CKPT], mask, dev)
    kmm = np.load(A.TRAIN, mmap_mode="r")
    ncos = kmm.shape[0]
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
    null = khold.reshape(-1, khold.shape[-1])
    del khold
    null = null + (np.random.default_rng(424242).standard_normal(null.shape) * A.SIGMA).astype(np.float32)
    ka = {}
    f1, f2 = st.feats(null[:16]), st.feats(null[:16])
    ka["repeat"] = float(np.max(np.abs(f1 - f2)))
    fd = np.load(os.path.join(R, DILRUN, "fdil_null.npy"))[:16].astype(np.float64)
    ka["lin0_vs_Wtot_minus1_rel"] = float(np.max(np.abs(f1[:, 0] - (fd[:, 0] - 1.0))) / np.max(np.abs(fd[:, 0] - 1.0)))
    ka["div_autograd_rel"] = st.div_autograd_ka(null[0])
    print(f"[ka] {ka}", flush=True)
    assert ka["repeat"] == 0.0 and ka["lin0_vs_Wtot_minus1_rel"] < 1e-9 and ka["div_autograd_rel"] < 1e-9, ka
    tt = time.time()
    F = {"null": st.feats(null)}
    ka["sec_per_map"] = round((time.time() - tt) / len(null), 5)
    ref = []
    for c in range(ncos):
        X = np.asarray(kmm[c, 0:NTR], dtype=np.float32)
        X = X + np.random.default_rng(1000 + c).standard_normal(X.shape).astype(np.float32) * A.SIGMA
        ref.append(st.feats(X))
    F["ref"] = np.concatenate(ref)
    F["org"] = st.feats(np.asarray(np.load(R9.P1_NOISY, mmap_mode="r")[:4000], dtype=np.float32))
    tst = np.load(A.TEST, mmap_mode="r")
    F["test"] = np.concatenate([st.feats(np.asarray(tst[i:i + 800], dtype=np.float32)) for i in range(0, 10000, 800)])
    for k, v in F.items():
        assert np.isfinite(v).all(), k
        np.save(os.path.join(out, f"fnlw_{k}.npy"), v)
    ka["seconds"] = round(time.time() - t0, 1)
    json.dump({"ka": ka, "ckpt": CKPT, "cols": [f"{p}_s{s:g}" for p in PHIS for s in SIGS]},
              open(os.path.join(out, "e598_feats.json"), "w"), indent=1)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(f"feats ka {ka}\n")
    print(f"[+] feats done {ka}", flush=True)


def maha_fit(X, ridge=1e-9):
    m = X.mean(0)
    C = np.cov(X, rowvar=False)
    C = C + ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return m, np.linalg.cholesky(np.linalg.inv(C))


def mode_agg(out):
    t0 = time.time()
    fr = os.path.join(R, FEATRUN) if FEATRUN else out
    F = {k: np.load(os.path.join(fr, f"fnlw_{k}.npy")).astype(np.float64) for k in ("ref", "null", "org", "test")}
    Fd = {k: np.load(os.path.join(R, DILRUN, f"fdil_{k}.npy")).astype(np.float64) for k in ("ref", "null", "org", "test")}
    e595 = json.load(open(os.path.join(R, DILAGG, "e595.json")))
    bn = np.load(A.BASE_NULL).astype(np.float64)
    ns = len(SIGS)
    blocks = {f"zn_{p}": slice(i * ns, (i + 1) * ns) for i, p in enumerate(PHIS)}
    blocks["zn_nl"] = slice(ns, len(PHIS) * ns)
    Z = {}
    for name, sl in blocks.items():
        m, L = maha_fit(F["ref"][:, sl])
        Z[name] = {k: np.sqrt((((v[:, sl] - m) @ L) ** 2).sum(1)) for k, v in F.items()}
    # the rWL050 mix rebuilt from e595's constants (KA vs e595's saved arm)
    nb = 6
    mu, sd = float(Fd["ref"][:, 0].mean()), float(Fd["ref"][:, 0].std())
    bm, bL = maha_fit(Fd["ref"][:, 1:1 + nb])
    em, eL = maha_fit(Fd["ref"][:, 1 + nb:1 + nb + 5])
    zw = {"zwg": {k: np.abs(v[:, 0] - mu) / sd for k, v in Fd.items()},
          "zwb": {k: np.sqrt((((v[:, 1:1 + nb] - bm) @ bL) ** 2).sum(1)) for k, v in Fd.items()},
          "zwe": {k: np.sqrt((((v[:, 1 + nb:1 + nb + 5] - em) @ eL) ** 2).sum(1)) for k, v in Fd.items()}}
    ws = {n: float(e595["streams"][n]["w"]) for n in zw}
    rW = {t: .25 * ws["zwg"] * zw["zwg"][t] + .5 * ws["zwb"] * zw["zwb"][t] + .25 * ws["zwe"] * zw["zwe"][t]
          for t in ("null", "org", "test")}
    res = {"featrun": fr, "streams": {}, "arms": {}, "ka": {}}
    for name, z in Z.items():
        thr = float(np.quantile(z["null"], 0.999))
        res["streams"][name] = {"w": float(R9.op_spread(bn) / R9.op_spread(z["null"])),
                                "org_q999": float((z["org"] > thr).mean()), "test_q999": float((z["test"] > thr).mean())}
    held = R9.zvec(os.path.join(R, "e517_pkgfull_spe20_s0", "pkgstein.zip"))
    l050 = R9.zvec(os.path.join(R, "e517_pkgfull_edgeL050_s0", "pkgstein.zip"))
    orig = {t: np.load(os.path.join(R, E7.SPE20[1], f"dep_mix_{t}.npy")).astype(np.float64) for t in ("null", "org", "test")}
    base = held - MULT * orig["test"]
    osp = R9.op_spread(orig["null"])
    m050, _ = E7.raw_mix(*E7.SPE20)
    rwc = osp / R9.op_spread(rW["null"])
    arm_rw = base + MULT * rwc * rW["test"]
    ref_rw = np.load(os.path.join(R, DILAGG, "arm_rWL050.npy")).astype(np.float64)
    res["ka"]["rWL050_rebuilt_rel"] = float(np.max(np.abs(arm_rw - ref_rw)) / np.max(np.abs(ref_rw)))
    assert res["ka"]["rWL050_rebuilt_rel"] < 1e-12, res["ka"]
    for host, hm in (("L050", m050), ("rW", rW)):
        for name in Z:
            w = res["streams"][name]["w"]
            for a in AS:
                mm = {t: hm[t] + a * w * Z[name][t] for t in ("null", "org", "test")}
                c = osp / R9.op_spread(mm["null"])
                s = {t: c * v for t, v in mm.items()}
                arm = base + MULT * s["test"]
                tag = f"{host}_{name}_a{int(round(a * 1000)):04d}"
                if a == 0.0:
                    refa = (np.load(os.path.join(R, "e587_seedL050_ens2_s0", "L050_spe20.npy")).astype(np.float64)
                            if host == "L050" else ref_rw)
                    res["ka"][f"noop_{tag}"] = float(np.max(np.abs(arm - refa)) / np.max(np.abs(refa)))
                    assert res["ka"][f"noop_{tag}"] < 1e-12, res["ka"]
                    continue
                thr = float(np.quantile(s["null"], 0.999))
                res["arms"][tag] = {"c": c, "org_q999": float((s["org"] > thr).mean()),
                                    "test_q999": float((s["test"] > thr).mean()),
                                    "swaps_vs_L050": E7.swaps(arm, l050)["3048"]}
                np.save(os.path.join(out, f"arm_{tag}.npy"), arm)
    # host reference gauges (a = 0)
    for host, hm in (("L050", m050), ("rW", rW)):
        c = osp / R9.op_spread(hm["null"])
        s = {t: c * v for t, v in hm.items()}
        thr = float(np.quantile(s["null"], 0.999))
        res["arms"][f"{host}_host"] = {"c": c, "org_q999": float((s["org"] > thr).mean()),
                                       "test_q999": float((s["test"] > thr).mean())}
    res["ka_ok"] = 1.0
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e598.json"), "w"), indent=1)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        for name, g in res["streams"].items():
            fh.write(f"stream {name} w {g['w']:.4f} org_q999 {g['org_q999']:.5f} test_q999 {g['test_q999']:.4f}\n")
        for tag, g in res["arms"].items():
            fh.write(f"arm {tag} c {g['c']:.4f} org_q999 {g['org_q999']:.5f} test_q999 {g['test_q999']:.4f} "
                     f"sw3048 {g.get('swaps_vs_L050', '-')}\n")
    sys.stdout.write(open(os.path.join(out, "summary.txt")).read())
    keep = [t for t in res["arms"] if not t.endswith("_host")]
    try:
        rel = os.path.basename(out.rstrip("/"))
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R]
                           + [f"arm_{t}={rel}/arm_{t}.npy" for t in keep], capture_output=True, text=True)
        sys.stdout.write(r.stdout[-400:])
        print(f"[*] package_any rc={r.returncode}", flush=True)
    except Exception as e:
        print(f"[!] package_any raised {e!r}", flush=True)
    print("[+] done", flush=True)


def mode_lab(out):
    """NLW features of e572's labelled arm maps (all 8 shards, e595 lab's rows) -> OUT/fnlw_lab_<k>.npy."""
    import e572_labelled as LB
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    st = NLWStream([CKPT], np.load(A.MASK).astype(bool), dev)
    t0 = time.time()
    for k in range(8):
        maps = np.load(os.path.join(LB.ARMDIR, f"shard_{k}.npy"), mmap_mode="r")
        f = np.concatenate([st.feats(np.asarray(maps[i:i + 800], dtype=np.float32)) for i in range(0, maps.shape[0], 800)])
        assert f.shape[0] == maps.shape[0] and np.isfinite(f).all(), k
        np.save(os.path.join(out, f"fnlw_lab_{k}.npy"), f)
        print(f"[+] lab shard {k}: n={f.shape[0]} {time.time() - t0:.0f}s", flush=True)
    print("[+] done", flush=True)


if __name__ == "__main__":
    o = sys.argv[1]
    os.makedirs(o, exist_ok=True)
    {"feats": mode_feats, "agg": mode_agg, "lab": mode_lab}[MODE](o)
