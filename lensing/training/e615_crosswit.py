"""e615_crosswit.py OUT -- CROSS-SCALE quadratic Stein witnesses of the shipped spe20 score net (10-03).

WHY.  Server 957624 (10-03): adding the same-scale quadratic witness zn_sq (g = M K_s (K_s u / s)^2 / 2, s in {0,1,2,4} px)
plus the dilation witness zwj to L050 scored 0.77208 vs 0.76654 -- the largest single gain since the Stein net.  A
quadratic witness tests the InD denoiser's calibration in the field's squared (peak/void) structure AT ONE SCALE.  InD
non-Gaussian structure is rigidly tied to C_l across scales (baryons enter only as a radial Fourier multiplier), so the
cross-scale products (K_b u)(K_c u), b < c -- squeezed couplings between a fine and a coarse scale -- are the complement
of the paying class that no stream reads.
WITNESS.  v_b = K_b u / s_b (K_0 = identity, s = ||k||_2 as steinnlw).  For pair (b, c) and outer smoothing a:
    g = M K_a (v_b v_c),   div g = sum_j [ v_c(j) w_ab(j) / s_b + v_b(j) w_ac(j) / s_c ],   w_ab = M (*) (k_a o k_b)
(periodic FFT convolution, symmetric kernels).  Gap G = (eps_hat . g - div g) / P, one forward pass per map.
COLUMNS: 4 same-scale sq (0.5 v_b^2, outer b -- must reproduce e598's zn_sq columns) + 6 cross pairs with outer = finer
scale (cf) + 6 with outer = coarser scale (cc) = 16.
KNOWN ANSWERS (task 0): (1) the 4 sq columns equal e598's fnlw cols 4:8 on 16 null maps (rel < 1e-9); (2) closed-form
per-pixel diagonal d g_p / d u_p equals autograd on 12 sampled masked pixels for every column (rel < 1e-9); (3) the sum of
that diagonal over all pixels equals the w-form divergence (rel < 1e-9); (4) repeat bit-identity.
MODES: JP_TASK (array id) 0 = ref/null/org/test, 1 = lab shards 0..7  -> OUT/fx_<pop>.npy;  JP_AGG=1 -> gauge606 table.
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
import e572_labelled as LB  # noqa: E402
import gauge606 as G  # noqa: E402
import steindeploy as SD  # noqa: E402

R = os.path.join(HERE, "results")
CKPT = os.environ.get("JP_CKPT", os.path.join(R, "e535_spec_p1_e20_s0", "score_raw.pt"))
SIGS = (0.0, 1.0, 2.0, 4.0)
PAIRS = [(b, c) for b in range(4) for c in range(4) if b < c]
TASK = int(os.environ.get("JP_TASK", os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
AGG = int(os.environ.get("JP_AGG", "0"))
FEATRUN = os.environ.get("JP_FEATRUN", "")
NTR, NSH = 160, 8
COLS = [f"sq_s{s:g}" for s in SIGS] + [f"cf_{SIGS[b]:g}x{SIGS[c]:g}" for b, c in PAIRS] + \
       [f"cc_{SIGS[b]:g}x{SIGS[c]:g}" for b, c in PAIRS]


class CrossWit(SD.SteinStream):
    def __init__(self, ckpts, mask, dev):
        super().__init__(ckpts, mask, dev, nprobe=1, delta=1e-2)
        ny, nx = self.shape
        ky = torch.fft.fftfreq(ny, device=self.dev, dtype=torch.float64)[:, None]
        kx = torch.fft.fftfreq(nx, device=self.dev, dtype=torch.float64)[None, :]
        m = self.mask_t.double()
        self.k, self.Kh, self.s = [], [], []
        for sg in SIGS:
            if sg == 0.0:
                k = torch.zeros(ny, nx, device=self.dev, dtype=torch.float64)
                k[0, 0] = 1.0
                self.k.append(k)
                self.Kh.append(None)
                self.s.append(1.0)
                continue
            kh = torch.exp(-2.0 * np.pi ** 2 * sg ** 2 * (ky ** 2 + kx ** 2))
            k = torch.fft.ifft2(kh).real
            self.k.append(k)
            self.Kh.append(kh)
            self.s.append(float(torch.sqrt((k ** 2).sum())))
        fm = torch.fft.fft2(m)
        self.w = {}
        for a in range(4):
            for b in range(4):
                self.w[(a, b)] = torch.fft.ifft2(fm * torch.fft.fft2(self.k[a] * self.k[b])).real

    def conv(self, j, x):
        return x if self.Kh[j] is None else torch.fft.ifft2(torch.fft.fft2(x) * self.Kh[j]).real

    def specs(self):
        """(outer a, b, c, coef) per column: g = coef * M K_a (v_b v_c)."""
        sp = [(j, j, j, 0.5) for j in range(4)]
        sp += [(b, b, c, 1.0) for b, c in PAIRS]
        sp += [(c, b, c, 1.0) for b, c in PAIRS]
        return sp

    def gap_terms(self, ud, e):
        m = self.mask_t.double()
        v = [self.conv(j, ud) / self.s[j] for j in range(4)]
        cols = []
        for a, b, c, coef in self.specs():
            g = coef * m * self.conv(a, v[b] * v[c])
            div = coef * ((v[c] * self.w[(a, b)]).sum((1, 2)) / self.s[b] + (v[b] * self.w[(a, c)]).sum((1, 2)) / self.s[c])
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
        out = np.zeros((len(v), len(COLS)))
        sig = M.SIGMA
        mdl = self.models[0]
        for i in range(0, len(v), SD.BATCH):
            x = M.to_img(v[i:i + SD.BATCH], self.midx, self.shape, self.dev) * self.mt
            u = x / sig
            ls = torch.full((u.shape[0],), float(np.log(sig)), device=self.dev)
            e = (mdl(u, ls) * self.mt).double()[:, 0]
            out[i:i + SD.BATCH] = self.gap_terms(u.double()[:, 0], e).cpu().numpy()
        return out[:n]

    def div_kas(self, vec, npix=12, seed=615):
        """(max rel err of closed-form diagonal vs autograd on npix pixels, max rel err of sum(diagonal) vs w-form div)."""
        x = M.to_img(np.asarray(vec[None], dtype=np.float32), self.midx, self.shape, self.dev) * self.mt
        u0 = (x / M.SIGMA).double()[0, 0]
        m = self.mask_t.double()
        idx = np.random.default_rng(seed).choice(self.midx.cpu().numpy(), npix, replace=False)
        worst_px, worst_sum = 0.0, 0.0
        for a, b, c, coef in self.specs():
            u = u0.clone().requires_grad_(True)
            v = [self.conv(j, u[None])[0] / self.s[j] for j in range(4)]
            g = (coef * m * self.conv(a, (v[b] * v[c])[None])[0]).reshape(-1)
            vd = [t.detach() for t in v]
            # closed-form diagonal: M_p * coef * [ ((k_a o k_b) (*) v_c)(p) / s_b + ((k_a o k_c) (*) v_b)(p) / s_c ]
            ab = torch.fft.ifft2(torch.fft.fft2(vd[c]) * torch.fft.fft2(self.k[a] * self.k[b])).real / self.s[b]
            ac = torch.fft.ifft2(torch.fft.fft2(vd[b]) * torch.fft.fft2(self.k[a] * self.k[c])).real / self.s[c]
            diag = (coef * m * (ab + ac)).reshape(-1)
            for p in idx:
                gi = torch.autograd.grad(g[p], u, retain_graph=True)[0].reshape(-1)[p].item()
                worst_px = max(worst_px, abs(gi - diag[p].item()) / max(abs(diag[p].item()), 1e-12))
            wform = coef * ((vd[c] * self.w[(a, b)]).sum() / self.s[b] + (vd[b] * self.w[(a, c)]).sum() / self.s[c])
            worst_sum = max(worst_sum, abs(diag.sum().item() - wform.item()) / max(abs(wform.item()), 1e-12))
        return worst_px, worst_sum


def mode_feats(out):
    t0 = time.time()
    dev = "cuda"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    mask = np.load(A.MASK).astype(bool)
    st = CrossWit([CKPT], mask, dev)
    if TASK == 1:
        for k in range(NSH):
            maps = np.load(os.path.join(LB.ARMDIR, f"shard_{k}.npy"), mmap_mode="r")
            f = np.concatenate([st.feats(np.asarray(maps[i:i + 800], dtype=np.float32))
                                for i in range(0, maps.shape[0], 800)])
            assert f.shape[0] == maps.shape[0] and np.isfinite(f).all(), k
            np.save(os.path.join(out, f"fx_lab_{k}.npy"), f)
            print(f"[+] lab shard {k}: n={f.shape[0]} {time.time() - t0:.0f}s", flush=True)
        print("[+] done", flush=True)
        return
    kmm = np.load(A.TRAIN, mmap_mode="r")
    ncos = kmm.shape[0]
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
    null = khold.reshape(-1, khold.shape[-1])
    del khold
    null = null + (np.random.default_rng(424242).standard_normal(null.shape) * A.SIGMA).astype(np.float32)
    ka = {}
    f1, f2 = st.feats(null[:16]), st.feats(null[:16])
    ka["repeat"] = float(np.max(np.abs(f1 - f2)))
    nlwref = os.environ.get("JP_NLWREF", "e598_steinnlw_feats_spe20_s0")   # 10-03: the SAME net's e598 run (s1 replicate)
    old = np.load(os.path.join(R, nlwref, "fnlw_null.npy"))[:16, 4:8].astype(np.float64)
    ka["sq_vs_e598_rel"] = float(np.max(np.abs(f1[:, :4] - old)) / np.max(np.abs(old)))
    ka["div_pixel_rel"], ka["div_sum_rel"] = st.div_kas(null[0])
    print(f"[ka] {ka}  {time.time()-t0:.0f}s", flush=True)
    assert ka["repeat"] == 0.0 and ka["sq_vs_e598_rel"] < 1e-9, ka
    assert ka["div_pixel_rel"] < 1e-9 and ka["div_sum_rel"] < 1e-9, ka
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
        np.save(os.path.join(out, f"fx_{k}.npy"), v)
    ka["seconds"] = round(time.time() - t0, 1)
    json.dump({"ka": ka, "ckpt": CKPT, "cols": COLS}, open(os.path.join(out, "e615_feats.json"), "w"), indent=1)
    print(f"[+] feats done {ka}", flush=True)


def maha(Xref, X):
    m = Xref.mean(0)
    C = np.cov(Xref, rowvar=False)
    C = C + 1e-9 * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    L = np.linalg.cholesky(np.linalg.inv(C))
    return np.sqrt((((X - m) @ L) ** 2).sum(1))


def mode_agg(out):
    t0 = time.time()
    fr = os.path.join(R, FEATRUN)
    F = {k: np.load(os.path.join(fr, f"fx_{k}.npy")).astype(np.float64) for k in ("ref", "null", "org", "test")}
    F["lab"] = np.concatenate([np.load(os.path.join(fr, f"fx_lab_{k}.npy")) for k in range(NSH)]).astype(np.float64)
    pops = ("null", "org", "test", "lab")
    Z = G.witness_streams()
    blocks = {"zx_sq": slice(0, 4), "zx_cf": slice(4, 10), "zx_cc": slice(10, 16), "zx_c12": slice(4, 16),
              "zx_all": slice(0, 16), "zx_sqcf": slice(0, 10)}
    for name, sl in blocks.items():
        Z[name] = {k: maha(F["ref"][:, sl], F[k][:, sl]) for k in pops}
    res = {"featrun": fr, "ka": {}}
    res["ka"]["zx_sq_vs_zn_sq_maxrel"] = float(max(np.max(np.abs(Z["zx_sq"][k] - Z["zn_sq"][k])) / np.max(np.abs(Z["zn_sq"][k]))
                                                   for k in pops))
    print(f"[ka] {res['ka']}", flush=True)
    assert res["ka"]["zx_sq_vs_zn_sq_maxrel"] < 1e-6, res["ka"]
    eig = np.linalg.eigvalsh(np.corrcoef(F["ref"].T))
    res["ref_corr_eig_min_max"] = [float(eig.min()), float(eig.max())]
    res["solo"] = {}
    for nm in blocks:
        thr = np.quantile(Z[nm]["null"], 0.999)
        res["solo"][nm] = {"test_q999": float((Z[nm]["test"] > thr).mean()), "org_q999": float((Z[nm]["org"] > thr).mean())}
    print(f"[+] solo {json.dumps(res['solo'])} ref corr eig {res['ref_corr_eig_min_max']}", flush=True)
    arms = [a for a in os.environ.get("JP_ARMS", "zn_sq:1.0+zwj:0.5;zn_sq:1.0+zwj:0.5+zx_c12:0.25;zn_sq:1.0+zwj:0.5+zx_c12:0.5;"
                                                  "zn_sq:1.0+zwj:0.5+zx_cf:0.5;zn_sq:1.0+zwj:0.5+zx_cc:0.5;zx_all:1.0+zwj:0.5;"
                                                  "zx_all:1.25+zwj:0.5;zx_all:1.5+zwj:0.75;zx_c12:1.0+zwj:0.5").split(";") if a]
    gg = G.gauge(Z, arms, out)
    res["gauge"] = gg
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write("solo test>q999/org: " + " ".join(f"{nm} {v['test_q999']:.4f}/{v['org_q999']:.5f}"
                                                   for nm, v in res["solo"].items()) + "\n")
        fh.write(G.arm_lines(gg))
    sys.stdout.write(open(os.path.join(out, "summary.txt")).read())
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e615.json"), "w"), indent=1, default=float)
    print(f"[ka] {gg['ka']}", flush=True)
    try:
        rel = os.path.basename(out.rstrip("/"))
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R]
                           + [f"arm_{t}={rel}/arm_{t}.npy" for t in gg["arms"] if t != "L050"],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-300:])
        print(f"[*] package_any rc={r.returncode}", flush=True)
    except Exception as e:                                               # packaging is non-fatal
        print(f"[!] package_any raised {e!r}", flush=True)
    print("[+] done", flush=True)


if __name__ == "__main__":
    o = sys.argv[1]
    os.makedirs(o, exist_ok=True)
    (mode_agg if AGG else mode_feats)(o)
