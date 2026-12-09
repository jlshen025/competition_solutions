"""E389 -- CONDITIONAL FIELD-LEVEL SCORE (MSMA) AS A NEW DETECTION STREAM.

WHY THIS IS NOT A CLOSED FAMILY.  Two register rows bound the field-level question and they
leave exactly one gap between them:
  * `field_level_ctfm_density` is RULED-OUT (E15) and its own note scopes the kill to the
    UNCONDITIONAL field-level *density* family -- a flow whose deployable statistic (a
    log-likelihood) INVERTED.  That inversion is the single most reproduced result in the deep
    OoD literature: likelihoods of generative models rank OoD inputs ABOVE in-distribution ones.
    The published repair is not a better density -- it is to stop reading the density and read
    the SCORE NORM at multiple noise levels (MSMA).
  * `learned_density_flow_or_diffusion` is RUN at CONFIGURATION scope and states verbatim that
    it "says nothing about density estimated on the FIELD.  Field-level is a separate lever."

So the untried object is: a NOISE-CONDITIONAL SCORE network on the field, read out as multiscale
score statistics, and PROFILED PER-COSMOLOGY (the project's 3x-replicated law: the profiling is
the signal; E15 had no profiling at all).

WHY THE NOISE LEVEL IS FREE HERE, which is the part that makes this cheap and exact.  A test map
IS a sample from the variance-exploding diffusion of the noiseless field at t* with
sigma = 0.025820, because the organizers' survey noise is additive white Gaussian of exactly that
amplitude on a noiseless simulated field.  So a score net trained on (noiseless map + N(0,sigma^2))
for sigma in [s, 3s] evaluates the REAL data distribution at its own diffusion time, and higher
levels are reached by adding my own noise to the observed map.  No approximation anywhere.

PER-MAP INDEPENDENCE (Gate 1).  The extra noise a level>1 needs is drawn from a generator seeded
by a BLAKE2 hash of that map's own bytes, so the output is a pure deterministic function of the
single map: no index, no ordering, no other test map enters.  Reference statistics, thresholds and
the per-cosmology models all come from TRAINING maps only.

CONTROLS, fixed before any number exists:
  * NO-OP: the `none` arm (held-out InD maps, perturbation amplitude 0) must land at the nominal
    grid mean ~0.0127.  Anything else means the null or the arm construction is broken.
  * POSITIVE: `phaseband` must saturate (the deployed arm reads 0.999).  A stream that cannot see
    randomised phases in an annulus band is not measuring the field.
  * The reference maps and the evaluated maps are noised by the SAME code path with independent
    draws (E168/E171: noise matching across views is worth more than the ensemble).
  * denoise skill on held-out cosmologies is printed; E61 puts the Wiener-like ceiling at ~0.46,
    so a model far below that has not trained.

READ: the per-family detection table against E309's published deployed-arm values on the SAME
construction (none .008 / postborn_0.15 .122 / clippeak_0.002 .201 / clippeak_0.01 .946 /
nlpos .916 / nlneg 1.000 / phaseband .999 / aniso .013).  E383 demoted that instrument to
SAME-FAMILY use, so this table cannot price a fused gain -- it can only answer "is there any
signal in this representation at all", which is what a pilot is for.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402  (perturb / build_arm / tpr_curve / ARMS)

DATA = os.environ.get("LENSING_DATA_DIR", "data")
TRAIN = os.path.join(DATA, "WIDE12H_bin2_2arcmin_kappa_newrealization.npy")
MASK = os.path.join(DATA, "WIDE12H_bin2_2arcmin_mask.npy")
TEST = os.path.join(DATA, "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy")
SIGMA = 0.025820
R_TR_HI = 232                   # reference realizations 0..231; 232..255 stay held out
# READOUT RESOLUTION -- env-overridable, DEFAULTS UNCHANGED so every existing checkpoint
# (e389/e391/e392 seeds) and every consumer (e393, e394) reproduces bit-for-bit when the JP_*
# vars are absent.  A variant MUST retrain: the feature length changes, so a checkpoint's
# ref_feat/null are only valid at the resolution that built them.
LEVELS = tuple(float(x) for x in os.environ.get("JP_LEVELS", "1.0,1.7,3.0").split(","))
NANN_F = int(os.environ.get("JP_NANN", "4"))   # annuli per level per field
NPRO = int(os.environ.get("JP_NPRO", "6"))     # bins of the E[eps_hat | xhat0] profile
RIDGE = 1e-6
assert min(LEVELS) >= 1.0, "a level below the survey noise is not reachable from a test map"
# features per level: log m2(eps), log m2(xhat0), skew, kurt, NANN_F+NANN_F band powers,
# corr(eps,xhat0), NPRO profile bins
FPL = 4 + 2 * NANN_F + 1 + NPRO


# --------------------------------------------------------------------------- model
class FiLM(nn.Module):
    def __init__(self, nc, ncond):
        super().__init__()
        self.f = nn.Linear(ncond, 2 * nc)

    def forward(self, h, c):
        g, b = self.f(c).chunk(2, dim=1)
        return h * (1.0 + g[:, :, None, None]) + b[:, :, None, None]


def make_norm(kind, c):
    """'group' (default, every checkpoint before 09-25) is per-map SCALE-INVARIANT; 'batch' (running stats at eval)
    and 'none' keep the input amplitude, which a fixed-sigma denoiser is entitled to read (E605 smoke: e'Je/|e|^2
    = .105 on the group-norm net where an ideal posterior-mean denoiser gives ~tr J/P ~ .9)."""
    if kind == "group":
        return nn.GroupNorm(8, c)
    if kind == "instance":                     # E607 bracket, the other direction: MORE per-map normalisation
        return nn.GroupNorm(c, c)
    if kind == "layer":
        return nn.GroupNorm(1, c)
    if kind == "batch":
        return nn.BatchNorm2d(c)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind!r}")


class Block(nn.Module):
    def __init__(self, cin, cout, ncond, norm="group"):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = make_norm(norm, cout)
        self.film = FiLM(cout, ncond)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = make_norm(norm, cout)
        if norm == "none":                     # unnormalised stack: variance-preserving init, else it vanishes
            for c in (self.c1, self.c2):
                nn.init.kaiming_normal_(c.weight, nonlinearity="relu")
                nn.init.zeros_(c.bias)

    def forward(self, h, c):
        h = Fn.gelu(self.n1(self.c1(h)))
        h = self.film(h, c)
        return Fn.gelu(self.n2(self.c2(h)))


class Stack(nn.Module):
    """`depth` Blocks in sequence (09-26, deeper Stein specialists; state_dict keys = scorenet_deep.ScoreNetD's)."""

    def __init__(self, cin, cout, ncond, norm, depth):
        super().__init__()
        self.blocks = nn.ModuleList([Block(cin if i == 0 else cout, cout, ncond, norm) for i in range(depth)])

    def forward(self, h, c):
        for b in self.blocks:
            h = b(h, c)
        return h


class ScoreNet(nn.Module):
    """Small sigma-conditional UNet predicting the NOISE (epsilon) in the input.
    depth=1 (default, every checkpoint before 09-26) builds exactly the original modules; depth>1 uses Stack."""

    def __init__(self, width=32, ncond=64, norm="group", depth=1):
        super().__init__()
        ch = [width, width * 2, width * 4, width * 4]
        self.cond = nn.Sequential(nn.Linear(1, ncond), nn.GELU(), nn.Linear(ncond, ncond), nn.GELU())
        self.inp = nn.Conv2d(1, ch[0], 3, padding=1)
        if int(depth) == 1:
            self.down = nn.ModuleList([Block(ch[i], ch[i + 1], ncond, norm) for i in range(len(ch) - 1)])
            self.mid = Block(ch[-1], ch[-1], ncond, norm)
            self.up = nn.ModuleList([Block(ch[i + 1] + ch[i], ch[i], ncond, norm)
                                     for i in range(len(ch) - 1)][::-1])
        else:
            d = int(depth)
            self.down = nn.ModuleList([Stack(ch[i], ch[i + 1], ncond, norm, d) for i in range(len(ch) - 1)])
            self.mid = Stack(ch[-1], ch[-1], ncond, norm, d)
            self.up = nn.ModuleList([Stack(ch[i + 1] + ch[i], ch[i], ncond, norm, d)
                                     for i in range(len(ch) - 1)][::-1])
        self.out = nn.Conv2d(ch[0], 1, 3, padding=1)

    def forward(self, x, logsig):
        c = self.cond(logsig[:, None])
        h = self.inp(x)
        skips = []
        for d in self.down:
            skips.append(h)
            h = d(Fn.avg_pool2d(h, 2), c)
        h = self.mid(h, c)
        for u in self.up:
            s = skips.pop()
            h = Fn.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = u(torch.cat([h, s], 1), c)
        return self.out(h)


# --------------------------------------------------------------------------- data
def to_img(vec, midx, shape, dev):
    """(B,P) masked vectors -> (B,1,ny,nx) images on dev."""
    b = vec.shape[0]
    img = torch.zeros((b, shape[0] * shape[1]), device=dev, dtype=torch.float32)
    img[:, midx] = torch.as_tensor(np.ascontiguousarray(vec), device=dev, dtype=torch.float32)
    return img.reshape(b, 1, shape[0], shape[1])


def map_seed(vec_row):
    """Deterministic per-map seed from the map's OWN bytes.  Gate-1: no index, no ordering."""
    h = hashlib.blake2b(np.ascontiguousarray(vec_row, dtype=np.float32).tobytes(), digest_size=8)
    return int.from_bytes(h.digest(), "little") % (2 ** 31 - 1)


# --------------------------------------------------------------------------- features
def ann_bins(ny, nx, nann, dev):
    ky = torch.fft.fftfreq(ny, d=1.0, device=dev)[:, None]
    kx = torch.fft.rfftfreq(nx, d=1.0, device=dev)[None, :]
    kr = torch.sqrt(ky ** 2 + kx ** 2)
    kmax = float(kr.max())
    # log-spaced in |k| so the deep small-scale band is not swamped by the low-k annuli
    e = np.geomspace(max(kr[kr > 0].min().item(), 1e-4), kmax, nann + 1)
    idx = torch.zeros_like(kr, dtype=torch.long)
    for i in range(1, nann):
        idx = idx + (kr >= e[i]).long()
    return idx.reshape(-1)


def band_power(field, aidx, nann):
    F = torch.fft.rfft2(field[:, 0])
    p = (F.real ** 2 + F.imag ** 2).reshape(field.shape[0], -1)
    out = torch.zeros(field.shape[0], nann, device=field.device, dtype=p.dtype)
    out.scatter_add_(1, aidx[None].expand(field.shape[0], -1), p)
    cnt = torch.bincount(aidx, minlength=nann).clamp(min=1).to(p.dtype)
    return torch.log(out / cnt[None] + 1e-30)


def proj_profile(u, xh, nbin=None):
    """E[eps_hat | xhat0 quantile bin], per map.

    THE POINT OF THE WHOLE STREAM.  E71 measured that denoising PROJECTS an OoD map onto the
    training manifold; that projection error is what the residual carries, and it is a function
    of the local signal level, not of its total power.  A band-power of the residual is blind to
    it (phase-blind, 2-pt); this profile is not.

    `nbin=None` (NOT `nbin=NPRO`): a default argument is bound at def time, so an env override
    would have been silently ignored here while band_power honoured it -- giving a feature vector
    of the wrong length.
    """
    if nbin is None:
        nbin = NPRO
    q = torch.linspace(0, 1, nbin + 1, device=u.device)[1:-1]
    edges = torch.quantile(xh, q, dim=1).T                       # (B, nbin-1)
    # torch.bucketize takes 1-D boundaries, so the batch is walked explicitly
    b = torch.stack([torch.bucketize(xh[i], edges[i].contiguous()) for i in range(xh.shape[0])])
    s = torch.zeros(u.shape[0], nbin, device=u.device, dtype=u.dtype)
    c = torch.zeros(u.shape[0], nbin, device=u.device, dtype=u.dtype)
    s.scatter_add_(1, b, u)
    c.scatter_add_(1, b, torch.ones_like(u))
    return s / c.clamp(min=1.0)


@torch.no_grad()
def features(model, vec_noisy, mask_t, midx, aidx, dev, batch=48):
    """(N,P) NOISED masked vectors -> (N, D) multiscale score features.  Pure per-map function."""
    ny, nx = mask_t.shape
    nlev = len(LEVELS)
    D = nlev * FPL
    out = np.empty((vec_noisy.shape[0], D), dtype=np.float32)
    mt = mask_t[None, None].to(torch.float32)
    npix = float(mask_t.sum())
    for i in range(0, vec_noisy.shape[0], batch):
        v = vec_noisy[i:i + batch]
        x0 = to_img(v, midx, (ny, nx), dev) * mt
        cols = []
        for li, mult in enumerate(LEVELS):
            sig = SIGMA * mult
            if mult > 1.0:
                extra = np.sqrt(max(sig ** 2 - SIGMA ** 2, 0.0))
                eps = torch.empty_like(x0)
                for b in range(v.shape[0]):
                    g = torch.Generator(device=dev)
                    g.manual_seed(map_seed(v[b]) + 7919 * li)
                    eps[b] = torch.randn(x0.shape[1:], device=dev, generator=g)
                x = (x0 + extra * eps) * mt
            else:
                x = x0
            ls = torch.full((x.shape[0],), float(np.log(sig)), device=dev)
            e_hat = model(x / sig, ls) * mt            # predicted epsilon (unit variance)
            xhat0 = (x - sig * e_hat) * mt             # denoised field estimate
            u = e_hat[:, 0][:, mask_t]                 # (B, P) score field on the mask
            xh = xhat0[:, 0][:, mask_t]                # (B, P) denoised field on the mask
            m2 = (u ** 2).mean(1)
            um = u.mean(1, keepdim=True)
            us = u.std(1, keepdim=True).clamp(min=1e-12)
            z = (u - um) / us
            xm = xh.mean(1, keepdim=True)
            xs = xh.std(1, keepdim=True).clamp(min=1e-12)
            zx = (xh - xm) / xs
            cols += [torch.log(m2 + 1e-30)[:, None],
                     (xh ** 2).mean(1).log()[:, None],
                     (z ** 3).mean(1)[:, None],
                     (z ** 4).mean(1)[:, None],
                     band_power(e_hat, aidx, NANN_F),
                     band_power(xhat0, aidx, NANN_F),
                     (z * zx).mean(1)[:, None],
                     proj_profile(z, zx)]
            del x, e_hat, xhat0, u, xh, z, zx
        out[i:i + batch] = torch.cat(cols, 1).float().cpu().numpy()
        del x0
    assert npix > 0
    return out


# --------------------------------------------------------------------------- profiled chi2
def fit_models(feat, ncos, nreal, ridge=RIDGE):
    f = feat.reshape(ncos, nreal, -1).astype(np.float64)
    mus = f.mean(1)
    icovs = np.empty((ncos, f.shape[2], f.shape[2]))
    for c in range(ncos):
        d = f[c] - mus[c]
        cov = d.T @ d / (nreal - 1)
        cov += ridge * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        icovs[c] = np.linalg.inv(cov)
    return mus, icovs


def profiled_chi2(feat, mus, icovs, chunk=4096):
    out = np.empty(feat.shape[0])
    for i in range(0, feat.shape[0], chunk):
        f = feat[i:i + chunk].astype(np.float64)
        best = None
        for c in range(mus.shape[0]):
            d = f - mus[c]
            q = np.einsum("ij,jk,ik->i", d, icovs[c], d)
            best = q if best is None else np.minimum(best, q)
        out[i:i + chunk] = best
    return out


# --------------------------------------------------------------------------- main
def main():
    out_dir = sys.argv[1]
    epochs = int(os.environ.get("JP_EPOCHS", "6"))
    width = int(os.environ.get("JP_WIDTH", "32"))
    smoke = int(os.environ.get("JP_SMOKE", "0"))   # >0 = run the whole path at toy size
    seed = int(os.environ.get("JP_SEED", "0"))     # MODEL seed only; the noise draws stay fixed
    torch.manual_seed(seed)                        # so a seed contrast isolates the network
    os.makedirs(out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    mask = np.load(MASK).astype(bool)
    ny, nx = mask.shape
    midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
    mask_t = torch.as_tensor(mask, device=dev)
    aidx = ann_bins(ny, nx, NANN_F, dev)
    kmm = np.load(TRAIN, mmap_mode="r")
    ncos, nreal_all, npix = kmm.shape
    ntr = R_TR_HI
    if smoke:
        ncos, ntr = 6, 40
    print(f"[*] {ncos} cosmologies x {nreal_all} realizations, {npix} px, dev={dev} "
          f"smoke={smoke}", flush=True)
    # preload: random access over 6.8 GB on Lustre every epoch is the wrong I/O pattern
    kappa = np.asarray(kmm[:ncos, :ntr])                     # f16
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI])          # f16
    print(f"[*] preloaded train {kappa.shape} holdout {khold.shape}  "
          f"{time.time()-t0:.0f}s", flush=True)

    # ---- train -------------------------------------------------------------
    model = ScoreNet(width=width).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    tr_pairs = [(c, r) for c in range(ncos) for r in range(ntr)]
    batch = 16
    steps = epochs * (len(tr_pairs) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(dev)
    print(f"[*] {npar/1e6:.2f}M params, {steps} steps", flush=True)
    mt = mask_t[None, None].to(torch.float32)
    step = 0
    for ep in range(epochs):
        rng.shuffle(tr_pairs)
        tot = n = 0
        model.train()
        for bi in range(len(tr_pairs) // batch):
            sel = tr_pairs[bi * batch:(bi + 1) * batch]
            v = np.stack([np.asarray(kappa[c, r], dtype=np.float32) for c, r in sel])
            x0 = to_img(v, midx, (ny, nx), dev) * mt
            mult = torch.exp(torch.rand(batch, device=dev) * np.log(3.0))
            sig = (SIGMA * mult)[:, None, None, None]
            eps = torch.randn_like(x0)
            x = (x0 + sig * eps) * mt
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev):
                pred = model(x / sig, torch.log(sig[:, 0, 0, 0]))
                loss = (((pred - eps) * mt) ** 2).sum() / (batch * float(mask.sum()))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            tot += float(loss.detach()) * batch
            n += batch
        print(f"[{ep:2d}] eps-mse {tot/n:.5f} (1.0 = no skill)  {time.time()-t0:.0f}s", flush=True)
    model.eval()

    # ---- reference features on TRAINING maps (kit-noised, same code path) ---
    def noise_for(v, seed):
        g = np.random.default_rng(seed)
        return (g.standard_normal(v.shape) * SIGMA).astype(np.float32)

    ref = np.empty((ncos * ntr, len(LEVELS) * FPL), dtype=np.float32)
    k = 0
    for c in range(ncos):
        v = np.asarray(kappa[c, :ntr], dtype=np.float32)
        ref[k:k + ntr] = features(model, v + noise_for(v, 1000 + c), mask_t, midx, aidx, dev)
        k += ntr
        if c % 20 == 0:
            print(f"    ref cosmology {c}/{ncos}  {time.time()-t0:.0f}s", flush=True)
    mus, icovs = fit_models(ref, ncos, ntr, ridge=(1e-2 if smoke else RIDGE))
    np.save(os.path.join(out_dir, "ref_feat.npy"), ref)

    # ---- held-out InD null + the OoD arms, on the SAME 2424 maps ------------
    vec0 = khold.reshape(-1, npix).astype(np.float32)
    cos_id = np.repeat(np.arange(ncos), BS.R_HI - BS.R_LO)
    noise = noise_for(vec0, 424242)
    null_feat = features(model, vec0 + noise, mask_t, midx, aidx, dev)
    null = profiled_chi2(null_feat, mus, icovs)
    print(f"[*] null n={null.size} median {np.median(null):.2f} q99.9 "
          f"{np.quantile(null,0.999):.2f}  {time.time()-t0:.0f}s", flush=True)

    res = {"n_params": npar, "epochs": epochs, "levels": list(LEVELS), "seed": seed,
           "null_median": float(np.median(null)), "arms": {}}
    arm_scores = {"null": null}
    for kind, amps in BS.ARMS:
        if kind == "heavytail":
            continue            # its treatment IS the noise draw, which build_arm does not apply
        for amp in amps:
            tag = f"{kind}_{amp:g}"
            maps, st = BS.build_arm(vec0, mask_t, kind, amp, noise, seed=7 + int(amp * 1000), dev=dev)
            f = features(model, maps, mask_t, midx, aidx, dev)
            s = profiled_chi2(f, mus, icovs)
            row = BS.tpr_curve(s, null)
            row.update(st)
            res["arms"][tag] = row
            arm_scores[tag] = s
            print(f"  {tag:>18s}  grid_mean {row['grid_mean']:.4f}  "
                  f"tpr@.001 {row['tpr@0.001']:.4f}  dvar {st['dvar_pct']:+.2f}%", flush=True)
            del maps, f
    np.savez_compressed(os.path.join(out_dir, "arm_scores.npz"), **arm_scores)

    # ---- the public test set, so a candidate needs no second job --------------
    if int(os.environ.get("JP_TEST", "0")):
        tv = np.load(TEST, mmap_mode="r")
        tf = np.empty((tv.shape[0], len(LEVELS) * FPL), dtype=np.float32)
        for i in range(0, tv.shape[0], 500):
            tf[i:i + 500] = features(model, np.asarray(tv[i:i + 500], dtype=np.float32),
                                     mask_t, midx, aidx, dev)
        ts = profiled_chi2(tf, mus, icovs)
        np.save(os.path.join(out_dir, "test_feat.npy"), tf)
        np.save(os.path.join(out_dir, "test_score.npy"), ts)
        res["test_n"] = int(ts.size)
        res["test_above_null_q999"] = float((ts > np.quantile(null, 0.999)).mean())
        print(f"[*] test n={ts.size} frac above null q99.9 "
              f"{res['test_above_null_q999']:.4f}  {time.time()-t0:.0f}s", flush=True)

    # no-op control must sit at the nominal grid mean; positive control must saturate
    res["control_none"] = res["arms"]["none_0"]["grid_mean"]
    res["control_phaseband"] = res["arms"]["phaseband_1"]["grid_mean"]
    res["cos_id_sha"] = int(cos_id.sum())
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=2)
    torch.save({"model": model.state_dict(), "width": width}, os.path.join(out_dir, "score.pt"))
    np.save(os.path.join(out_dir, "null.npy"), null)
    print(f"[+] done {time.time()-t0:.0f}s  none={res['control_none']:.4f} "
          f"phaseband={res['control_phaseband']:.4f}", flush=True)


if __name__ == "__main__":
    main()
