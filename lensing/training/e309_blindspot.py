"""e309_blindspot.py -- THE LABELLED BLIND-SPOT MAP: which physics does the shipped arm miss?

WHY THIS, AND WHY NOW.  Every error read in this project so far is UNLABELLED: E128/E140
reconstruct a TPR-vs-FPR curve on the hidden mixture through E127's pi, which says HOW MUCH is
missed and nothing about WHAT.  E271 then measured that ~1450 OoD maps are invisible to the
features themselves, and five feature families in a row (E272 blob/Fourier/void/curvature, E287
morphology, E290/E294 matched filters, E288 bulk chi2) came back at or under the bar.  Adding a
sixth guessed family is not the move; measuring WHICH physical departure the deployed arm cannot
see is, because a labelled gap names the statistic instead of inviting another guess.

WHY E275 DID NOT ALREADY ANSWER IT.  E275 perturbed with four RADIAL reweightings (bump, enhance,
steep, lowk) and read chi2 TPR at FPR=0.001 of 0.001-0.002 -- exactly the false-positive rate, i.e.
zero detection even at -13% variance.  That is the CORRECT answer and not a blind spot: the white
paper pins the in-distribution generative model as gravity-only ray tracing times an HMcode T(k),
so a smooth isotropic radial multiplier IS the in-distribution baryon family.  Those four arms
measured the detector's blindness to something it is supposed to be blind to.

WHAT ACTUALLY DISCRIMINATES.  Because baryons enter only as a radial multiplier, which cannot move
Fourier PHASES, in-distribution non-Gaussian structure is RIGIDLY TIED to C_l.  A departure that
the in-distribution family CANNOT produce is therefore one that changes higher-order structure AT
FIXED C_l.  So every physics arm here is C_l-RESTORED after perturbation: the perturbed map's 2D
power is rescaled annulus by annulus back onto its own unperturbed power, leaving only the
phase/higher-order content as the signal.  An arm that survives that restoration and is still
missed is a real hole; an arm that is caught confirms the tie is already being exploited.

THE ARMS.  `none` is the control and must return TPR = FPR.  `phaseband` (phases randomised inside
an annulus) is the POSITIVE CONTROL: it destroys non-Gaussianity at fixed C_l, so any working
non-Gaussian detector must catch it, and a null there would mean the harness -- not the physics --
is dead.  `compactneg` is the second positive control, aimed at the deep-tail hinge specifically.
The rest are physically motivated departures the in-distribution family cannot reach: skewness
change at fixed C_l (nlpos/nlneg, modified-gravity-like), peak suppression at fixed C_l (clippeak,
the FLAMINGO feedback signature of 5-30% fewer peaks at fixed kappa), an anisotropic additive
component (aniso, a PSF-residual / additive-shear systematic), a lens-lens coupling term
(postborn), and a heavier-tailed SHAPE NOISE (heavytail) motivated by E303's measurement that the
organizers' own noise puts 3.5x more mass in the deep tail than the kit's Gaussian model does.

THE READOUT IS IN THE LEADERBOARD'S OWN CURRENCY.  Thresholds come from an INDEPENDENT
in-distribution population -- the 4000 ORGANIZER-noised Phase-1 maps scored through this same
shipped package by E303 -- never from the arm being measured, and never from the test set.  For
each arm we report TPR at FPR .001/.005/.01/.05 and the mean TPR over the metric's own 100
log-spaced FPR grid, which is exactly the leaderboard statistic restricted to that arm's physics.

PAIRED DESIGN.  Every arm reuses ONE shared noise draw over the same 2424 held-out in-distribution
maps (training realizations 232..255, which no fitted constant in the package has seen), so an
arm-minus-control difference cancels the draw.  The only exception is `heavytail`, whose treatment
IS the noise -- it is differenced against the control at matched sigma.

GATE 1: all thresholds are training-side order statistics, the test set is never read, and every
score is deployall.py's per-map function of one map's own pixels.
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("LENSING_DATA_DIR", "data")
TRAIN = os.path.join(DATA, "WIDE12H_bin2_2arcmin_kappa_newrealization.npy")
MASK = os.path.join(DATA, "WIDE12H_bin2_2arcmin_mask.npy")
SIGMA = 0.025820                       # kit noise model, verified in # Setup
R_LO, R_HI = 232, 256                  # held-out realizations; no fitted constant has seen them
FPR = np.logspace(np.log10(0.001), np.log10(0.05), 100)
REPORT_F = [0.001, 0.005, 0.01, 0.05]
NANN = 64                              # annuli for the C_l restoration
CHUNK = 202                            # maps per GPU chunk (2424 = 12 x 202)

# (name, amplitude list).  Amplitudes are deliberately small: the point is where detection DIES,
# so each family is run at a weak and a moderate setting and read as a dose-response.
ARMS = [
    ("none", [0.0]),
    ("phaseband", [0.35, 1.0]),        # positive control: phases randomised in an annulus band
    ("compactneg", [8.0, 24.0]),       # positive control for the hinge: N compact negative blobs
    ("nlpos", [0.15, 0.40]),
    ("nlneg", [0.15, 0.40]),
    ("clippeak", [0.002, 0.010]),      # fraction of the map's own highest pixels flattened
    ("aniso", [0.03, 0.08]),
    ("postborn", [0.15, 0.40]),
    ("heavytail", [3.0, 6.0]),         # Student-t dof of the shape noise, matched sigma
]


def kgrid(ny, nx, dev):
    ky = torch.fft.fftfreq(ny, d=1.0, device=dev)[:, None]
    kx = torch.fft.rfftfreq(nx, d=1.0, device=dev)[None, :]
    return torch.sqrt(ky ** 2 + kx ** 2), torch.atan2(ky.expand(ny, kx.shape[1]),
                                                      kx.expand(ny, kx.shape[1]) + 1e-30)


def ann_index(kr, nann):
    """Annulus id per Fourier mode, equal-width in |k| up to Nyquist."""
    kmax = float(kr.max())
    idx = torch.clamp((kr / kmax * nann).long(), 0, nann - 1)
    return idx


def restore_cl(pert, orig, aidx, nann):
    """Rescale `pert`'s 2D power annulus-by-annulus back onto `orig`'s.  Phases untouched.

    This is what makes an arm a FIXED-C_l perturbation: whatever the operation did to the power
    spectrum is undone, so only the phase / higher-order content survives as signal.
    """
    Fp, Fo = torch.fft.rfft2(pert), torch.fft.rfft2(orig)
    pp = (Fp.real ** 2 + Fp.imag ** 2)
    po = (Fo.real ** 2 + Fo.imag ** 2)
    flat = aidx.reshape(1, -1)
    B = pert.shape[0]
    sp = torch.zeros(B, nann, device=pert.device, dtype=pp.dtype)
    so = torch.zeros(B, nann, device=pert.device, dtype=po.dtype)
    sp.scatter_add_(1, flat.expand(B, -1), pp.reshape(B, -1))
    so.scatter_add_(1, flat.expand(B, -1), po.reshape(B, -1))
    ratio = torch.sqrt(torch.clamp(so, min=1e-30) / torch.clamp(sp, min=1e-30))
    g = torch.gather(ratio, 1, flat.expand(B, -1)).reshape(pp.shape)
    return torch.fft.irfft2(Fp * g, s=pert.shape[-2:])


def perturb(img, kind, amp, kr, phi, aidx, mask_t, gen):
    """img: (B, ny, nx) float32 noiseless, masked.  Returns the perturbed image, C_l-restored."""
    if kind == "none":
        return img
    if kind == "heavytail":
        return img                      # the treatment is the noise, applied later
    ny, nx = img.shape[-2:]
    if kind == "phaseband":
        F = torch.fft.rfft2(img)
        kmax = float(kr.max())
        lo, hi = 0.10 * kmax, (0.10 + 0.55 * amp) * kmax
        band = ((kr >= lo) & (kr < hi)).to(F.dtype)
        ang = 2 * np.pi * torch.rand(F.shape, device=F.device, generator=gen)
        rnd = torch.polar(torch.ones_like(ang), ang)
        F = F * (1 - band) + F * band * rnd
        out = torch.fft.irfft2(F, s=(ny, nx))
    elif kind == "compactneg":
        out = img.clone()
        n = int(amp)
        sd = img.reshape(img.shape[0], -1).std(1).reshape(-1, 1, 1)
        depth = float(os.environ.get("JP_BLOBDEPTH", "3.0"))
        yy = torch.arange(ny, device=img.device)[:, None]
        xx = torch.arange(nx, device=img.device)[None, :]
        for _ in range(n):
            cy = torch.randint(0, ny, (img.shape[0],), device=img.device, generator=gen)
            cx = torch.randint(0, nx, (img.shape[0],), device=img.device, generator=gen)
            r2 = ((yy[None] - cy[:, None, None]) ** 2 + (xx[None] - cx[:, None, None]) ** 2)
            out = out - depth * sd * torch.exp(-0.5 * r2 / 2.0 ** 2)
    elif kind in ("nlpos", "nlneg"):
        s = amp * (1.0 if kind == "nlpos" else -1.0)
        m2 = (img ** 2).mean(dim=(-2, -1), keepdim=True)
        sd = img.reshape(img.shape[0], -1).std(1).reshape(-1, 1, 1)
        out = img + s * (img ** 2 - m2) / torch.clamp(sd, min=1e-12)
    elif kind == "clippeak":
        vals = img[:, mask_t]
        k = max(1, int(round(amp * vals.shape[1])))
        q = torch.topk(vals, k, dim=1).values[:, -1].reshape(-1, 1, 1)
        out = torch.minimum(img, q)
    elif kind in ("aniso", "isorand"):
        F = torch.fft.rfft2(img)
        rnd = torch.randn(img.shape, device=img.device, generator=gen)
        Fr = torch.fft.rfft2(rnd)
        shape = torch.abs(F)
        # `isorand` is the DECISIVE CONTROL for the anisotropy claim: the identical random-phase
        # addition with the quadrupole modulation removed.  If aniso == isorand at every amplitude,
        # the directional content carries exactly nothing and what little is detected at high
        # amplitude is just the non-Gaussianity dilution any random-phase addition causes.
        quad = (1.0 + 0.9 * torch.cos(2 * phi)) if kind == "aniso" else torch.ones_like(phi)
        Fa = Fr / torch.clamp(torch.abs(Fr) + 1e-30, min=1e-30) * shape * quad
        a = torch.fft.irfft2(Fa, s=(ny, nx))
        sd = img.reshape(img.shape[0], -1).std(1).reshape(-1, 1, 1)
        asd = a.reshape(a.shape[0], -1).std(1).reshape(-1, 1, 1)
        out = img + amp * sd * a / torch.clamp(asd, min=1e-12)
    elif kind == "postborn":
        F = torch.fft.rfft2(img)
        kmax = float(kr.max())
        w = torch.exp(-0.5 * (kr / (0.06 * kmax)) ** 2)
        sm = torch.fft.irfft2(F * w, s=(ny, nx))
        c = img * sm
        sd = img.reshape(img.shape[0], -1).std(1).reshape(-1, 1, 1)
        csd = c.reshape(c.shape[0], -1).std(1).reshape(-1, 1, 1)
        out = img + amp * sd * (c - c.mean(dim=(-2, -1), keepdim=True)) / torch.clamp(csd, min=1e-12)
    else:
        raise ValueError(f"unknown perturbation kind {kind}")
    return restore_cl(out, img, aidx, NANN)


def build_arm(vec0, mask_t, kind, amp, noise, seed, dev):
    """vec0: (N, P) float32 noiseless on GPU-friendly CPU memory.  Returns (N, P) float32 noised."""
    ny, nx = mask_t.shape
    kr, phi = kgrid(ny, nx, dev)
    aidx = ann_index(kr, NANN)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    out = np.empty_like(vec0)
    stats = []
    for i in range(0, vec0.shape[0], CHUNK):
        v = torch.from_numpy(vec0[i:i + CHUNK]).to(dev)
        img = torch.zeros((v.shape[0], ny, nx), device=dev, dtype=v.dtype)
        img[:, mask_t] = v
        p = perturb(img, kind, amp, kr, phi, aidx, mask_t, gen)
        p = p * mask_t[None].to(p.dtype)
        pv = p[:, mask_t]
        out[i:i + CHUNK] = pv.cpu().numpy()
        vs = v.reshape(v.shape[0], -1)
        ps = pv.reshape(pv.shape[0], -1)
        stats.append([float(ps.std()), float(vs.std()),
                      float((((ps - ps.mean(1, keepdim=True)) / ps.std(1, keepdim=True)) ** 3).mean()),
                      float((((vs - vs.mean(1, keepdim=True)) / vs.std(1, keepdim=True)) ** 3).mean())])
        del v, img, p, pv
    st = np.mean(np.array(stats), 0)
    return out + noise, dict(dvar_pct=float(100.0 * ((st[0] / st[1]) ** 2 - 1.0)),
                             skew=float(st[2]), skew_ctl=float(st[3]))


def score_arm(tag, maps, out_dir, model_d, hinge_d, work):
    """Run the GATED deploy path on one arm's maps and return its ood_scores."""
    mp = os.path.join(work, f"maps_{tag}.npy")
    np.save(mp, maps)
    od = os.path.join(out_dir, f"arm_{tag}")
    os.makedirs(od, exist_ok=True)
    env = dict(os.environ)
    env.pop("JP_REF_BASE", None)
    env.pop("JP_REF_FLAG", None)
    armwork = os.path.join(work, f"w_{tag}")
    os.makedirs(armwork, exist_ok=True)
    env["SLURM_TMPDIR"] = armwork
    cmd = [sys.executable, os.path.join(HERE, "deployall.py"), od, mp, model_d, hinge_d]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-4000:] + "\n" + r.stderr[-4000:] + "\n")
        raise RuntimeError(f"deployall failed on arm {tag}")
    s = np.load(os.path.join(od, "ood_scores.npy")).astype(np.float64)
    fl = np.load(os.path.join(od, "flag.npy"))
    os.remove(mp)
    subprocess.run(["rm", "-rf", armwork], check=False)
    return s, int(fl.sum())


def tpr_curve(scores, null):
    """TPR at each FPR in the metric's own grid, thresholds from the INDEPENDENT null."""
    thr = np.quantile(null, 1.0 - FPR)
    t = np.array([float((scores > x).mean()) for x in thr])
    at = {f"tpr@{f:g}": float((scores > np.quantile(null, 1.0 - f)).mean()) for f in REPORT_F}
    at["grid_mean"] = float(t.mean())
    return at


def main():
    out_dir, model_d, hinge_d = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    assert os.environ.get("JP_LIFT", "").strip(), "JP_LIFT is required and is BASE-SPECIFIC"
    null_p = os.environ.get("JP_NULL", os.path.join(HERE, "results", "e303_p1noisy_fp_s0",
                                                    "scores_p1noisy.npy"))
    only = [x for x in os.environ.get("JP_ARMS", "").split(",") if x]
    spec = os.environ.get("JP_ARMSPEC", "").strip()
    arms = ARMS
    if spec:
        arms = []
        for part in spec.split(","):
            kind, _, amps = part.partition(":")
            arms.append((kind, [float(a) for a in amps.split("|")] if amps else [0.0]))
        print(f"[*] JP_ARMSPEC overrides the arm list: {[(k, a) for k, a in arms]}", flush=True)
    work = os.environ.get("SLURM_TMPDIR", out_dir)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    null = np.load(null_p).astype(np.float64)
    print(f"[*] independent in-distribution null: {null.shape[0]} ORGANIZER-noised maps from "
          f"{os.path.basename(os.path.dirname(null_p))}", flush=True)

    mask = np.load(MASK)
    mask_t = torch.from_numpy(mask).to(dev)
    tr = np.load(TRAIN, mmap_mode="r")
    vec0 = np.ascontiguousarray(tr[:, R_LO:R_HI, :]).reshape(-1, tr.shape[-1]).astype(np.float32)
    print(f"[*] held-out in-distribution maps {vec0.shape} (realizations {R_LO}..{R_HI - 1})",
          flush=True)

    rng = np.random.default_rng(20260916)
    gauss = np.empty_like(vec0)
    for i in range(0, vec0.shape[0], CHUNK):
        gauss[i:i + CHUNK] = (rng.standard_normal(
            (min(CHUNK, vec0.shape[0] - i), vec0.shape[1]), dtype=np.float32) * SIGMA)

    res, ctl = {}, None
    for kind, amps in arms:
        for amp in amps:
            tag = kind if kind == "none" else f"{kind}_{amp:g}"
            if only and kind not in only:
                continue
            if kind == "heavytail":
                nu = amp
                noise = np.empty_like(vec0)
                for i in range(0, vec0.shape[0], CHUNK):
                    t = rng.standard_t(nu, size=(min(CHUNK, vec0.shape[0] - i), vec0.shape[1]))
                    noise[i:i + CHUNK] = (t / np.sqrt(nu / (nu - 2.0)) * SIGMA).astype(np.float32)
                maps, st = vec0 + noise, dict(dvar_pct=0.0, skew=0.0, skew_ctl=0.0)
            else:
                maps, st = build_arm(vec0, mask_t, kind, amp, gauss, 7000 + len(res), dev)
            s, nflag = score_arm(tag, maps, out_dir, model_d, hinge_d, work)
            row = tpr_curve(s, null)
            row.update(st)
            row["hinge_flagged"] = nflag
            row["kind"], row["amp"] = kind, float(amp)
            if kind == "none":
                ctl = row
            res[tag] = row
            print(f"    {tag:16s} dvar {row['dvar_pct']:+6.2f}%  skew {row['skew']:+.3f}"
                  f" (ctl {row['skew_ctl']:+.3f})  flag {nflag:4d}"
                  f"  TPR .001 {row['tpr@0.001']:.3f}  .01 {row['tpr@0.01']:.3f}"
                  f"  .05 {row['tpr@0.05']:.3f}  GRID {row['grid_mean']:.4f}", flush=True)
            del maps

    assert ctl is not None, "the `none` control arm must run: it is the harness's own null"
    mbar = float(FPR.mean())
    ctl_dev = abs(ctl["grid_mean"] - mbar)
    print(f"\n[*] CONTROL `none`: grid-mean TPR {ctl['grid_mean']:.4f} vs the FPR grid mean "
          f"{mbar:.4f} — deviation {ctl_dev:.4f}", flush=True)
    print(f"[*] the control is an in-distribution sample scored against an INDEPENDENT "
          f"in-distribution null, so a deviation far above the {1.0 / np.sqrt(len(null)):.4f} "
          f"sampling scale would mean the two populations differ, not that detection occurred.",
          flush=True)

    lift = {k: v["grid_mean"] - ctl["grid_mean"] for k, v in res.items()}
    order = sorted(lift, key=lambda k: lift[k])
    print("\n[*] ARMS RANKED BY DETECTION, WORST FIRST (grid-mean TPR minus the control's):",
          flush=True)
    for k in order:
        print(f"    {k:16s} {lift[k]:+.4f}", flush=True)
    pos = [k for k in res if k.startswith(("phaseband", "compactneg"))]
    pos_ok = all(lift[k] > 4.0 * ctl_dev + 0.02 for k in pos) if pos else None
    print(f"\n[*] POSITIVE CONTROLS {sorted(pos)}: "
          f"{'all detected' if pos_ok else 'NOT all detected'} "
          f"— {'a null on a physics arm is therefore interpretable' if pos_ok else 'a null on a physics arm is NOT interpretable; the harness could not see a planted effect'}",
          flush=True)

    res["_control_deviation"] = ctl_dev
    res["_positive_controls_detected"] = bool(pos_ok) if pos_ok is not None else None
    res["e309_worst_arm"] = order[0] if order else None
    res["e309_worst_lift"] = float(lift[order[0]]) if order else None
    json.dump(res, open(os.path.join(out_dir, "e309.json"), "w"), indent=1)
    print(f"[*] wrote {os.path.join(out_dir, 'e309.json')}", flush=True)


if __name__ == "__main__":
    main()
