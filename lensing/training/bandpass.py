"""Band-pass the convergence map, so a CNN can be given SCALE-RESOLVED supervision.

Motivation is measured, not aesthetic (E24).  Splitting a theta estimator by SCALE catches
what global cosmology-profiling absorbs: on the physically-generated TAGN_high family the
scale-split disagreement scores 0.0402 against a random-split control band of 0.0129-0.0155
(2.6x), while dz_high and f0_high sit inside their own random bands exactly as the mechanism
predicts.  And the signal is carried by the NON-GAUSSIAN scale contrast (peaks/moments at
8-16 vs 2-4 arcmin), not by the power-spectrum l-split.

The incumbent CNN is trained to predict the 5 labels from the WHOLE map, so nothing in its
objective asks it to keep the scales separable -- it is free to marginalise over them.
Training one CNN per band forces scale-resolved parameter information into the embeddings,
and a per-cosmology chi2 over the CONCATENATION then sees a map that "looks like cosmology A
at large scales and cosmology B at small scales" as far from every single-cosmology Gaussian.
That is the absorption-proof version of the incumbent readout.

`band="none"` is an exact identity and is the control: it must reproduce cnnA.

Used by BOTH train_cnn.py and embed_cnn.py, at the same point in the pipeline (after noise,
after masking), so training and inference cannot drift apart.
"""
import torch

PIX_ARCMIN = 2.0


def _gauss_lowpass(img, sigma_arcmin, pix=PIX_ARCMIN):
    """Isotropic Gaussian low-pass on the last two axes, via FFT."""
    s = sigma_arcmin / pix
    ny, nx = img.shape[-2:]
    ky = torch.fft.fftfreq(ny, device=img.device, dtype=torch.float32)[:, None]
    kx = torch.fft.fftfreq(nx, device=img.device, dtype=torch.float32)[None, :]
    k2 = (ky ** 2 + kx ** 2) * (2 * torch.pi) ** 2
    w = torch.exp(-0.5 * k2 * s * s)
    return torch.fft.ifft2(torch.fft.fft2(img.float()) * w).real


def apply_band(img, band, sigma_arcmin=8.0, pix=PIX_ARCMIN, sigma_lo=0.0):
    """img: (..., ny, nx) tensor. band: none | low | high | pass.

    `pass` keeps only structure BETWEEN sigma_lo and sigma_arcmin arcmin.  Motivation is the
    measured noise budget: survey noise is white at sigma=0.02582 per pixel against a per-map
    signal std of 0.0105, so the smallest scales a high-pass band retains are noise-DOMINATED.
    High-pass removes the cosmic-variance-dominated large scales; band-pass additionally
    removes the noise-dominated small ones, keeping only the window where signal/noise is
    best.  At sigma_lo=0 the low cut is the identity and this reduces EXACTLY to band="high",
    which is the built-in control.
    """
    if band == "none":
        return img
    lo = _gauss_lowpass(img, sigma_arcmin, pix)
    if band == "low":
        return lo
    if band == "high":
        return img - lo
    if band == "pass":
        if sigma_lo <= 0:
            return img - lo                       # exact reduction to high-pass
        return _gauss_lowpass(img, sigma_lo, pix) - lo
    raise ValueError(f"unknown band {band!r}")


# ---------------------------------------------------------------------------
# RADIAL SELF-WHITENING (E55).  Motivated by the pinned ID generative model:
# in-distribution maps are a gravity-only ray-traced field with baryons applied
# ONLY as an HMcode transfer function T(k; T_AGN, f_0), plus a Delta_z amplitude
# shift.  Both are SMOOTH ISOTROPIC RADIAL MULTIPLIERS in Fourier space.  So
# renormalising each map's own azimuthally-averaged power profile onto a FIXED
# reference profile removes, exactly and per-map, the whole (T_AGN, f_0, Delta_z)
# nuisance direction AND any error in the assumed survey-noise amplitude -- while
# leaving every phase, i.e. all non-Gaussian morphology, untouched.
#
# The reference profile is multiplied back so the CNN still sees the average
# map's scale-weighting (a pure P^(-1/2) whitening would flatten the spectrum and
# hand the network the noise-dominated high-k modes).  alpha=0 is the exact
# identity control; alpha=1 removes the radial direction completely.
#
# The reference lives INSIDE the checkpoint (train_cnn writes it, embed_cnn reads
# it), so train and inference cannot drift apart.
_RB_CACHE = {}


def radial_bins(ny, nx, nbins=48, device=None):
    """(bin_index_map, n_per_bin) for the rfft2 half-grid, log-spaced in |k|."""
    key = (ny, nx, nbins, str(device))
    if key in _RB_CACHE:
        return _RB_CACHE[key]
    ky = torch.fft.fftfreq(ny, device=device, dtype=torch.float32)[:, None]
    kx = torch.fft.rfftfreq(nx, device=device, dtype=torch.float32)[None, :]
    kk = torch.sqrt(ky ** 2 + kx ** 2)
    kmin = 1.0 / max(ny, nx)
    kmax = 0.5 * 2 ** 0.5
    edges = torch.logspace(float(torch.log10(torch.tensor(kmin))),
                           float(torch.log10(torch.tensor(kmax))),
                           nbins + 1, device=device)
    idx = torch.bucketize(kk.reshape(-1), edges) - 1
    idx = idx.clamp(0, nbins - 1)
    # the DC mode carries the mean, which the mask makes meaningless -> own bin 0
    cnt = torch.bincount(idx, minlength=nbins).float().clamp(min=1.0)
    lk = torch.log(kk.reshape(-1).clamp(min=kmin * 0.5))
    ctr = torch.zeros(nbins, device=device).index_add_(0, idx, lk) / cnt
    out = (idx, cnt, ctr, kk.shape)
    _RB_CACHE[key] = out
    return out


def radial_profile(img, nbins=48):
    """Per-map azimuthally-averaged power in log-spaced |k| bins. img (...,ny,nx)."""
    ny, nx = img.shape[-2:]
    idx, cnt, ctr, hshape = radial_bins(ny, nx, nbins, img.device)
    F = torch.fft.rfft2(img.float())
    p = (F.real ** 2 + F.imag ** 2).reshape(-1, idx.numel())
    prof = torch.zeros(p.shape[0], nbins, device=img.device)
    prof.index_add_(1, idx, p)
    return prof / cnt[None, :]


def radial_whiten(img, ref, alpha=1.0, nbins=48, clip=8.0):
    """Renormalise each map's radial power profile onto `ref` (a (nbins,) tensor).

    W(k) = (ref(k) / P_map(k))**(alpha/2), linearly interpolated in log|k| across
    bin centres, clipped to [1/clip, clip].  alpha=0 is the exact identity.
    """
    if alpha <= 0:
        return img
    sh = img.shape
    im = img.reshape(-1, sh[-2], sh[-1]).float()
    ny, nx = sh[-2], sh[-1]
    idx, cnt, ctr, hshape = radial_bins(ny, nx, nbins, img.device)
    prof = radial_profile(im, nbins).clamp(min=1e-30)
    r = (ref.to(img.device)[None, :].clamp(min=1e-30) / prof) ** (0.5 * alpha)
    r = r.clamp(1.0 / clip, clip)
    # interpolate log W linearly in log|k| onto every mode
    ky = torch.fft.fftfreq(ny, device=img.device, dtype=torch.float32)[:, None]
    kx = torch.fft.rfftfreq(nx, device=img.device, dtype=torch.float32)[None, :]
    lk = torch.log(torch.sqrt(ky ** 2 + kx ** 2).clamp(min=1.0 / max(ny, nx) * 0.5))
    pos = torch.searchsorted(ctr.contiguous(), lk.reshape(-1).contiguous()).clamp(1, nbins - 1)
    lo, hi = pos - 1, pos
    w = ((lk.reshape(-1) - ctr[lo]) / (ctr[hi] - ctr[lo]).clamp(min=1e-12)).clamp(0, 1)
    lr = torch.log(r)
    W = torch.exp(lr[:, lo] * (1 - w)[None, :] + lr[:, hi] * w[None, :])
    Fm = torch.fft.rfft2(im) * W.reshape(-1, *hshape)
    out = torch.fft.irfft2(Fm, s=(ny, nx))
    return out.reshape(sh)
