"""msmakd.py -- msma features averaged over K CPU-seeded noise draws (the E440/E444/E445 stream).

Deployable twin of `e443_msmakdraw16.features_k`: identical arithmetic, but the draw offset is an
explicit argument (per member) instead of an environment variable, and only the K-draw MEAN is
returned, which is all the profiled chi2 reads.  The two upper diffusion levels (1.7x, 3.0x the
survey sigma) add extra Gaussian noise drawn from a CPU `torch.Generator` seeded by the map's OWN
bytes + level + draw index, so a map's score is independent of every other map, of the batch, and
of the device (the E439 CPU/GPU divergence came from a device-side generator).

GPU MEMORY (10-05, e647/e648).  One msma forward over a 48-map batch peaks near 29 GB (deployall's measured peak
allocation 28971 MiB), so the leg failed with CUDA OOM on every emulated card below ~40 GB.  `micro_batch` splits
each batch's forward into the largest divisor of the batch that fits the card (total memory, or the WL_GPU_MEM_GB
override in GiB).  The network is per-map (GroupNorm / eval-mode BatchNorm, convolutions), so a split changes only
cuDNN's algorithm choice, never the arithmetic's meaning; on a card >= ~36 GiB the split is the whole batch and the
code path is byte-for-byte the gated one.
"""
import os

import numpy as np
import torch

import e389_msma as M

MAP_GIB = 0.62          # msma forward activations per map (e648: 28971 MiB / 48 maps = 0.59 GiB, + margin)
HEADROOM_GIB = 6.0      # CUDA context, model weights, the batch's own tensors, allocator fragmentation


def micro_batch(batch, dev):
    """Largest divisor of `batch` whose msma forward fits the card; `batch` itself on CPU or a large card."""
    if not str(dev).startswith("cuda"):
        return batch
    gib = os.environ.get("WL_GPU_MEM_GB", "").strip()
    tot = float(gib) if gib else torch.cuda.get_device_properties(torch.device(dev)).total_memory / 2 ** 30
    fit = max(1, int((tot - HEADROOM_GIB) / MAP_GIB))
    return max(k for k in range(1, batch + 1) if batch % k == 0 and k <= fit)


def _forward(model, u, ls, mb):
    """model(u, ls), split into micro-batches of `mb` maps when mb < the batch (per-map network: same values)."""
    if mb is None or mb >= u.shape[0]:
        return model(u, ls)
    return torch.cat([model(u[j:j + mb], ls[j:j + mb]) for j in range(0, u.shape[0], mb)], 0)


def level_noise(v_row, li, d, shape):
    """Draw `d` of level `li` for one map: CPU generator, moved to the target device later."""
    g = torch.Generator()
    g.manual_seed(M.map_seed(v_row) + 7919 * li + 104729 * d)
    return torch.randn(shape, generator=g)


@torch.no_grad()
def level_cols(model, x, sig, mask_t, aidx, dev, mb=None):
    """e389_msma.features' per-level block, verbatim (as in e440/e443); `mb` = forward micro-batch (None = whole)."""
    ls = torch.full((x.shape[0],), float(np.log(sig)), device=dev)
    e_hat = _forward(model, x / sig, ls, mb) * mask_t[None, None].to(torch.float32)
    mt = mask_t[None, None].to(torch.float32)
    xhat0 = (x - sig * e_hat) * mt
    u = e_hat[:, 0][:, mask_t]
    xh = xhat0[:, 0][:, mask_t]
    m2 = (u ** 2).mean(1)
    um = u.mean(1, keepdim=True)
    us = u.std(1, keepdim=True).clamp(min=1e-12)
    z = (u - um) / us
    xm = xh.mean(1, keepdim=True)
    xs = xh.std(1, keepdim=True).clamp(min=1e-12)
    zx = (xh - xm) / xs
    return torch.cat([torch.log(m2 + 1e-30)[:, None], (xh ** 2).mean(1).log()[:, None],
                      (z ** 3).mean(1)[:, None], (z ** 4).mean(1)[:, None],
                      M.band_power(e_hat, aidx, M.NANN_F), M.band_power(xhat0, aidx, M.NANN_F),
                      (z * zx).mean(1)[:, None], M.proj_profile(z, zx)], 1)


@torch.no_grad()
def features_kd(model, vec_noisy, mask_t, midx, aidx, dev, K, offset=0, batch=48):
    """(N, P) masked vectors -> (N, D) features averaged over draws offset .. offset+K-1."""
    assert K >= 1 and offset >= 0, (K, offset)
    ny, nx = mask_t.shape
    D = len(M.LEVELS) * M.FPL
    out = np.empty((vec_noisy.shape[0], D), dtype=np.float32)
    mt = mask_t[None, None].to(torch.float32)
    mb = micro_batch(batch, dev)
    for i in range(0, vec_noisy.shape[0], batch):
        v = vec_noisy[i:i + batch]
        x0 = M.to_img(v, midx, (ny, nx), dev) * mt
        per_draw = [[] for _ in range(K)]
        for li, mult in enumerate(M.LEVELS):
            sig = M.SIGMA * mult
            if mult > 1.0:
                extra = np.sqrt(max(sig ** 2 - M.SIGMA ** 2, 0.0))
                for d in range(K):
                    eps = torch.empty_like(x0)
                    for b in range(v.shape[0]):
                        eps[b] = level_noise(v[b], li, d + offset, x0.shape[1:]).to(dev)
                    per_draw[d].append(level_cols(model, (x0 + extra * eps) * mt, sig, mask_t,
                                                  aidx, dev, mb))
            else:
                c = level_cols(model, x0, sig, mask_t, aidx, dev, mb)
                for d in range(K):
                    per_draw[d].append(c)
        f = np.stack([torch.cat(per_draw[d], 1).float().cpu().numpy() for d in range(K)], 0)
        out[i:i + batch] = f.mean(0)
    return out
