"""One noise source every extractor can agree on.

WHY.  E168 measured that the K7 disagreement's views read INDEPENDENTLY seeded training noise --
features2 uses `noise_seed*1_000_003 + i*1_009 + sl.start`, embed_cnn and scattering use
`noise_seed*7919 + i*131 + s`, and all three draw per BATCH with different batch sizes and dtypes.
So "disagreement" between two views contains a term that is just two different noise realizations.
Matching it on the five views that happen to share one array was worth +0.02333 at K=1 and
+0.07131 at K=8, and a matched 5-view disagreement beat the deployed 7-view one.

WHAT THIS FIXES.  `shared_noise` seeds ONE generator per (seed, cosmology, realization) and draws
ONE map's noise, in float64, then casts.  The result therefore cannot depend on batch size, batch
boundaries, working dtype or call order -- the three extractors produce bit-comparable noise for
the same map, which is what makes a genuinely matched 7-view disagreement possible.

OPT-IN BY DESIGN.  Every extractor keeps its original path as the default, so all cached artifacts
and every result derived from them stay exactly as they were; only `--shared-noise` switches here.
"""
import torch

MOD = (1 << 62) - 1


def shared_noise(h, w, i, starts, seed, dev, dtype=torch.float64):
    """(len(starts), h, w) unit-variance noise, one independent map per realization index.

    i       cosmology index
    starts  iterable of realization indices within that cosmology
    seed    the draw index (what --noise-seed selects)
    """
    starts = list(starts)
    out = torch.empty((len(starts), h, w), device=dev, dtype=dtype)
    g = torch.Generator(device=dev)
    for j, s in enumerate(starts):
        g.manual_seed((((int(seed) * 1_000_003) + int(i)) * 1_000_003 + int(s)) % MOD)
        out[j] = torch.randn((h, w), generator=g, device=dev, dtype=torch.float64).to(dtype)
    return out
