"""OoD detector: goodness-of-fit chi^2 against the training cosmology manifold.

Pure per-map scoring. All fitted quantities (per-cosmology means, covariances,
the interpolator) come from TRAINING data only, so score(x) depends on nothing
but x -- the organizers' reordering check passes by construction.

Key departures from the starting kit's baseline, each a deliberate lever:
  L1  score = raw chi^2, NOT -p_value. The kit's p-value is quantised over the
      training statistic and SATURATES (every map beyond all training values ties
      at the top). The metric is 100% TPR at FPR in [0.001,0.05]; ties there
      destroy resolution. A monotone continuous statistic is strictly better.
  L2  shrinkage of the per-cosmology covariance toward the pooled covariance.
      With d features and only 256 realisations per cosmology, the per-cosmology
      inverse-covariance is noisy, and that noise inflates the InD right tail --
      exactly the region the metric reads.
  L3  profile the full -2 log L (including log det) over cosmology, not just chi^2
      at a chi^2-argmin.
"""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator


class KNNOoD:
    """Local-support OoD score: distance to the k-th nearest NOISY TRAINING map.

    Attacks two named failure mechanisms of the chi^2 incumbent, both of which bite
    hardest exactly in the low-FPR band this metric reads:

      * composite-null overfitting -- profiling over (Omega_m, S_8) lets the null
        model move to the closest point on the InD manifold and explain the anomaly
        away. A k-NN support score never grants the null that freedom.
      * thick InD tail -- the InD manifold is a curved, non-Gaussian mixture over
        cosmology x nuisance x noise. A single global ellipsoid assigns rare-but-
        genuine InD maps a large chi^2, which inflates the threshold at FPR 1e-3.
        Local support density does not average the manifold into one covariance.

    Reference cloud = training maps only; each test map is scored independently, so
    the per-sample independence constraint holds.
    """

    def __init__(self, k=32, whiten="pooled", n_pca=0):
        self.k = k
        self.whiten = whiten
        self.n_pca = n_pca

    def fit(self, feats, cosmo=None):
        nc, ns, d = feats.shape
        flat = feats.reshape(-1, d)
        self.mu0 = flat.mean(0)
        self.sd0 = flat.std(0)
        self.sd0[self.sd0 < 1e-12] = 1.0
        z = (flat - self.mu0) / self.sd0

        if self.whiten == "pooled":
            # whiten by the WITHIN-cosmology scatter, so distances are measured in
            # units of genuine InD spread rather than of the cosmology range itself
            zz = z.reshape(nc, ns, d)
            dl = (zz - zz.mean(1, keepdims=True)).reshape(-1, d)
            C = dl.T @ dl / (len(dl) - 1)
        else:
            C = z.T @ z / (len(z) - 1)
        C += 1e-6 * np.eye(d)
        w, V = np.linalg.eigh(C)
        w = np.maximum(w, 1e-3 * w[-1])
        if self.n_pca:
            keep = slice(d - self.n_pca, d)
            V, w = V[:, keep], w[keep]
        self.W = V / np.sqrt(w)[None, :]        # (d, m) whitening map
        self.ref = z @ self.W
        return self

    def score(self, X, chunk=512):
        z = ((X - self.mu0) / self.sd0) @ self.W
        R = torch.as_tensor(self.ref)
        out = np.empty(len(z))
        for s in range(0, len(z), chunk):
            q = torch.as_tensor(z[s:s + chunk])
            dist = torch.cdist(q, R)
            kth = dist.kthvalue(self.k, dim=1).values
            out[s:s + chunk] = kth.numpy()
        return out


class GMMOoD:
    """Density readout: a Gaussian MIXTURE per cosmology instead of one Gaussian.

    Tests whether the single-Gaussian-per-cosmology assumption is what limits the
    chi^2 readout. kNN (a fully nonparametric density) is monotonically worse than
    chi^2 on these embeddings (0.336/0.322/0.310 at k=4/32/128 vs 0.367), which
    suggests the Gaussian is not the bottleneck -- but kNN also throws away the
    covariance structure entirely, so a mixture is the intermediate that separates
    "Gaussian is wrong" from "local density estimation is just noisy here".

    Score = negative log-likelihood under the best-fitting cosmology's mixture.
    """

    def __init__(self, n_components=3, reg=1e-4, seed=0):
        self.n_components = n_components
        self.reg = reg
        self.seed = seed

    def fit(self, feats, cosmo=None):
        from sklearn.mixture import GaussianMixture
        nc, ns, d = feats.shape
        flat = feats.reshape(-1, d)
        self.mu0, self.sd0 = flat.mean(0), flat.std(0)
        self.sd0[self.sd0 < 1e-12] = 1.0
        z = (feats - self.mu0) / self.sd0
        self.gms = []
        for c in range(nc):
            gm = GaussianMixture(n_components=self.n_components,
                                 covariance_type="full", reg_covar=self.reg,
                                 random_state=self.seed, max_iter=100)
            gm.fit(z[c])
            self.gms.append(gm)
        return self

    def score(self, X, chunk=2048):
        z = (X - self.mu0) / self.sd0
        best = np.full(len(z), -np.inf)
        for gm in self.gms:
            ll = np.concatenate([gm.score_samples(z[s:s + chunk])
                                 for s in range(0, len(z), chunk)])
            best = np.maximum(best, ll)
        return -best          # higher = more OoD


class ChiSquareOoD:
    """Per-cosmology Gaussian goodness-of-fit.

    HOW THE 101 COSMOLOGIES ARE COMBINED is a separate axis from how complex each
    component is (the GMM sweep tested the latter). `soft_T` brackets it in one knob:

        score = -T * logsumexp(-q_c / T)   over the 101 training cosmologies

      T -> 0   the MIN, i.e. profile likelihood at the best-fit cosmology (the
               historical default; an extreme-value statistic over 101 draws, so its
               InD upper tail is inflated exactly where this metric reads)
      T  = 2   the exact BAYESIAN MARGINAL, since q = -2 log N(x|c): the evidence
               under a uniform prior over the training cosmologies. This is the
               statistic Diao's unconditional field-level model computes, and it uses
               HOW MANY cosmologies fit, which the min discards.
    """

    def __init__(self, shrink=0.3, use_logdet=True, ridge=1e-6, eig_floor=0.0,
                 soft_T=0.0):
        self.shrink = shrink
        self.use_logdet = use_logdet
        self.ridge = ridge
        self.soft_T = soft_T
        # eig_floor: clip each covariance's eigenvalues at eig_floor * its largest.
        # Degenerate directions (e.g. the extreme-nu peak bins, which are almost
        # always 0 counts) otherwise give a near-singular inverse and let ONE noisy
        # direction dominate chi^2 -- which lands squarely in the low-FPR tail the
        # metric reads. Diagnosed from a [-108, 120110] score range on 67 features.
        self.eig_floor = eig_floor

    def fit(self, feats, cosmo):
        """feats: (Ncosmo, Nsys, d).  cosmo: (Ncosmo, 2) = (Omega_m, S_8)."""
        nc, ns, d = feats.shape
        self.d = d
        # standardise on the global training distribution (a fixed affine map,
        # so it cannot leak anything test-side)
        flat = feats.reshape(-1, d)
        self.mu0 = flat.mean(0)
        self.sd0 = flat.std(0)
        self.sd0[self.sd0 < 1e-12] = 1.0
        z = (feats - self.mu0) / self.sd0

        self.means = z.mean(1)                       # (nc, d)
        delta = z - self.means[:, None]              # (nc, ns, d)
        covs = np.einsum("cni,cnj->cij", delta, delta) / (ns - 1)
        pooled = covs.mean(0)
        a = self.shrink
        covs = (1 - a) * covs + a * pooled[None]
        covs += self.ridge * np.eye(d)[None]
        if self.eig_floor > 0:
            w, V = np.linalg.eigh(covs)                      # (nc,d), (nc,d,d)
            w = np.maximum(w, self.eig_floor * w[:, -1:])
            covs = np.einsum("cij,cj,ckj->cik", V, w, V)
            self.cond = float((w[:, -1] / w[:, 0]).max())
        else:
            w = np.linalg.eigvalsh(covs)
            self.cond = float((w[:, -1] / np.maximum(w[:, 0], 1e-300)).max())
        self.covs = covs
        self.icovs = np.linalg.inv(covs)
        self.logdets = np.linalg.slogdet(covs)[1]

        self.cosmo = cosmo
        self.tri = Delaunay(cosmo)
        self.mean_interp = LinearNDInterpolator(self.tri, self.means)
        self.icov_interp = LinearNDInterpolator(
            self.tri, self.icovs.reshape(nc, -1))
        self.logdet_interp = LinearNDInterpolator(self.tri, self.logdets[:, None])
        # a coarse start grid for the profile search: the training cosmologies
        self.start_grid = cosmo
        return self

    # ---- internals -------------------------------------------------------
    def _nll_at(self, theta, z):
        """-2 log L for one map at one cosmology; +inf outside the training hull."""
        m = self.mean_interp(theta)
        if m is None or not np.all(np.isfinite(m)):
            return np.inf
        ic = self.icov_interp(theta)
        if not np.all(np.isfinite(ic)):
            return np.inf
        m = m.reshape(self.d)
        ic = ic.reshape(self.d, self.d)
        dv = z - m
        val = float(dv @ ic @ dv)
        if self.use_logdet:
            ld = self.logdet_interp(theta)
            val += float(np.reshape(ld, ()))
        return val

    def _profile_one(self, z):
        # evaluate on every training cosmology, then polish from the best
        dv = z[None] - self.means                       # (nc, d)
        q = np.einsum("ci,cij,cj->c", dv, self.icovs, dv)
        if self.use_logdet:
            q = q + self.logdets
        j = int(np.argmin(q))
        best = q[j]
        res = minimize(lambda t: self._nll_at(t, z), x0=self.start_grid[j],
                       method="Nelder-Mead",
                       options=dict(xatol=1e-4, fatol=1e-4, maxiter=200))
        if np.isfinite(res.fun) and res.fun < best:
            best = float(res.fun)
        return best

    def score(self, X, polish=True):
        """X: (N, d) raw features -> (N,) OoD score, higher = more OoD."""
        z = (X - self.mu0) / self.sd0
        dv = z[:, None, :] - self.means[None]            # (N, nc, d)
        q = np.einsum("nci,cij,ncj->nc", dv, self.icovs, dv)
        if self.use_logdet:
            q = q + self.logdets[None]
        if self.soft_T > 0:
            # -T*logsumexp(-q/T); T=2 is the exact marginal likelihood. No profile
            # polish here: the continuous minimiser is a MIN operation and would
            # silently pull a marginal statistic back toward the profile one.
            a = -q / self.soft_T
            m = a.max(1, keepdims=True)
            return -self.soft_T * (m[:, 0] + np.log(np.exp(a - m).sum(1)))
        out = q.min(1)
        if polish:
            for i in range(len(z)):
                out[i] = min(out[i], self._profile_one(z[i]))
        return out
