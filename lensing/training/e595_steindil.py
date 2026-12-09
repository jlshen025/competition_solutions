"""e595_steindil.py OUT -- the DILATION Stein witness of the shipped spe20 score net, screened as an add-on to the
shipped L050 readout (10-02; source: blinded consult C34, deepseek-v4-pro "map x residual cross-spectrum", re-derived).

IDENTITY.  u = x / sigma at the data's own noise (unit-variance noise in u), eps_hat(u) predicts that noise, so the score
is s(u) = -E[n | u] ~ -eps_hat(u).  Stein's identity E[s.g + div g] = 0 with the LINEAR witness g(u) = M P u (M the
survey mask, P any fixed projector) gives  E[u . M P eps_hat] = tr(M P M):  globally E[u.eps_hat] = P_pix; per Fourier
annulus b  E[sum_{k in b} Re(conj(U_k) E_k) / N] = P_pix n_b / N; per mask-edge-distance bin e  E[sum_{i in e} u_i
eps_i] = |e|.  The shipped leg uses the OTHER witness g = s (||eps||^2 - tr J).  This one needs NO Jacobian probe: one
forward pass per map, deterministic, ~1/13 of the Stein leg's cost.
FEATURES per map (cols): W_tot = u.eps/P_pix · W_b (6 bands, steinband's KEDGES/Parseval) · W_e (5 edge bins,
steinedge's EDGES) · N_tot = ||eps||^2/P_pix (shared with Z, for the correlation read).
POPULATIONS (e539's exactly): ref = training realizations 0..159 per cosmology (noise seed 1000+c) · null = held-out
realizations R_LO..R_HI (noise seed 424242) · org = 4000 organizer-noised Phase-1 maps · test = the 10k public maps.
AGG: streams zwg = |W_tot - mu|/sd, zwb = Maha(W_b), zwe = Maha(W_e), zwj = Maha(W_b, W_e) (mean/cov from ref);
w = op_spread(base null)/op_spread(stream null) (e539's rule).  Fused add-on arms on the shipped L050 mix m (e587's
raw_mix of the spe20 pair): m' = m + a w_s z_s, dose re-normalised to the shipped band mix's null op-spread (e587's
rule: the per-ARM dose budget, E405), arm = (945632 - 0.85 band mix) + 0.85 c' m'.  Gauges: org q99.9 / test>q999 of
c'm' at its null q99.9, top-K swaps vs the L050 deliverable output, rho of W_tot vs Z_tot on the null.
KNOWN ANSWERS (asserted): a = 0 reproduces e587's spe20 L050 arm exactly (the no-op control runs the add-on code);
repeat of a 16-map chunk == 0.0; the Parseval/bin sums of W equal W_tot (< 1e-9 rel); N_tot equals ||eps||^2/P from
the band-pass code's own forward (e551 Z col0 minus its divergence is not stored, so N_tot is checked by recompute).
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
import steinband as SB  # noqa: E402
import steindeploy as SD  # noqa: E402
import steinedge as SE  # noqa: E402

R = os.path.join(HERE, "results")
CKPT = os.environ.get("JP_CKPT", os.path.join(R, "e535_spec_p1_e20_s0", "score_raw.pt"))
CKPTS = [c for c in os.environ.get("JP_CKPTS", CKPT).split(",") if c]   # 10-02: >1 = member-mean W features
EPAIR = os.environ.get("JP_EPAIR", ":".join(E7.SPE20))         # the L050 mix the add-on rides on (e587 pair)
MODE = os.environ.get("JP_MODE", "feats")
FEATRUN = os.environ.get("JP_FEATRUN", "")
NTR = 160
CH = 32
MULT = 0.85
AS = [float(a) for a in os.environ.get("JP_AS", "0,0.125,0.25,0.5").split(",")]
NCOL = 1 + SB.NB + SE.NE + 1


class DilStream(SD.SteinStream):
    def __init__(self, ckpts, mask, dev):
        super().__init__(ckpts, mask, dev, nprobe=1, delta=1e-2)
        self.bidx = torch.as_tensor(SB.band_index(*self.shape), device=self.dev)
        self.N = float(self.shape[0] * self.shape[1])
        eidx, _ = SE.edge_index(np.asarray(mask).astype(bool), SE.EDGES)
        self.eidx = torch.as_tensor(eidx, device=self.dev)

    def _esum(self, q):
        b = q.shape[0]
        out = torch.zeros(b, SE.NE, device=q.device, dtype=q.dtype)
        out.scatter_add_(1, self.eidx[None].expand(b, -1), q.reshape(b, -1))
        return out

    def feats(self, vecs):
        with SD._fp32():
            return self._feats(vecs)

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
                ud = u.double()[:, 0]
                w_tot = (ud * e).sum((1, 2)) / self.P
                U, E = torch.fft.fft2(ud), torch.fft.fft2(e)
                w_b = SB._bandsum((U.conj() * E).real, self.bidx) / self.N / self.P
                w_e = self._esum(ud * e) / self.P
                n_tot = (e ** 2).sum((1, 2)) / self.P
                acc += torch.cat([w_tot[:, None], w_b, w_e, n_tot[:, None]], 1).cpu().numpy()
            out[i:i + SD.BATCH] = acc / len(self.models)
        return out[:n]


def maha_fit(X, ridge=1e-9):
    m = X.mean(0)
    C = np.cov(X, rowvar=False)
    C = C + ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return m, np.linalg.cholesky(np.linalg.inv(C))


def mode_feats(out):
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    mask = np.load(A.MASK).astype(bool)
    st = DilStream(CKPTS, mask, dev)
    kmm = np.load(A.TRAIN, mmap_mode="r")
    ncos = kmm.shape[0]
    khold = np.asarray(kmm[:ncos, BS.R_LO:BS.R_HI], dtype=np.float32)
    null = khold.reshape(-1, khold.shape[-1])
    del khold
    null = null + (np.random.default_rng(424242).standard_normal(null.shape) * A.SIGMA).astype(np.float32)
    ka = {}
    f1, f2 = st.feats(null[:16]), st.feats(null[:16])
    ka["repeat"] = float(np.max(np.abs(f1 - f2)))
    ka["parseval_rel"] = float(np.max(np.abs(f1[:, 1:1 + SB.NB].sum(1) - f1[:, 0])) / np.max(np.abs(f1[:, 0])))
    ka["edgesum_rel"] = float(np.max(np.abs(f1[:, 1 + SB.NB:1 + SB.NB + SE.NE].sum(1) - f1[:, 0]))
                              / np.max(np.abs(f1[:, 0])))
    # N_tot by an independent path: steinband's own forward (eps norm) on the same maps
    sb = SB.SteinBandStream(CKPTS, mask, dev, nprobe=1, delta=1e-2)
    with SD._fp32(), torch.no_grad():
        x = M.to_img(null[:SD.BATCH], sb.midx, sb.shape, sb.dev) * sb.mt
        u = x / M.SIGMA
        ls = torch.full((u.shape[0],), float(np.log(M.SIGMA)), device=sb.dev)
        nref = 0.0
        for mdl in sb.models:
            e = mdl(u, ls) * sb.mt
            nref = nref + ((e.double() ** 2).sum((1, 2, 3)) / sb.P).cpu().numpy()
        nref = nref / len(sb.models)
    ka["ntot_vs_steinband_rel"] = float(np.max(np.abs(f1[:SD.BATCH, -1] - nref)) / np.max(np.abs(nref)))
    print(f"[ka] {ka}", flush=True)
    assert ka["repeat"] == 0.0 and ka["parseval_rel"] < 1e-9 and ka["edgesum_rel"] < 1e-9, ka
    assert ka["ntot_vs_steinband_rel"] < 1e-12, ka
    tt = time.time()
    F = {"null": np.concatenate([st.feats(null[i:i + 800]) for i in range(0, len(null), 800)])}
    ka["sec_per_map"] = round((time.time() - tt) / len(null), 5)
    ref = []
    for c in range(ncos):
        X = np.asarray(kmm[c, 0:NTR], dtype=np.float32)
        X = X + np.random.default_rng(1000 + c).standard_normal(X.shape).astype(np.float32) * A.SIGMA
        ref.append(st.feats(X))
    F["ref"] = np.concatenate(ref)
    org = np.load(R9.P1_NOISY, mmap_mode="r")
    F["org"] = np.concatenate([st.feats(np.asarray(org[i:i + 800], dtype=np.float32)) for i in range(0, 4000, 800)])
    tst = np.load(A.TEST, mmap_mode="r")
    F["test"] = np.concatenate([st.feats(np.asarray(tst[i:i + 800], dtype=np.float32)) for i in range(0, 10000, 800)])
    for k, v in F.items():
        assert np.isfinite(v).all(), k
        np.save(os.path.join(out, f"fdil_{k}.npy"), v)
    ka["seconds"] = round(time.time() - t0, 1)
    json.dump({"ka": ka, "ckpt": CKPT, "ckpts": CKPTS, "cols": ["W_tot"] + [f"W_b{j}" for j in range(SB.NB)]
               + [f"W_e{j}" for j in range(SE.NE)] + ["N_tot"]}, open(os.path.join(out, "e595_feats.json"), "w"),
              indent=1)
    print(f"[+] feats done {ka}", flush=True)


def mode_agg(out):
    t0 = time.time()
    fr = os.path.join(R, FEATRUN) if FEATRUN else out
    F = {k: np.load(os.path.join(fr, f"fdil_{k}.npy")).astype(np.float64) for k in ("ref", "null", "org", "test")}
    bn = np.load(A.BASE_NULL).astype(np.float64)
    nb, ne = SB.NB, SE.NE
    blocks = {"zwb": slice(1, 1 + nb), "zwe": slice(1 + nb, 1 + nb + ne), "zwj": slice(1, 1 + nb + ne)}
    mu, sd = float(F["ref"][:, 0].mean()), float(F["ref"][:, 0].std())
    Z = {"zwg": {k: np.abs(v[:, 0] - mu) / sd for k, v in F.items()}}
    for name, sl in blocks.items():
        m, L = maha_fit(F["ref"][:, sl])
        Z[name] = {k: np.sqrt((((v[:, sl] - m) @ L) ** 2).sum(1)) for k, v in F.items()}
    res = {"featrun": fr, "streams": {}, "arms": {}, "ka": {}}
    for name, z in Z.items():
        thr = float(np.quantile(z["null"], 0.999))
        res["streams"][name] = {"w": float(R9.op_spread(bn) / R9.op_spread(z["null"])),
                                "org_q999": float((z["org"] > thr).mean()), "test_q999": float((z["test"] > thr).mean()),
                                "ref_q999": float((z["ref"] > np.quantile(z["null"], 0.999)).mean())}
    # correlation with the shipped Stein features on the SAME null maps (e551 fband, same population and order)
    eagg, netagg = EPAIR.split(":")
    fbn = np.load(os.path.join(R, netagg, "fband_null.npy")).astype(np.float64)
    if fbn.shape[0] == F["null"].shape[0]:
        res["rho_null_Wtot_vs_Ztot"] = float(R9.spear(F["null"][:, 0], fbn[:, 0]))
        res["rho_null_Ntot_vs_Ztot"] = float(R9.spear(F["null"][:, -1], fbn[:, 0]))
    held = R9.zvec(os.path.join(R, "e517_pkgfull_spe20_s0", "pkgstein.zip"))
    l050 = R9.zvec(os.path.join(R, "e517_pkgfull_edgeL050_s0", "pkgstein.zip"))
    orig = {t: np.load(os.path.join(R, E7.SPE20[1], f"dep_mix_{t}.npy")).astype(np.float64) for t in ("null", "org", "test")}
    base = held - MULT * orig["test"]
    osp = R9.op_spread(orig["null"])
    m, _ = E7.raw_mix(eagg, netagg)
    for name in Z:
        w = res["streams"][name]["w"]
        for a in AS:
            mm = {t: m[t] + a * w * Z[name][t] for t in ("null", "org", "test")}
            c = osp / R9.op_spread(mm["null"])
            s = {t: c * v for t, v in mm.items()}
            arm = base + MULT * s["test"]
            tag = f"{name}_a{int(round(a * 1000)):04d}"
            if a == 0.0:
                ref = np.load(os.path.join(R, "e587_seedL050_ens2_s0", "L050_spe20.npy")).astype(np.float64)
                res["ka"][f"noop_{name}_vs_e587_rel"] = float(np.max(np.abs(arm - ref)) / np.max(np.abs(ref)))
                assert res["ka"][f"noop_{name}_vs_e587_rel"] < 1e-12, res["ka"]
                continue
            thr = float(np.quantile(s["null"], 0.999))
            res["arms"][tag] = {"c": c, "org_q999": float((s["org"] > thr).mean()),
                                "test_q999": float((s["test"] > thr).mean()),
                                "swaps_vs_L050": E7.swaps(arm, l050), "rho_vs_L050": R9.spear(arm, l050)}
            np.save(os.path.join(out, f"arm_{tag}.npy"), arm)
            g = res["arms"][tag]
            print(f"[arm] {tag:12s} c {c:.4f} org {g['org_q999']:.4f} test {g['test_q999']:.4f} "
                  f"sw3048 {g['swaps_vs_L050']['3048']}", flush=True)
    # 10-02 REPLACEMENT arms: the probe-free W readout INSTEAD of the 13-pass Stein mix (frugality), same dose rule
    ws = {n: res["streams"][n]["w"] for n in Z}
    repl = {"rWL050": {t: .25 * ws["zwg"] * Z["zwg"][t] + .5 * ws["zwb"] * Z["zwb"][t] + .25 * ws["zwe"] * Z["zwe"][t]
                       for t in ("null", "org", "test")},
            "rWj": {t: ws["zwj"] * Z["zwj"][t] for t in ("null", "org", "test")},
            "rWbe": {t: .5 * ws["zwb"] * Z["zwb"][t] + .5 * ws["zwe"] * Z["zwe"][t] for t in ("null", "org", "test")}}
    for tag, mm in repl.items():
        c = osp / R9.op_spread(mm["null"])
        s = {t: c * v for t, v in mm.items()}
        arm = base + MULT * s["test"]
        thr = float(np.quantile(s["null"], 0.999))
        res["arms"][tag] = {"c": c, "org_q999": float((s["org"] > thr).mean()), "test_q999": float((s["test"] > thr).mean()),
                            "swaps_vs_L050": E7.swaps(arm, l050), "rho_vs_L050": R9.spear(arm, l050),
                            "swaps_vs_945632": E7.swaps(arm, held)}
        np.save(os.path.join(out, f"arm_{tag}.npy"), arm)
        g = res["arms"][tag]
        print(f"[repl] {tag:12s} c {c:.4f} org {g['org_q999']:.4f} test {g['test_q999']:.4f} "
              f"sw3048 vs L050 {g['swaps_vs_L050']['3048']} vs 945632 {g['swaps_vs_945632']['3048']}", flush=True)
    for name, g in res["streams"].items():
        print(f"[stream] {name}: {g}", flush=True)
    print(f"[rho] Wtot~Ztot {res.get('rho_null_Wtot_vs_Ztot')} Ntot~Ztot {res.get('rho_null_Ntot_vs_Ztot')}", flush=True)
    res["ka_ok"] = 1.0
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "e595.json"), "w"), indent=1)
    try:
        rel = os.path.basename(out.rstrip("/"))
        r = subprocess.run([sys.executable, os.path.join(HERE, "package_any.py"), out, R]
                           + [f"arm_{t}={rel}/arm_{t}.npy" for t in res["arms"]], capture_output=True, text=True)
        sys.stdout.write(r.stdout[-800:])
        print(f"[*] package_any rc={r.returncode}", flush=True)
    except Exception as e:
        print(f"[!] package_any raised {e!r}", flush=True)
    print("[+] done", flush=True)


def mode_lab(out):
    """W features of e572's labelled arm maps (all 8 shards, same rows as e577's fb/fe) -> OUT/fdil_lab_<k>.npy."""
    import e572_labelled as LB
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    st = DilStream(CKPTS, np.load(A.MASK).astype(bool), dev)
    t0 = time.time()
    for k in range(8):
        maps = np.load(os.path.join(LB.ARMDIR, f"shard_{k}.npy"), mmap_mode="r")
        f = np.concatenate([st.feats(np.asarray(maps[i:i + 800], dtype=np.float32)) for i in range(0, maps.shape[0], 800)])
        assert f.shape[0] == maps.shape[0] and np.isfinite(f).all(), k
        np.save(os.path.join(out, f"fdil_lab_{k}.npy"), f)
        print(f"[+] lab shard {k}: n={f.shape[0]} {time.time() - t0:.0f}s", flush=True)
    print("[+] done", flush=True)


if __name__ == "__main__":
    o = sys.argv[1]
    os.makedirs(o, exist_ok=True)
    {"feats": mode_feats, "agg": mode_agg, "lab": mode_lab}[MODE](o)
