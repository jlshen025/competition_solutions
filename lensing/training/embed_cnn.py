"""Extract CNN embeddings so the learned representation can act as an ensemble stream.

The regression head's validation MSE is NOT the objective -- what matters is whether
the embedding separates OoD in the deep tail. A net that extrapolates poorly across
held-out cosmologies can still carry a useful anomaly representation, so this is
evaluated through the same family battery as every other stream.
"""
import argparse, json, os
import numpy as np
import torch
from bandpass import apply_band, radial_whiten

import features as F
import perturb as P
from train_cnn import Net
import testmaps as TESTMAPS

DATA = os.environ.get("JP_DATA_DIR", "").strip() or os.environ.get("LENSING_DATA_DIR", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "test", "pert"], required=True)
    ap.add_argument("--pert-kind", default="none")
    ap.add_argument("--pert-strength", type=float, default=0.0)
    ap.add_argument("--real-offset", type=int, default=0)
    ap.add_argument("--n-real", type=int, default=0)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--shared-noise", action="store_true",
                    help="see sharednoise.shared_noise (E168)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--band", default="none", choices=["none", "low", "high", "pass"],
                    help="must match the checkpoint's training band")
    ap.add_argument("--band-sigma", type=float, default=8.0,
                    help="must match the checkpoint's training band-sigma")
    ap.add_argument("--band-sigma-lo", type=float, default=0.0,
                    help="must match the checkpoint's training band-sigma-lo")
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="multiplier on the kit survey-noise sigma when building the REFERENCE "
                         "cloud. Test maps arrive with their own noise already in them, so this "
                         "only ever changes the training-side reference — it is a free scalar "
                         "that has never been tuned, and noise dominates signal 2.5:1.")
    ap.add_argument("--layer", default="emb", choices=["emb", "h256", "pool"],
                    help="WHICH representation to extract from the SAME frozen weights. "
                         "The head is trained to compress the pooled body output toward the "
                         "5 physical parameters; anything not needed for those is discarded. "
                         "OoD is by definition a deviation that is NOT a parameter change, so "
                         "the pre-head representation may carry signal the embedding destroys. "
                         "pool = 512-d mean+std pool of the conv body (pre-head); "
                         "h256 = post-GELU 256-d head hidden; emb = the 64-d incumbent.")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    a = ck["args"]
    # nout varies by objective (5 for the label regressor, 1 for contrastive /
    # discriminative checkpoints). The head is unused for embedding, but it must
    # still match for load_state_dict to succeed.
    # head width by objective: explicit "nout" (contrastive/aux checkpoints), else
    # "n_labels" (label-regression checkpoints), else the historical default of 5.
    net = Net(emb=a["emb"], width=a["width"],
              nout=a.get("nout", a.get("n_labels", 5))).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    _wr = ck.get("whiten_ref", None)
    wref = None if _wr is None else torch.as_tensor(_wr, device=dev, dtype=torch.float32)
    if wref is not None:
        print(f"[*] whiten alpha={a.get('whiten_alpha')} ref from checkpoint "
              f"({wref.numel()} bins)", flush=True)
    emb_dim = {"emb": a["emb"], "h256": net.head[0].out_features,
               "pool": net.head[0].in_features}[args.layer]

    mask = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_mask.npy")
    mask_t = torch.as_tensor(mask, device=dev, dtype=torch.float32)
    midx = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)
    ny, nx = mask.shape
    kgrid = None
    if args.split == "pert" and args.pert_kind != "none":
        ky = torch.fft.fftfreq(ny, d=F.PIX_RAD, device=dev).reshape(-1, 1) * 2 * np.pi
        kx = torch.fft.rfftfreq(nx, d=F.PIX_RAD, device=dev).reshape(1, -1) * 2 * np.pi
        kgrid = torch.sqrt(ky**2 + kx**2)

    def to_img(v_np):
        v = torch.as_tensor(np.ascontiguousarray(v_np), device=dev).float()
        img = torch.zeros(v.shape[0], ny * nx, device=dev)
        img[:, midx] = v
        return img.view(-1, ny, nx) * mask_t[None]

    @torch.no_grad()
    def emb(img):
        # same helper, same pipeline position as train_cnn.py -> no train/infer drift
        if wref is not None and float(a.get("whiten_alpha", 0.0)) > 0:
            img = radial_whiten(img, wref, float(a["whiten_alpha"]),
                                int(a.get("whiten_bins", 48))) * mask_t[None]
        if args.band != "none":
            img = apply_band(img, args.band, args.band_sigma,
                             sigma_lo=args.band_sigma_lo) * mask_t[None]
        # CUDA only: on CPU `autocast` means bf16, which moved the embedding by a median 0.27
        # across-map sd and the base's decision band to spearman 0.54 (E439).  CPU runs fp32;
        # the CUDA path (fp16 autocast, the one every reference was built with) is unchanged.
        with torch.amp.autocast(dev, enabled=(dev == "cuda")):
            if args.layer == "emb":
                return net.embed(img[:, None]).float().cpu().numpy()
            # replicate Net.embed's pooling exactly, then stop at the chosen depth
            h = net.body(img[:, None])
            p = torch.cat([h.mean((2, 3)), h.std((2, 3))], 1)
            if args.layer == "pool":
                return p.float().cpu().numpy()
            return net.head[1](net.head[0](p)).float().cpu().numpy()

    if args.split == "test":
        arr = np.load(TESTMAPS.test_maps_path(DATA), mmap_mode="r")
        out = np.zeros((arr.shape[0], emb_dim))
        for s in range(0, arr.shape[0], args.batch):
            sl = slice(s, min(s + args.batch, arr.shape[0]))
            out[sl] = emb(to_img(np.asarray(arr[sl], dtype=np.float32)))
    else:
        arr = np.load(f"{DATA}/WIDE12H_bin2_2arcmin_kappa_newrealization.npy",
                      mmap_mode="r")
        nc, ns, _ = arr.shape
        lo = args.real_offset
        hi = min(lo + args.n_real, ns) if args.n_real else ns
        nr = hi - lo
        out = np.zeros((nc, nr, emb_dim))
        for i in range(nc):
            block = np.asarray(arr[i, lo:hi], dtype=np.float32)
            for s in range(0, nr, args.batch):
                sl = slice(s, min(s + args.batch, nr))
                img = to_img(block[sl])
                g = torch.Generator(device=dev)
                g.manual_seed(args.noise_seed * 7919 + i * 131 + s)
                if args.split == "pert" and args.pert_kind != "none":
                    img = P.apply_perturbation(img.double(), args.pert_kind,
                                               args.pert_strength, kgrid.double(),
                                               mask_t.double(), g).float()
                    img = img * mask_t[None]
                if getattr(args, "shared_noise", False):
                    from sharednoise import shared_noise
                    noise = (shared_noise(img.shape[-2], img.shape[-1], i,
                                          range(sl.start, sl.stop), args.noise_seed,
                                          dev, img.dtype)
                             * F.NOISE_SIGMA * args.noise_scale)
                else:
                    noise = (torch.randn(img.shape, generator=g, device=dev)
                             * F.NOISE_SIGMA * args.noise_scale)
                out[i, sl] = emb((img + noise) * mask_t[None])
            if i % 25 == 0:
                print(f"    cosmo {i}/{nc}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, out)
    json.dump({"names": [f"cnn{i}" for i in range(emb_dim)],
               "shape": list(out.shape), "split": args.split,
               "kind": args.pert_kind, "strength": args.pert_strength,
               "ckpt": args.ckpt, "band": args.band, "band_sigma": args.band_sigma,
               "band_sigma_lo": args.band_sigma_lo,
               "noise_scale": args.noise_scale},
              open(os.path.splitext(args.out)[0] + "_meta.json", "w"), indent=2)
    print(f"[+] wrote {args.out} {out.shape}", flush=True)


if __name__ == "__main__":
    import detmode                                                   # noqa: E402
    detmode.enable()     # bit-exact re-runs (terms: a re-run must not differ; E505/E506)
    main()
