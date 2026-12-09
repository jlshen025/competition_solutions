"""e535_steinnet.py OUT -- a STEIN-SPECIALIST score net: is the shipped Stein leg limited by its denoiser?

WHY.  E568 (e533): the SAME architecture/recipe trained with 2x the maps (Phase-1 noiseless added, e415 s2) gives a
27% NARROWER in-distribution Stein null (Z_tot sd .00360 vs .00494) and higher detection on every labelled family, while
the training eps-MSE differs in the 4th digit.  So the Stein gap Z = (||e||^2 - tr J)/P is limited by denoiser
quality in a way the training loss does not show.  The shipped nets train over noise multipliers log-U[1, 3] (msma
reads 3 levels) with no weight averaging; the Stein leg reads ONLY multiplier 1.0 (the data's own noise).
ARMS (env): JP_MULT_HI (1.0 = train exactly at the survey noise; 3.0 = the shipped range) · JP_EMA (EMA decay of
the saved weights; 0 = off) · JP_P1 (add the 256 Phase-1 noiseless realizations) · JP_WIDTH · JP_EPOCHS · JP_SEED.
Architecture = e389_msma.ScoreNet unchanged, so a checkpoint drops into steindeploy/steinband as-is.

SAVES score.pt (EMA weights if JP_EMA>0, else raw) + score_raw.pt IMMEDIATELY after training, before any eval.
QUICK READ (same-family, E383): Stein Z (steindeploy FD path, 1 probe) on the 2424 held-out InD maps (realizations
232..255, noise seed 424242 = the msma/stein null) and 4 labelled arms built on them; zglob = |Z - mu_null|/sd_null.
JP_EVAL_REFS=1 also reads the shipped e395 s0 net and the P1 e415 s2 net on the identical maps (KNOWN ANSWER: their
null sd must reproduce E568's ordering .00494 > .00360 within ~5%).  Nothing here touches the test set.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e309_blindspot as BS  # noqa: E402
import e389_msma as M  # noqa: E402
import steindeploy as SD  # noqa: E402

R = os.path.join(HERE, "results")
P1TRAIN = os.path.join(M.DATA, "phase1", "WIDE12H_bin2_2arcmin_kappa.npy")
REFS = {"e395_s0": os.path.join(R, "e395_msmacap_s0", "score.pt"),
        "e415p1_s2": os.path.join(R, "e415_msmap1_w64_s2", "score.pt")}
ARMS = [("phaseband", 0.35), ("postborn", 0.4), ("clippeak", 0.01), ("nlpos", 0.15)]


def env(k, d):
    return os.environ.get(k, d)


def train(out, dev, t0):
    epochs, width, seed = int(env("JP_EPOCHS", "10")), int(env("JP_WIDTH", "64")), int(env("JP_SEED", "0"))
    mult_hi, ema_d, clip = float(env("JP_MULT_HI", "1.0")), float(env("JP_EMA", "0.999")), float(env("JP_CLIP", "1.0"))
    use_p1, smoke, lr = int(env("JP_P1", "1")), int(env("JP_SMOKE", "0")), float(env("JP_LR", "2e-3"))
    assert mult_hi >= 1.0
    torch.manual_seed(seed)
    mask = np.load(M.MASK).astype(bool)
    ny, nx = mask.shape
    midx = torch.as_tensor(np.flatnonzero(mask.reshape(-1)), device=dev)
    mt = torch.as_tensor(mask, device=dev)[None, None].to(torch.float32)
    kmm = np.load(M.TRAIN, mmap_mode="r")
    ncos, ntr = kmm.shape[0], M.R_TR_HI
    if smoke:
        ncos, ntr = 4, 12
    srcs = [np.asarray(kmm[:ncos, :ntr])]
    pairs = [(0, c, r) for c in range(ncos) for r in range(ntr)]
    if use_p1:
        p1 = np.load(P1TRAIN, mmap_mode="r")
        n1 = 12 if smoke else p1.shape[1]
        srcs.append(np.asarray(p1[:ncos, :n1]))
        pairs += [(1, c, r) for c in range(ncos) for r in range(n1)]
    print(f"[*] train maps {len(pairs)} (p1={use_p1}) mult log-U[1,{mult_hi}] ema={ema_d} width={width} "
          f"epochs={epochs} seed={seed}  {time.time()-t0:.0f}s", flush=True)
    norm = env("JP_NORM", "group")
    model = M.ScoreNet(width=width, norm=norm).to(dev)
    ema = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    batch = 16
    steps = epochs * (len(pairs) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = torch.amp.GradScaler(dev)
    rng = np.random.default_rng(seed)
    log = []
    for ep in range(epochs):
        rng.shuffle(pairs)
        tot = n = nbad = 0
        model.train()
        for bi in range(len(pairs) // batch):
            sel = pairs[bi * batch:(bi + 1) * batch]
            v = np.stack([np.asarray(srcs[s][c, r], dtype=np.float32) for s, c, r in sel])
            x0 = M.to_img(v, midx, (ny, nx), dev) * mt
            mult = torch.exp(torch.rand(batch, device=dev) * np.log(mult_hi)) if mult_hi > 1.0 \
                else torch.ones(batch, device=dev)
            sig = (M.SIGMA * mult)[:, None, None, None]
            eps = torch.randn_like(x0)
            x = (x0 + sig * eps) * mt
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev):
                pred = model(x / sig, torch.log(sig[:, 0, 0, 0]))
                loss = (((pred - eps) * mt) ** 2).sum() / (batch * float(mask.sum()))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema_d > 0:
                with torch.no_grad():
                    for e_, p in zip(ema, model.parameters()):
                        e_.mul_(ema_d).add_(p.detach(), alpha=1.0 - ema_d)
            lv = float(loss.detach())
            if np.isfinite(lv):
                tot += lv * batch
                n += batch
            else:
                nbad += 1
        nsteps = len(pairs) // batch
        log.append({"epoch": ep, "eps_mse": tot / max(n, 1), "nonfinite": nbad})
        print(f"[{ep:2d}] eps-mse {tot/max(n, 1):.5f}  non-finite {nbad}/{nsteps}  {time.time()-t0:.0f}s", flush=True)
        assert n > 0 and nbad <= 0.01 * nsteps, f"diverged at epoch {ep}"
    raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save({"model": raw, "width": width, "norm": norm}, os.path.join(out, "score_raw.pt"))
    if ema_d > 0:
        with torch.no_grad():
            for e_, p in zip(ema, model.parameters()):
                p.copy_(e_)
    torch.save({"model": model.state_dict(), "width": width, "norm": norm}, os.path.join(out, "score.pt"))
    assert all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point())
    print(f"[+] saved score.pt (ema={ema_d > 0}) + score_raw.pt  {time.time()-t0:.0f}s", flush=True)
    return {"epochs": epochs, "width": width, "seed": seed, "mult_hi": mult_hi, "ema": ema_d, "p1": use_p1,
            "n_train_maps": len(pairs), "lr": lr, "norm": norm, "log": log, "smoke": smoke}


def quick_read(nets, dev, t0, smoke):
    mask = np.load(M.MASK).astype(bool)
    mask_t = torch.as_tensor(mask, device=dev)
    kmm = np.load(M.TRAIN, mmap_mode="r")
    ncos = 4 if smoke else kmm.shape[0]
    vec0 = np.ascontiguousarray(kmm[:ncos, BS.R_LO:BS.R_HI]).reshape(-1, kmm.shape[-1]).astype(np.float32)
    noise = (np.random.default_rng(424242).standard_normal(vec0.shape) * M.SIGMA).astype(np.float32)
    pops = {"null": vec0 + noise}
    for kind, amp in ARMS:
        maps, _ = BS.build_arm(vec0, mask_t, kind, amp, noise, seed=7 + int(amp * 1000), dev=dev)
        pops[f"{kind}_{amp:g}"] = np.asarray(maps.cpu().numpy() if torch.is_tensor(maps) else maps, dtype=np.float32)
    out = {}
    for name, ck in nets.items():
        st = SD.SteinStream([ck], mask, dev, nprobe=1)
        Z = {k: st.z_members(v)[0] for k, v in pops.items()}
        mu, sd = float(Z["null"].mean()), float(Z["null"].std())
        zg = {k: np.abs(v - mu) / sd for k, v in Z.items()}
        row = {"null_mean": mu, "null_sd": sd}
        for k in pops:
            if k != "null":
                row[k] = float(BS.tpr_curve(zg[k], zg["null"])["grid_mean"])
                row[k + "_zmean_shift"] = float((Z[k].mean() - mu) / sd)
        out[name] = row
        print(f"[+] {name}: null mu {mu:+.5f} sd {sd:.5f} · " +
              " ".join(f"{k} {row[k]:.3f}" for k in pops if k != "null") + f"  {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    t0 = time.time()
    res = {"train": train(out, dev, t0)}
    json.dump(res, open(os.path.join(out, "e535.json"), "w"), indent=1)
    nets = {"new": os.path.join(out, "score.pt")}
    if res["train"]["ema"] > 0:
        nets["new_raw"] = os.path.join(out, "score_raw.pt")
    if int(env("JP_EVAL_REFS", "0")):
        nets.update(REFS)
    try:
        res["read"] = quick_read(nets, dev, t0, res["train"]["smoke"])
        res["new_null_sd"] = res["read"]["new"]["null_sd"]
    except Exception as e:                                    # the checkpoint is already saved
        import traceback
        traceback.print_exc()
        res["read_error"] = repr(e)
    json.dump(res, open(os.path.join(out, "e535.json"), "w"), indent=1)
    print(f"[+] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
