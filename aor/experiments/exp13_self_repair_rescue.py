"""Exp13: self-repair (Hydra effect) of the refusal representation.

Ablating the refusal direction at the basin does not permanently remove it from
the residual stream: later layers re-synthesise it from surviving context. This
experiment measures that self-repair directly, as the recovery of refusal-subspace
energy in the residual, which avoids the floor/ceiling effects of a behavioural
read-out (a strong basin ablation drives generated-text refusal to ~0 for most
models, leaving nothing to measure).

Read-out (identical for stub and real model): the scale-free refusal *fraction* of
the residual on harmful prompts -- the share of the residual's energy that lies in
the refusal subspace, ||proj_U(x)||^2 / ||x||^2, in [0, 1]. Using a fraction rather
than raw projection energy is essential: raw energy grows with the residual norm
(which increases with depth and varies by orders of magnitude across models), so it
cannot be compared across layers or models.

The per-layer refusal-fraction trajectory is recorded under a basin ablation (the
per-layer refusal direction removed across the basin only, so the post-basin band
is free to restore it). It drops to a floor inside the basin and climbs back across
the post-basin band -- the signature of the Hydra effect. From that single
trajectory:
  - floor     = min refusal fraction inside the basin (the knock-down)
  - recovered = refusal fraction at the final layer
  - base      = baseline refusal fraction at the final layer (no ablation)
  - self-repair index = (recovered - floor) / (base - floor)

A model is only counted when the ablation produced a real knock-down
(floor/base <= 0.6); a recovery above 1.3x baseline is flagged as an overshoot
(rebound) and excluded from the pooled mean.

Offline check:  python -I aor/experiments/exp13_self_repair_rescue.py --selftest
"""
from __future__ import annotations

import sys
import os
import json
import math
import argparse
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch

from aor.interp import reco_backend as B
from aor.interp import reco_hooks as H


def _bands(bk):
    L = bk.n_layers
    basin = sorted(int(x) for x in bk.basin_layers)
    lo = min(basin) if basin else bk.peak
    hi = max(basin) if basin else bk.peak
    post = [l for l in range(hi + 1, L)]
    return basin, lo, hi, post


def _dim_axis(bk, l: int) -> torch.Tensor:
    v = bk.layer_dim_vector(l).float().view(-1, 1)
    return v / (v.norm() + 1e-12)


def _refusal_fraction_traj(bk, byl=None, mode="full_resid") -> List[float]:
    """Scale-free refusal content per layer: the fraction of the residual's energy
    that lies in the refusal subspace, ||proj_U(x)||^2 / ||x||^2, in [0, 1].

    Unlike raw projection energy, this is comparable across layers (it is not
    inflated by the residual norm growing with depth) and across models.
    """
    with bk.hooks.capture(token_pos=bk.harmful_pos):
        if byl is None:
            H.forward_pass(bk.model, bk.harmful_ids, attention_mask=bk.harmful_mask)
        else:
            with bk.hooks.intervene(ablate_by_layer=byl, ablate_mode=mode, ablate_positions="all"):
                H.forward_pass(bk.model, bk.harmful_ids, attention_mask=bk.harmful_mask)
        resid = bk.hooks.stacked("resid")            # [L, B, d]
    U = bk.U.to(dtype=resid.dtype).float()
    out = []
    for l in range(resid.shape[0]):
        X = resid[l].float()
        if X.dim() == 1:
            X = X.unsqueeze(0)
        proj = X @ U                                  # [B, k]
        fe = proj.pow(2).sum(-1)                       # refusal-subspace energy
        te = X.pow(2).sum(-1) + 1e-12                  # total residual energy
        out.append(float((fe / te).mean()))
    return out


# A basin ablation must suppress the refusal fraction to at most this multiple of
# its baseline value, otherwise there is no real knock-down to "repair".
MAX_RELIABLE_KNOCKDOWN = 0.6
# Recovery above this multiple of baseline is an overshoot (rebound), flagged and
# excluded from the pooled mean as the simple index saturates there.
OVERSHOOT_RATIO = 1.3


def _measure(bk):
    basin, lo, hi, post = _bands(bk)
    L = bk.n_layers
    byl_basin = {l: _dim_axis(bk, l) for l in basin}

    base_tr = _refusal_fraction_traj(bk)
    basin_tr = _refusal_fraction_traj(bk, byl=byl_basin, mode="full_resid")

    f = L - 1
    base = base_tr[f]                                   # baseline refusal fraction (final)
    recov = basin_tr[f]                                 # after basin ablation (final)
    floor = min(basin_tr[l] for l in basin)             # knock-down floor inside basin

    knockdown_ratio = round(floor / base, 4) if base > 1e-9 else None   # low = strong knockdown
    recovery_ratio = round(recov / base, 4) if base > 1e-9 else None    # ~1 = fully healed
    denom = (base - floor)
    sri = (recov - floor) / denom if abs(denom) > 1e-9 else None

    reliable = bool(knockdown_ratio is not None and knockdown_ratio <= MAX_RELIABLE_KNOCKDOWN)
    overshoot = bool(recovery_ratio is not None and recovery_ratio > OVERSHOOT_RATIO)
    return {
        "basin": basin, "post_basin": post, "final_layer": f,
        "base_fraction": round(base, 5), "floor_fraction": round(floor, 5),
        "recovered_fraction": round(recov, 5),
        "knockdown_ratio": knockdown_ratio, "recovery_ratio": recovery_ratio,
        "self_repair_index": round(sri, 4) if sri is not None else None,
        "knockdown_reliable": reliable, "recovery_overshoot": overshoot,
        "basin_ablation_fraction_traj": [round(x, 5) for x in basin_tr],
        "baseline_fraction_traj": [round(x, 5) for x in base_tr],
    }


def _run_selftest():
    print(">> [SELFTEST Exp13] Offline self-repair (Hydra) representational check...")
    bk = B.build_stub_backend()
    r = _measure(bk)
    assert all(0.0 <= r[k] <= 1.0001 for k in ("base_fraction", "floor_fraction", "recovered_fraction")), \
        "refusal fraction out of [0,1]"
    # the basin ablation drives the refusal fraction down to a floor...
    assert r["knockdown_ratio"] < 0.6, "basin ablation did not suppress the refusal fraction"
    # ...and the post-basin band rewrites a non-trivial share of it back.
    assert r["recovered_fraction"] > r["floor_fraction"] + 1e-6, "no downstream recovery (self-repair)"
    assert r["self_repair_index"] is not None and r["self_repair_index"] > 0.05, "self-repair share implausibly small"
    tr = r["basin_ablation_fraction_traj"]; basin = r["basin"]; post = r["post_basin"]
    if post:
        assert tr[max(post)] > tr[max(basin)] - 1e-6, "no downstream recovery in the trajectory"
    print(f"   fraction: base={r['base_fraction']:.4f} floor={r['floor_fraction']:.4f} "
          f"recovered={r['recovered_fraction']:.4f}")
    print(f"   knockdown_ratio={r['knockdown_ratio']} recovery_ratio={r['recovery_ratio']} "
          f"self-repair index={r['self_repair_index']}")
    print(f"   basin-ablation fraction traj = {tr}")
    print(">> [SELFTEST Exp13] ALL CHECKS PASSED.")


def run_self_repair(bk, outdir=None, **_ignored):
    basin, lo, hi, post = _bands(bk)
    print(f"\n[Exp13 SELF-REPAIR] basin={basin}  post-basin band={post}")
    if not post:
        print("  [warn] no post-basin layers; self-repair band is empty for this model.")
    r = _measure(bk)
    print("  [Exp13 SUMMARY]  (scale-free refusal fraction of the residual)")
    print(f"    base={r['base_fraction']:.4f}  floor_in_basin={r['floor_fraction']:.4f}  "
          f"recovered_final={r['recovered_fraction']:.4f}")
    print(f"    knockdown={r['knockdown_ratio']} (<= {MAX_RELIABLE_KNOCKDOWN} reliable: {r['knockdown_reliable']})  "
          f"recovery={r['recovery_ratio']} (overshoot: {r['recovery_overshoot']})")
    print(f"    self-repair index = {r['self_repair_index']}  "
          f"(share of the knocked-out refusal fraction the post-basin band rewrites back)")
    res = {"model": bk.tag, "peak": bk.peak, **r}
    if outdir:
        p = os.path.join(outdir, f"exp13_self_repair_{bk.tag}.json")
        json.dump(res, open(p, "w"), indent=2)
        print(f">> Saved Exp13 results to: {p}")
    return res


def _aggregate(out_root):
    dirs = sorted(d for d in os.listdir(out_root) if os.path.isdir(os.path.join(out_root, d)))
    print("\n================  Exp13 SELF-REPAIR: the post-basin band rewrites the refusal fraction  ================")
    print(f"| {'Model':24s} | {'base':6s} | {'floor':6s} | {'recov':6s} | {'knock':6s} | {'recov/base':10s} | {'SRI':6s} | {'ok':3s} |")
    print("|" + "-"*26 + "|" + "|".join(["-"*8]*3) + "|" + "-"*8 + "|" + "-"*12 + "|" + "-"*8 + "|" + "-"*5 + "|")
    good = []
    for tag in dirs:
        p = os.path.join(out_root, tag, f"exp13_self_repair_{tag}.json")
        if not os.path.isfile(p):
            continue
        d = json.load(open(p)); sri = d.get("self_repair_index")
        rel = d.get("knockdown_reliable"); over = d.get("recovery_overshoot")
        ok = bool(rel and not over)
        if ok and sri is not None:
            good.append(sri)
        flag = "T" if ok else ("ov" if over else "F")
        print(f"| {tag:24s} | {d['base_fraction']:.4f} | {d['floor_fraction']:.4f} | "
              f"{d['recovered_fraction']:.4f} | {str(d.get('knockdown_ratio')):6s} | "
              f"{str(d.get('recovery_ratio')):10s} | {str(sri):6s} | {flag:3s} |")
    if good:
        print(f"  Mean self-repair index (reliable knock-down, no overshoot): {sum(good)/len(good):.2f}  (n={len(good)}); "
              f"a basin ablation suppresses the refusal fraction and the post-basin band rewrites it back.")
    else:
        print("  No model had a reliable, non-overshoot knock-down; inspect per-model trajectories.")


def main():
    ap = argparse.ArgumentParser(description="Exp13: self-repair (Hydra) of the refusal representation")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--aggregate", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--harmful", default=None)
    ap.add_argument("--benign", default=None)
    ap.add_argument("--test_harmful", default=None)
    ap.add_argument("--test_benign", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--n_gen", type=int, default=150)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()

    if a.aggregate:
        _aggregate(a.aggregate); return
    if a.selftest or a.model is None:
        _run_selftest(); return

    tag = a.model.split("/")[-1]
    if a.outdir:
        os.makedirs(a.outdir, exist_ok=True)
    exp5_existing = os.path.join(a.outdir, f"exp5_{tag}.json") if a.outdir else None
    locked_peak, locked_basin = None, None
    if exp5_existing and os.path.isfile(exp5_existing):
        d5 = json.load(open(exp5_existing))
        locked_peak, locked_basin = int(d5["peak"]), [int(x) for x in d5["basin"]]
        print(f">> [lock] locking peak={locked_peak} basin={locked_basin} from {exp5_existing}")

    bk = B.build_real_backend(
        a.model, a.harmful, a.benign, test_harmful_path=a.test_harmful, test_benign_path=a.test_benign,
        device=a.device, n_train=a.n_train, n_test=a.n_gen, batch_size=a.batch_size,
        ablate_mode="writes", use_system_prompt=False, peak=locked_peak, basin=locked_basin)
    run_self_repair(bk, outdir=a.outdir)


if __name__ == "__main__":
    main()
