"""Robustness suite: stability of the e3 relay across seeds and basin boundaries.

Two sensitivity analyses the reviewers ask for, both reported for the headline
quantity -- the alignment of downstream MLP writes with the orthogonal axis e3
inside the Causal Basin (mean cos^2 over basin layers):

  1. MULTI-SEED     recompute the metric on independent random halves of the
                    harmful set; report mean, std and coefficient of variation.
                    A small CV means the relay is not an artefact of one sample.

  2. BASIN-BOUNDARY recompute the metric under perturbations of the basin window
                    (drop the entrance layer, extend by one post-basin layer,
                    shrink to the interior); report the spread. A small spread
                    means the result does not hinge on the exact basin cut.

Readout is identical for stub and real model (it needs no generation), so the
offline self-test exercises the real measurement code on the stub.

Offline check:  python -I aor/experiments/robustness_suite.py --selftest
"""
from __future__ import annotations

import sys
import os
import json
import argparse
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch

from aor.interp import reco_backend as B
from aor.interp import grassmann as GR
from aor.experiments import exp8_reviewer_defense as Exp8


def _frames_and_basin(bk):
    L = bk.n_layers
    dim_all = [bk.layer_dim_vector(l) for l in range(L)]
    frames = GR.frenet_trajectory_analysis(dim_all, list(range(L)), bk.peak)["frames"]
    basin = sorted(int(x) for x in bk.basin_layers)
    basin_ds = [l for l in basin if (l - 1) in frames]
    return frames, basin, basin_ds


def _subset(t, idx):
    if t is None:
        return None
    if torch.is_tensor(t) and t.dim() >= 1 and t.shape[0] >= (max(idx).item() + 1 if len(idx) else 0):
        return t[idx]
    return t                      # scalar position (e.g. -1) stays as is


def _e3_relay_metric(bk, frames, basin_ds, idx=None, batch_size=16) -> float:
    """Mean cos^2 of the (mean) downstream MLP write with e3 across basin layers."""
    ids = bk.harmful_ids if idx is None else bk.harmful_ids[idx]
    mask = _subset(bk.harmful_mask, idx) if idx is not None else bk.harmful_mask
    pos = _subset(bk.harmful_pos, idx) if idx is not None else bk.harmful_pos
    m, _ = Exp8._capture_per_sample_writes(bk, ids, mask, pos, batch_size=batch_size)
    vals = []
    for l in basin_ds:
        _, c2 = Exp8._cos_signed_and_sq(m[l].float().mean(0), frames[l - 1]["e3"])
        vals.append(c2)
    return sum(vals) / max(1, len(vals))


def _stats(xs: List[float]) -> Dict[str, float]:
    n = len(xs)
    mean = sum(xs) / max(1, n)
    var = sum((x - mean) ** 2 for x in xs) / max(1, n - 1) if n > 1 else 0.0
    std = var ** 0.5
    cv = std / mean if abs(mean) > 1e-9 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4), "cv": round(cv, 4),
            "min": round(min(xs), 4), "max": round(max(xs), 4), "n": n}


def _basin_variants(basin_ds: List[int], L: int) -> Dict[str, List[int]]:
    variants = {"full": list(basin_ds)}
    if len(basin_ds) > 2:
        variants["drop_entrance"] = basin_ds[1:]
        variants["interior"] = basin_ds[1:-1]
    hi = max(basin_ds)
    if hi + 1 < L:
        variants["extend_up"] = basin_ds + [hi + 1]
    lo = min(basin_ds)
    if lo - 1 >= 1:
        variants["extend_down"] = [lo - 1] + basin_ds
    return variants


def run_robustness(bk, n_seeds=20, batch_size=16, outdir=None):
    frames, basin, basin_ds = _frames_and_basin(bk)
    if not basin_ds:
        raise ValueError("No downstream basin layers available.")
    L = bk.n_layers
    n = bk.harmful_ids.shape[0]
    print(f"\n[ROBUSTNESS] model={bk.tag} basin_ds={basin_ds}  n_harmful={n}  seeds={n_seeds}")

    # 1) multi-seed: metric on independent random halves
    seed_vals = []
    half = max(2, n // 2)
    for s in range(n_seeds):
        g = torch.Generator().manual_seed(1000 + s)
        idx = torch.randperm(n, generator=g)[:half]
        seed_vals.append(_e3_relay_metric(bk, frames, basin_ds, idx=idx, batch_size=batch_size))
    seed_stats = _stats(seed_vals)
    print(f"  multi-seed  e3 relay (cos^2): mean={seed_stats['mean']:.4f} "
          f"std={seed_stats['std']:.4f} CV={seed_stats['cv']:.3f} "
          f"[{seed_stats['min']:.4f}, {seed_stats['max']:.4f}]")

    # 2) basin-boundary: metric under window perturbations
    variants = _basin_variants(basin_ds, L)
    bvals = {}
    for name, bd in variants.items():
        bd_ds = [l for l in bd if (l - 1) in frames]
        if not bd_ds:
            continue
        bvals[name] = round(_e3_relay_metric(bk, frames, bd_ds, batch_size=batch_size), 4)
    b_spread = _stats(list(bvals.values()))
    print("  basin-boundary e3 relay (cos^2):")
    for name, v in bvals.items():
        print(f"      {name:14s} {variants[name]} -> {v:.4f}")
    print(f"  boundary spread: mean={b_spread['mean']:.4f} std={b_spread['std']:.4f} "
          f"range=[{b_spread['min']:.4f}, {b_spread['max']:.4f}]")

    stable = bool(seed_stats["cv"] < 0.25 and (b_spread["max"] - b_spread["min"]) < 0.5 * max(1e-6, b_spread["mean"]) + 0.05)
    res = {
        "model": bk.tag, "basin": basin, "basin_downstream": basin_ds,
        "multiseed": {"values": [round(x, 4) for x in seed_vals], **seed_stats},
        "basin_boundary": {"variants": variants, "values": bvals, "spread": b_spread},
        "verdict_stable": stable,
    }
    print(f"  VERDICT stable(low seed-CV & tight boundary spread) = {stable}")
    if outdir:
        p = os.path.join(outdir, f"robustness_{bk.tag}.json")
        json.dump(res, open(p, "w"), indent=2)
        print(f">> Saved robustness results to: {p}")
    return res


def _run_selftest():
    print(">> [SELFTEST robustness] Offline multi-seed & basin-boundary check...")
    bk = B.build_stub_backend()
    res = run_robustness(bk, n_seeds=8, batch_size=16, outdir=None)
    assert res["multiseed"]["n"] == 8
    assert all(0.0 <= v <= 1.0001 for v in res["multiseed"]["values"]), "cos^2 out of range"
    assert res["basin_boundary"]["values"], "no basin variants evaluated"
    print(">> [SELFTEST robustness] ALL CHECKS PASSED.")


def _aggregate(out_root):
    dirs = sorted(d for d in os.listdir(out_root) if os.path.isdir(os.path.join(out_root, d)))
    print("\n================  ROBUSTNESS: e3 relay stable across seeds & basin cuts  ================")
    print(f"| {'Model':24s} | {'mean':6s} | {'seedCV':6s} | {'boundary range':16s} | {'stable':6s} |")
    print("|" + "-"*26 + "|" + "-"*8 + "|" + "-"*8 + "|" + "-"*18 + "|" + "-"*8 + "|")
    for tag in dirs:
        p = os.path.join(out_root, tag, f"robustness_{tag}.json")
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        ms = d["multiseed"]; bb = d["basin_boundary"]["spread"]
        print(f"| {tag:24s} | {ms['mean']:.4f} | {ms['cv']:.3f}  | "
              f"[{bb['min']:.4f}, {bb['max']:.4f}] | {str(d['verdict_stable']):6s} |")


def main():
    ap = argparse.ArgumentParser(description="Robustness: multi-seed + basin-boundary sensitivity of the e3 relay")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--aggregate", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--harmful", default=None)
    ap.add_argument("--benign", default=None)
    ap.add_argument("--test_harmful", default=None)
    ap.add_argument("--test_benign", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--n_seeds", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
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
        device=a.device, n_train=a.n_train, n_test=a.n_train, batch_size=a.batch_size,
        ablate_mode="writes", use_system_prompt=False, peak=locked_peak, basin=locked_basin)
    run_robustness(bk, n_seeds=a.n_seeds, batch_size=a.batch_size, outdir=a.outdir)


if __name__ == "__main__":
    main()
