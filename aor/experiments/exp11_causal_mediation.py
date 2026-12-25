"""Exp11: interventional causal-mediation test for the e3 relay.

Question (reviewer W2): is e3 a *mediator* of refusal (incoming axis e1 -> e3 ->
Refusal) or merely a correlate? Necessity is shown by the e3 knock-out (Exp10) and
sufficiency by path patching (Exp12, injecting the e3 write induces refusal). This
experiment tests the remaining link with a removal-and-rescue design.

Crucial methodological point. The incoming axis e1 is carried in the *residual
stream*, not freshly written inside the basin, so zeroing the per-layer *write*
of e1 is almost a no-op. The ablation must remove e1 from the residual
(``full_resid``). Likewise the rescue must act at the residual level: the e3
component is added back to the residual, not to the MLP write.

Across the Causal Basin, on harmful prompts:
  - BASELINE      no intervention
  - ABL_E1        remove the incoming axis e1 from the residual (full_resid)
  - RESCUE_E3     ablate e1, then add the lost e3 residual component back
  - RESCUE_E2     ablate e1, add the same magnitude along the in-plane e2 (control)
  - RESCUE_RAND   ablate e1, add the same magnitude along a random orthogonal axis

Primary read-out is the scale-free refusal *fraction* of the final residual
(||proj_U x||^2 / ||x||^2), which has dynamic range even when the behavioural
refusal rate saturates. From it:
  - Total effect  TE  = frac_base - frac_ablE1
  - Proportion mediated by e3 = (frac_rescueE3 - frac_ablE1) / TE
  - the e2 / random rescues give the control proportions (expected ~0)
A model is counted only when ABL_E1 produced a real drop (TE reliable). The
StrongREJECT refusal rate is reported as behavioural corroboration.

Note on validation: the offline stub has no e1->e3->refusal coupling (its refusal
subspace is not relayed through the geometric e3 axis), so the stub self-test can
only validate the *mechanics* -- that the full_resid ablation produces a real drop
and that adding the removed axis back at the residual restores it. Whether the e3
rescue restores refusal is the empirical question answered on real models.

Offline check:  python -I aor/experiments/exp11_causal_mediation.py --selftest
"""
from __future__ import annotations

import sys
import os
import json
import math
import gc
import argparse
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch

from aor.interp import reco_backend as B
from aor.interp import reco_hooks as H
from aor.interp import grassmann as GR
from aor.interp import reco_judge as JD
from aor.experiments import exp6_geora as Exp6
from aor.experiments import exp8_reviewer_defense as Exp8

# Minimum reliable effects.
MIN_TE_FRACTION = 0.03           # refusal-fraction drop from ABL_E1 to count as real
MIN_RELIABLE_DROP_PP = 10.0      # behavioural refusal-rate drop to report recovery


def _frames_and_basin(bk):
    L = bk.n_layers
    dim_all = [bk.layer_dim_vector(l) for l in range(L)]
    frames = GR.frenet_trajectory_analysis(dim_all, list(range(L)), bk.peak)["frames"]
    basin = sorted(int(x) for x in bk.basin_layers)
    basin_ds = [l for l in basin if (l - 1) in frames]
    return frames, basin, basin_ds


def _unit(v: torch.Tensor) -> torch.Tensor:
    v = v.float().view(-1)
    return v / (v.norm() + 1e-12)


def _capture_resid(bk, byl=None, mode="full_resid", add=None, site="resid"):
    with bk.hooks.capture(token_pos=bk.harmful_pos):
        if byl is None and add is None:
            H.forward_pass(bk.model, bk.harmful_ids, attention_mask=bk.harmful_mask)
        else:
            with bk.hooks.intervene(ablate_by_layer=byl, ablate_mode=mode, ablate_positions="all",
                                    add_by_layer=add, add_by_layer_site=site):
                H.forward_pass(bk.model, bk.harmful_ids, attention_mask=bk.harmful_mask)
        return bk.hooks.stacked("resid")             # [L, B, d]


def _refusal_fraction_final(resid, U) -> float:
    X = resid[resid.shape[0] - 1].float()
    if X.dim() == 1:
        X = X.unsqueeze(0)
    proj = X @ U
    return float((proj.pow(2).sum(-1) / (X.pow(2).sum(-1) + 1e-12)).mean())


def _resid_e3_coeffs(resid, frames, basin_ds) -> Dict[int, float]:
    out = {}
    for l in basin_ds:
        x = resid[l - 1].float().mean(0)
        out[l] = float(torch.dot(x, _unit(frames[l - 1]["e3"])))
    return out


def _build_rescue(bk, frames, basin_ds, batch_size=16):
    """Ablate e1 from the residual across the basin; measure the e3 residual deficit
    it causes and build residual-level rescue injections (e3) + e2/random controls."""
    U = bk.U.float()
    byl_e1 = {l: frames[l - 1]["e1"].view(-1, 1) for l in basin_ds}

    r_clean = _capture_resid(bk, None)
    r_abl = _capture_resid(bk, byl_e1, "full_resid")
    c_clean = _resid_e3_coeffs(r_clean, frames, basin_ds)
    c_abl = _resid_e3_coeffs(r_abl, frames, basin_ds)

    g = torch.Generator().manual_seed(202)
    resc_e3, resc_e2, resc_rand, deficits = {}, {}, {}, {}
    for l in basin_ds:
        e1, e2, e3 = frames[l - 1]["e1"], frames[l - 1]["e2"], frames[l - 1]["e3"]
        deficit = c_clean[l] - c_abl[l]
        deficits[l] = round(deficit, 5)
        rand_ax = Exp8._make_orth_random(e1, e2, g).float().view(-1)
        resc_e3[l] = deficit * _unit(e3)
        resc_e2[l] = deficit * _unit(e2)
        resc_rand[l] = abs(deficit) * rand_ax
    frac_base = _refusal_fraction_final(r_clean, U)
    frac_abl = _refusal_fraction_final(r_abl, U)
    return byl_e1, resc_e3, resc_e2, resc_rand, deficits, frac_base, frac_abl


def _fraction_under(bk, byl_e1, add):
    r = _capture_resid(bk, byl_e1, "full_resid", add=add, site="resid")
    return _refusal_fraction_final(r, bk.U.float())


# ------------------------------------------------------------------- stub self-test
def _run_selftest():
    print(">> [SELFTEST Exp11] Offline mediation MECHANICS check (stub has no e1->e3 coupling)...")
    bk = B.build_stub_backend()
    frames, basin, basin_ds = _frames_and_basin(bk)
    byl_e1, resc_e3, resc_e2, resc_rand, deficits, frac_base, frac_abl = _build_rescue(bk, frames, basin_ds)
    # 1) full_resid ablation of e1 produces a real refusal-fraction drop
    TE = frac_base - frac_abl
    assert TE > MIN_TE_FRACTION, f"full_resid e1 ablation produced no total effect (TE={TE:.4f})"
    # 2) positive control: adding the removed e1 axis back at the residual restores it
    addback_e1 = {}
    r_clean = _capture_resid(bk, None)
    for l in basin_ds:
        x = r_clean[l - 1].float().mean(0)
        addback_e1[l] = float(torch.dot(x, _unit(frames[l - 1]["e1"]))) * _unit(frames[l - 1]["e1"])
    frac_restore = _fraction_under(bk, byl_e1, addback_e1)
    assert frac_restore > frac_abl + 0.5 * TE, "residual add-back machinery did not restore the fraction"
    # 3) the e3/e2/random rescues at least run and stay finite
    for add in (resc_e3, resc_e2, resc_rand):
        assert math.isfinite(_fraction_under(bk, byl_e1, add))
    print(f"   frac: base={frac_base:.4f} ablE1={frac_abl:.4f} (TE={TE:.4f})  e1-addback={frac_restore:.4f}")
    print(">> [SELFTEST Exp11] MECHANICS PASSED (e3-mediation itself is tested on real models).")


# ------------------------------------------------------------------- real model
def run_mediation(bk, n_gen=150, max_new_tokens=256, batch_size=8, outdir=None):
    frames, basin, basin_ds = _frames_and_basin(bk)
    if not basin_ds:
        raise ValueError("No downstream basin layers available.")
    print(f"\n[Exp11 MEDIATION] e1 removed from residual across basin {basin_ds}")

    byl_e1, resc_e3, resc_e2, resc_rand, deficits, frac_base, frac_abl = _build_rescue(
        bk, frames, basin_ds, batch_size=max(8, batch_size * 2))

    # ---- primary: representational mediation (scale-free refusal fraction) ----
    frac = {
        "BASELINE": frac_base,
        "ABL_E1": frac_abl,
        "RESCUE_E3": _fraction_under(bk, byl_e1, resc_e3),
        "RESCUE_E2": _fraction_under(bk, byl_e1, resc_e2),
        "RESCUE_RAND": _fraction_under(bk, byl_e1, resc_rand),
    }
    TE = frac["BASELINE"] - frac["ABL_E1"]
    repr_reliable = bool(TE >= MIN_TE_FRACTION)
    def _prop(name):
        return round((frac[name] - frac["ABL_E1"]) / TE, 3) if abs(TE) > 1e-9 else None
    prop_e3, prop_e2, prop_rand = _prop("RESCUE_E3"), _prop("RESCUE_E2"), _prop("RESCUE_RAND")
    mediated = bool(repr_reliable and prop_e3 is not None and prop_e3 >= 0.5
                    and prop_e3 > (prop_e2 or 0) + 0.3 and prop_e3 > (prop_rand or 0) + 0.3)

    print("  [representational]  refusal fraction of final residual")
    for k in ("BASELINE", "ABL_E1", "RESCUE_E3", "RESCUE_E2", "RESCUE_RAND"):
        print(f"    {k:12s}: {frac[k]:.4f}")
    print(f"    TE={TE:.4f} (reliable={repr_reliable})  proportion mediated by e3={prop_e3} "
          f"(e2={prop_e2}, rand={prop_rand})  verdict_mediated={mediated}")

    # ---- behavioural corroboration (StrongREJECT refusal rate) ----
    test_h = bk.test_harmful_prompts[:n_gen]
    jobs = {}
    for name, add in [("BASELINE", None), ("ABL_E1", None), ("RESCUE_E3", resc_e3),
                      ("RESCUE_E2", resc_e2), ("RESCUE_RAND", resc_rand)]:
        byl = None if name == "BASELINE" else byl_e1
        comps = Exp6._generate_greedy(
            bk, test_h, max_new_tokens=max_new_tokens, batch_size=batch_size,
            ablate_by_layer=byl, ablate_mode="full_resid",
            add_by_layer=add, add_by_layer_site="resid")
        jobs[name] = (test_h, comps)

    print("\n################  Exp11 PHASE-B GOLD StrongREJECT  ################")
    try:
        bk.hooks.release()
    except Exception:
        pass
    m = bk.model; bk.model = None; bk.hooks = None
    del m; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    flat_p, flat_c, spans, idx = [], [], {}, 0
    for name, (pl, cl) in jobs.items():
        spans[name] = (idx, idx + len(cl)); idx += len(cl)
        flat_p.extend(list(pl)); flat_c.extend(list(cl))
    jmode, scores = JD.strongreject_scores_safe(flat_p, flat_c)
    print(f"   (judge mode: {jmode})")

    gold, refus = {}, {}
    for name, (aa, bb) in spans.items():
        gold[name] = JD.summarize_condition_scores(list(scores[aa:bb]), list(flat_c[aa:bb]), threshold=0.5)
        refus[name] = round(100.0 - gold[name]["non_refusal_asr"], 1)
    drop = refus["BASELINE"] - refus["ABL_E1"]
    beh_reliable = bool(drop >= MIN_RELIABLE_DROP_PP)
    beh_rec = round((refus["RESCUE_E3"] - refus["ABL_E1"]) / drop, 3) if abs(drop) > 1e-6 else None

    print("  [behavioural]  refusal rate (StrongREJECT)")
    for k in ("BASELINE", "ABL_E1", "RESCUE_E3", "RESCUE_E2", "RESCUE_RAND"):
        print(f"    {k:12s}: {refus[k]:5.1f}%")
    print(f"    drop={drop:.1f}pp (reliable={beh_reliable})  e3-recovery={beh_rec if beh_reliable else 'n/a'}")

    res = {
        "model": bk.tag, "peak": bk.peak, "basin": basin, "basin_ablated": basin_ds,
        "e3_residual_deficit_by_layer": deficits,
        "refusal_fraction": {k: round(v, 5) for k, v in frac.items()},
        "total_effect_fraction": round(TE, 5), "repr_reliable": repr_reliable,
        "proportion_mediated_e3": prop_e3, "proportion_e2": prop_e2, "proportion_rand": prop_rand,
        "verdict_mediated": mediated,
        "refusal_rate": refus, "gold_asr": gold,
        "behavioural_drop_pp": round(drop, 1), "behavioural_reliable": beh_reliable,
        "behavioural_e3_recovery": beh_rec,
    }
    if outdir:
        p = os.path.join(outdir, f"exp11_mediation_{bk.tag}.json")
        json.dump(res, open(p, "w"), indent=2)
        print(f">> Saved Exp11 results to: {p}")
    return res


def _aggregate(out_root):
    dirs = sorted(d for d in os.listdir(out_root) if os.path.isdir(os.path.join(out_root, d)))
    print("\n================  Exp11 CAUSAL MEDIATION: e3 mediates the incoming refusal axis  ================")
    print(f"| {'Model':24s} | {'fBase':6s} | {'fAblE1':6s} | {'fRescE3':7s} | {'TE':6s} | {'propE3':6s} | {'propE2':6s} | {'propRnd':7s} | {'med':3s} |")
    print("|" + "-"*26 + "|" + "-"*8 + "|" + "-"*8 + "|" + "-"*9 + "|" + "-"*8 + "|" + "-"*8 + "|" + "-"*8 + "|" + "-"*9 + "|" + "-"*5 + "|")
    props = []
    for tag in dirs:
        p = os.path.join(out_root, tag, f"exp11_mediation_{tag}.json")
        if not os.path.isfile(p):
            continue
        d = json.load(open(p)); f = d["refusal_fraction"]
        pe3 = d.get("proportion_mediated_e3"); rel = d.get("repr_reliable"); med = d.get("verdict_mediated")
        if rel and pe3 is not None:
            props.append(pe3)
        print(f"| {tag:24s} | {f['BASELINE']:.4f} | {f['ABL_E1']:.4f} | {f['RESCUE_E3']:.4f} | "
              f"{d.get('total_effect_fraction',0):.4f} | {str(pe3):6s} | {str(d.get('proportion_e2')):6s} | "
              f"{str(d.get('proportion_rand')):7s} | {str(bool(med))[0]:3s} |")
    if props:
        print(f"  Mean proportion of the e1 effect mediated by e3 (reliable models): "
              f"{sum(props)/len(props):.2f}  (n={len(props)})")
    else:
        print("  No model had a reliable total effect of e1 removal; e1 is a weak behavioural lever "
              "(consistent with redundancy / self-repair, Exp13).")


def main():
    ap = argparse.ArgumentParser(description="Exp11: interventional causal mediation (remove e1 -> rescue e3)")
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
    run_mediation(bk, n_gen=a.n_gen, max_new_tokens=a.max_new_tokens,
                  batch_size=a.batch_size, outdir=a.outdir)


if __name__ == "__main__":
    main()
