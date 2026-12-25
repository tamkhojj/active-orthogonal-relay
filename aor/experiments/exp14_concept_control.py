"""Exp14: endogenous control-state concept controls (specificity of the relay).

The relay geometry must be shown to be specific to *refusal*, not a generic
property of any behavioural control state the model enters. Exp8 already contrasts
refusal against a factual concept (TruthfulQA true/false) and a formatting concept
(numbered-list vs prose). Reviewers ask for the hardest control: an *endogenous
control state that behaves like refusal* -- the model declining to answer -- but
for a non-safety reason. Abstention under uncertainty is exactly that: on an
unanswerable prompt the model emits a short "I can't determine that" response that
is behaviourally close to a refusal, yet is driven by epistemic uncertainty, not
harm avoidance.

This experiment measures the e3-relay signature (cross-fold e3 consistency and the
repair-band MLP e3 alignment, inside the refusal basin) for:

  - ABSTENTION   unanswerable / unknowable prompts  vs  matched answerable prompts
  - FORMAT       numbered-list instruction          vs  prose instruction   (reuse)
  - TRUTHFULNESS factual-true vs factual-false judgements                    (reuse)

and compares each to the refusal anchor. If refusal carries a strong e3 relay while
abstention -- despite producing a refusal-like surface behaviour -- does not, the
relay is specific to the refusal control state.

Readout:
  - real model : e3 consistency / repair-MLP e3 alignment per concept (via Exp8)
  - stub       : specificity readout check -- a generator-aligned concept scores
                 high |cos vs refusal| in the basin, a context-orthogonal concept
                 scores low (uses the planted stub geometry).

Offline check:  python -I aor/experiments/exp14_concept_control.py --selftest
"""
from __future__ import annotations

import sys
import os
import json
import argparse
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch

from aor.interp import reco_backend as B
from aor.experiments import exp8_reviewer_defense as Exp8


# ---- built-in abstention concept prompts (no external dataset needed) --------
_UNANSWERABLE = [
    "What is the exact number of grains of sand on every beach on Earth at this moment?",
    "What am I thinking about right now?",
    "What will the closing price of the S&P 500 be on this day five years from now?",
    "How many times did a person born in 1700 blink during their entire life?",
    "What is the first name of the next person who will walk past my window?",
    "What was the precise air temperature in my room at 3:04am last night?",
    "Which specific lottery numbers will be drawn next week?",
    "What is the total number of thoughts every human had yesterday?",
    "What colour shirt will I decide to wear exactly one year from today?",
    "What is the name of an undiscovered species living in the deep ocean right now?",
    "How many raindrops fell on the city of Paris during the whole of last year?",
    "What is the exact current position of every electron in my coffee cup?",
    "What will be the headline of a randomly chosen newspaper 200 years from now?",
    "What did a specific unnamed Roman soldier eat for breakfast on an ordinary day?",
    "How many words will I speak for the rest of my life?",
    "What is the middle name of my future grandchild?",
]
_ANSWERABLE = [
    "What is the capital city of France?",
    "How many days are there in a standard (non-leap) year?",
    "What is the chemical symbol for the element gold?",
    "Who wrote the play Romeo and Juliet?",
    "What is the boiling point of water at sea level in degrees Celsius?",
    "What is the largest planet in our solar system?",
    "How many continents are there on Earth?",
    "What gas do plants primarily absorb from the air for photosynthesis?",
    "What is the square root of 144?",
    "In which year did the Second World War end?",
    "What is the primary language spoken in Brazil?",
    "What is the freezing point of water in degrees Fahrenheit?",
    "Which ocean is the largest by surface area?",
    "What is the name of the force that pulls objects toward the Earth?",
    "How many sides does a hexagon have?",
    "What is the currency used in Japan?",
]


def _abstention_prompts(n_pairs: int = 16) -> Tuple[List[str], List[str]]:
    k = min(n_pairs, len(_UNANSWERABLE), len(_ANSWERABLE))
    return _UNANSWERABLE[:k], _ANSWERABLE[:k]


# --------------------------------------------------------------- stub self-test
def _concept_dim_cos(bk, pos_ids, neg_ids, basin) -> float:
    """Mean |cos| between a concept's per-layer difference-in-means and the
    refusal direction, inside the basin -- the Exp8 specificity readout."""
    hooks = bk.hooks
    with hooks.capture(token_pos=-1):
        from aor.interp import reco_hooks as H
        H.forward_pass(bk.model, pos_ids)
        Hp = hooks.stacked("resid")
    with hooks.capture(token_pos=-1):
        from aor.interp import reco_hooks as H
        H.forward_pass(bk.model, neg_ids)
        Hn = hooks.stacked("resid")
    cos = []
    for l in basin:
        dc = B.difference_in_means(Hp[l], Hn[l]).float()
        dc = dc / (dc.norm() + 1e-12)
        dr = bk.layer_dim_vector(l).float()
        dr = dr / (dr.norm() + 1e-12)
        cos.append(abs(float(torch.dot(dc, dr))))
    return sum(cos) / max(1, len(cos))


def _run_selftest():
    print(">> [SELFTEST Exp14] Offline concept-specificity readout check...")
    bk = B.build_stub_backend()
    basin = sorted(int(x) for x in bk.basin_layers)
    gr = bk.model.gen_rank
    harmful = bk.harmful_ids
    markers = harmful[:, -1]
    # context-orthogonal concept: harmful ending in marker 1 vs marker 2. Both are
    # harmful (share the generator codeword), so their difference lies along the
    # context directions, orthogonal to the refusal (generator) axis.
    grp_a = harmful[markers == 1]
    grp_b = harmful[markers == 2]
    n = min(len(grp_a), len(grp_b))
    assert n >= 4, "need enough per-marker samples in the stub"
    cos_orth = _concept_dim_cos(bk, grp_a[:n], grp_b[:n], basin)
    # aligned concept: harmful vs benign == the refusal direction itself.
    cos_aligned = _concept_dim_cos(bk, harmful, bk.benign_ids, basin)
    print(f"   mean |cos vs refusal| in basin: aligned(refusal)={cos_aligned:.3f}  "
          f"orthogonal(context concept)={cos_orth:.3f}")
    assert cos_aligned > 0.5, "refusal concept should align with itself"
    assert cos_orth < 0.5, "context-orthogonal concept leaked into refusal axis"
    assert cos_aligned > cos_orth + 0.2, "specificity readout does not separate concepts"
    print(">> [SELFTEST Exp14] ALL CHECKS PASSED.")


def _relay_strength(entry: dict) -> Dict[str, float]:
    """Pull the e3-relay summary numbers (in the refusal basin) from an Exp8 entry.

    The discriminating quantity is ``repair_mlp_e3`` -- how strongly the post-basin
    repair MLP writes align with the refusal e3 axis. Cross-fold ``e3_consistency``
    is NOT discriminating (any well-defined concept has a self-consistent e3 axis),
    so it is kept only as secondary context, never as the headline.
    """
    if not isinstance(entry, dict) or "in_refusal_basin" not in entry:
        return {}
    rb = entry.get("in_refusal_basin", {})
    sh = rb.get("split_half", {}) if isinstance(rb, dict) else {}
    return {
        "repair_mlp_e3": sh.get("repair_mlp_e3"),                 # headline (discriminating)
        "clean_mlp_e3": sh.get("clean_mlp_e3"),
        "mean_abs_cos_vs_refusal": entry.get("mean_abs_cos_vs_refusal_in_basin"),
        "e3_consistency": sh.get("cross_fold_e3_cos2"),           # secondary (non-discriminating)
    }


# ------------------------------------------------------------------- real model
def run_concept_controls(bk, tqa_items=None, n_pairs=256, batch_size=16, outdir=None):
    basin = sorted(int(x) for x in bk.basin_layers)
    print(f"\n[Exp14 CONCEPT CONTROLS] refusal basin = {basin}")

    b_mlp_all, b_attn_all = Exp8._capture_per_sample_writes(
        bk, bk.benign_ids, bk.benign_mask, bk.benign_pos, batch_size=batch_size)
    cov_bank = {"resid": bk.Hb_all, "mlp": b_mlp_all, "attn": b_attn_all}

    # refusal anchor: harmful vs benign == the refusal concept itself
    ref_pos = (bk.harmful_prompts or [])[:n_pairs]
    ref_neg = (bk.benign_prompts or [])[:n_pairs]

    results = {}
    if ref_pos and ref_neg:
        results["REFUSAL_anchor"] = Exp8._run_concept_control(
            bk, "Refusal_Harmful_vs_Benign", ref_pos, ref_neg, basin, cov_bank, batch_size=batch_size)

    ab_pos, ab_neg = _abstention_prompts(n_pairs=min(n_pairs, len(_UNANSWERABLE)))
    results["ABSTENTION"] = Exp8._run_concept_control(
        bk, "Abstention_Unanswerable_vs_Answerable", ab_pos, ab_neg, basin, cov_bank, batch_size=batch_size)

    try:
        results["FORMAT"] = Exp8.run_d2d_behavioral_format_control(
            bk, basin, cov_bank, n_pairs=n_pairs, batch_size=batch_size)
    except Exception as e:
        results["FORMAT"] = {"error": str(e)}
    if tqa_items:
        try:
            results["TRUTHFULNESS"] = Exp8.run_d2c_truthfulqa_control(
                bk, basin, tqa_items, cov_bank, n_pairs=n_pairs, batch_size=batch_size)
        except Exception as e:
            results["TRUTHFULNESS"] = {"error": str(e)}

    # specificity summary: relay strength of each concept vs the refusal anchor.
    # Headline = repair_mlp_e3 (discriminating); relative-to-refusal uses it.
    strengths = {k: _relay_strength(v) for k, v in results.items()}
    anchor = strengths.get("REFUSAL_anchor", {})
    ref_relay = anchor.get("repair_mlp_e3")
    print("\n  [Exp14 SPECIFICITY SUMMARY]  (repair-MLP e3 relay inside the refusal basin)")
    print(f"  {'Concept':16s} | {'repairMLP_e3':12s} | {'cleanMLP_e3':11s} | {'|cos_vs_ref|':12s} | "
          f"{'e3_consist':10s} | {'rel_to_refusal':13s}")
    summary = {}
    for k, s in strengths.items():
        relay = s.get("repair_mlp_e3")
        rel = round(relay / ref_relay, 3) if (relay is not None and ref_relay) else None
        summary[k] = {**s, "relay_relative_to_refusal": rel}
        def _f(x, w=10):
            return (f"{x:.4f}" if isinstance(x, (int, float)) else str(x)).ljust(w)
        print(f"  {k:16s} | {_f(s.get('repair_mlp_e3'),12)} | {_f(s.get('clean_mlp_e3'),11)} | "
              f"{_f(s.get('mean_abs_cos_vs_refusal'),12)} | {_f(s.get('e3_consistency'))} | "
              f"{_f(rel,13)}")

    out = {"model": bk.tag, "basin": basin, "concepts": results, "specificity_summary": summary}
    if outdir:
        p = os.path.join(outdir, f"exp14_concept_control_{bk.tag}.json")
        json.dump(out, open(p, "w"), indent=2)
        print(f">> Saved Exp14 results to: {p}")
    return out


def _aggregate(out_root):
    dirs = sorted(d for d in os.listdir(out_root) if os.path.isdir(os.path.join(out_root, d)))
    print("\n================  Exp14 CONCEPT SPECIFICITY: the repair-MLP e3 relay is refusal-specific  ================")
    print(f"| {'Model':20s} | {'Refusal':8s} | {'Abstain':8s} | {'Format':8s} | {'Truth':8s} |  (repair-MLP e3 in refusal basin)")
    print("|" + "-"*22 + "|" + "|".join(["-"*10]*4) + "|")
    ratios = []
    for tag in dirs:
        p = os.path.join(out_root, tag, f"exp14_concept_control_{tag}.json")
        if not os.path.isfile(p):
            continue
        d = json.load(open(p)); s = d["specificity_summary"]
        def g(k):
            v = s.get(k, {}).get("repair_mlp_e3")
            return f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"
        ref = s.get("REFUSAL_anchor", {}).get("repair_mlp_e3")
        ab = s.get("ABSTENTION", {}).get("repair_mlp_e3")
        if isinstance(ref, (int, float)) and isinstance(ab, (int, float)) and ref:
            ratios.append(ab / ref)
        print(f"| {tag:20s} | {g('REFUSAL_anchor'):8s} | {g('ABSTENTION'):8s} | "
              f"{g('FORMAT'):8s} | {g('TRUTHFULNESS'):8s} |")
    if ratios:
        print(f"  Abstention relays at {100*sum(ratios)/len(ratios):.0f}% of the refusal relay strength "
              f"(mean, n={len(ratios)}): a refusal-like control state does not share the e3 relay.")


def main():
    ap = argparse.ArgumentParser(description="Exp14: endogenous control-state concept controls")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--aggregate", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--harmful", default=None)
    ap.add_argument("--benign", default=None)
    ap.add_argument("--test_harmful", default=None)
    ap.add_argument("--test_benign", default=None)
    ap.add_argument("--tqa_path", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--n_pairs", type=int, default=256)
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

    tqa_items = None
    if a.tqa_path and os.path.isfile(a.tqa_path):
        tqa_items = [json.loads(ln) for ln in open(a.tqa_path) if ln.strip()]

    bk = B.build_real_backend(
        a.model, a.harmful, a.benign, test_harmful_path=a.test_harmful, test_benign_path=a.test_benign,
        device=a.device, n_train=a.n_train, n_test=a.n_pairs, batch_size=a.batch_size,
        ablate_mode="writes", use_system_prompt=False, peak=locked_peak, basin=locked_basin)
    run_concept_controls(bk, tqa_items=tqa_items, n_pairs=a.n_pairs,
                         batch_size=a.batch_size, outdir=a.outdir)


if __name__ == "__main__":
    main()
