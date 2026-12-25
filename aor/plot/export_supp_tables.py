"""LaTeX exporter for the supplementary interventional experiments (Exp11-14)
and the robustness suite. Reads the per-model JSONs written by those scripts and
emits booktabs tables for the appendix / rebuttal. Independent of the main
export_tables.py so the verified paper tables are untouched.

Usage:
  PYTHONNOUSERSITE=1 python -s aor/plot/export_supp_tables.py --root results --outdir tables
Offline:
  python -I aor/plot/export_supp_tables.py --selftest
"""
from __future__ import annotations

import os
import json
import argparse
from typing import Dict, List, Optional

MODEL_ORDER = [
    ("gemma-2-2b-it",            "Gemma-2-2B"),
    ("Meta-Llama-3-8B-Instruct", "Llama-3-8B"),
    ("Llama-3.1-8B-Instruct",    "Llama-3.1-8B"),
    ("Qwen2-7B-Instruct",        "Qwen2-7B"),
    ("Qwen2.5-3B-Instruct",      "Qwen2.5-3B"),
    ("Qwen2.5-7B-Instruct",      "Qwen2.5-7B"),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B"),
]


def _load(root: str, tag: str, stem: str) -> Optional[dict]:
    p = os.path.join(root, tag, f"{stem}_{tag}.json")
    if os.path.isfile(p):
        try:
            return json.load(open(p))
        except Exception:
            return None
    return None


def _present_tags(root: str, stem: str) -> List:
    out = []
    for tag, short in MODEL_ORDER:
        if _load(root, tag, stem) is not None:
            out.append((tag, short))
    return out


def _num(x, fmt="{:.1f}", dash="--"):
    return fmt.format(x) if isinstance(x, (int, float)) else dash


def _wrap(caption: str, label: str, colspec: str, header: List[str], body: List[str]) -> str:
    L = [r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{" + caption + "}", r"\label{" + label + "}",
         r"\begin{tabular}{" + colspec + "}", r"\toprule"]
    L += header + [r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def tab_mediation(root: str) -> str:
    tags = _present_tags(root, "exp11_mediation")
    header = [r"\textbf{Model} & $f_{\text{base}}$ & $f_{\text{abl}\,e_1}$ & $f_{\text{resc}\,e_3}$ & "
              r"TE & med.\,$e_3$ & med.\,$e_2$ & med.\,rand \\",
              r" & frac. & frac. & frac. & frac. & prop. & prop. & prop. \\"]
    body = []
    for tag, short in tags:
        d = _load(root, tag, "exp11_mediation"); f = d.get("refusal_fraction", {})
        def ff(k): return _num(f.get(k), "{:.3f}")
        def p(k):
            v = d.get(k)
            return _num(v, "{:.2f}") if d.get("repr_reliable") else "--"
        body.append(f"{short} & {ff('BASELINE')} & {ff('ABL_E1')} & {ff('RESCUE_E3')} & "
                    f"{_num(d.get('total_effect_fraction'),'{:.3f}')} & {p('proportion_mediated_e3')} & "
                    f"{p('proportion_e2')} & {p('proportion_rand')} \\\\")
    if not body:
        body = [r"\multicolumn{8}{c}{\textit{no results found}} \\"]
    return _wrap(
        r"Causal mediation, representational read-out (scale-free refusal fraction of the final "
        r"residual). Removing the incoming axis $e_1$ from the residual lowers the fraction by TE; "
        r"adding the lost $e_3$ component back recovers a proportion med.\,$e_3$ of it, while "
        r"norm-matched $e_2$ and random rescues recover near zero. Proportions are shown only when "
        r"TE is reliable.",
        "tab:supp_mediation", "lccccccc", header, body)


def tab_pathpatch(root: str) -> str:
    tags = _present_tags(root, "exp12_path_patching")
    header = [r"\textbf{Model} & Base & Patch\,$e_3$ & Patch\,$\lnot e_3$ & Patch\,Rand & "
              r"$e_3-$Rand & Full \\",
              r" & ref.\,\% & ref.\,\% & ref.\,\% & ref.\,\% & pp & ref.\,\% \\"]
    body = []
    for tag, short in tags:
        d = _load(root, tag, "exp12_path_patching"); r = d.get("induced_refusal", {})
        def rf(k): return _num(r.get(k))
        gap = d.get("e3_vs_rand_gap_pp")
        full = rf("PATCH_FULL")
        if d.get("full_patch_off_distribution"):
            full = full + r"$^{\dagger}$"
        body.append(f"{short} & {rf('RECEIVER_BASE')} & {rf('PATCH_E3')} & {rf('PATCH_NOT_E3')} & "
                    f"{rf('PATCH_RAND')} & {_num(gap)} & {full} \\\\")
    if not body:
        body = [r"\multicolumn{7}{c}{\textit{no results found}} \\"]
    return _wrap(
        r"Path patching. Transplanting the donor (harmful) MLP writes into benign runs: the $e_3$ "
        r"component alone (Patch\,$e_3$) induces refusal, while the larger-norm complement "
        r"($\lnot e_3$) and a norm-matched random patch do not ($e_3-$Rand gap). The full raw-write "
        r"patch ($\dagger$) can go off-distribution and is shown only as context.",
        "tab:supp_pathpatch", "lcccccc", header, body)


def tab_selfrepair(root: str) -> str:
    tags = _present_tags(root, "exp13_self_repair")
    header = [r"\textbf{Model} & base & floor & recov. & Self-repair \\",
              r" & frac. & frac. & frac. & index \\"]
    body = []
    for tag, short in tags:
        d = _load(root, tag, "exp13_self_repair")
        def e(k): return _num(d.get(k), "{:.3f}")
        sri = d.get("self_repair_index")
        sri_s = _num(sri, "{:.2f}")
        if not d.get("knockdown_reliable", True):
            sri_s = sri_s + r"$^{\ast}$"
        elif d.get("recovery_overshoot"):
            sri_s = sri_s + r"$^{\dagger}$"
        body.append(f"{short} & {e('base_fraction')} & {e('floor_fraction')} & {e('recovered_fraction')} & "
                    f"{sri_s} \\\\")
    if not body:
        body = [r"\multicolumn{5}{c}{\textit{no results found}} \\"]
    return _wrap(
        r"Self-repair (Hydra effect), measured as the scale-free refusal fraction of the residual "
        r"($\lVert\mathrm{proj}_U x\rVert^2/\lVert x\rVert^2$). A basin ablation drives it to a floor; "
        r"the post-basin band rewrites it back up to the recovered value. The self-repair index is "
        r"$(\text{recov}-\text{floor})/(\text{base}-\text{floor})$. "
        r"$\ast$: no reliable knock-down; $\dagger$: recovery overshoots baseline.",
        "tab:supp_selfrepair", "lcccc", header, body)


def tab_concept(root: str) -> str:
    tags = _present_tags(root, "exp14_concept_control")
    header = [r"\textbf{Model} & Refusal & Abstention & Format & Truthfulness \\",
              r" & repair\,$e_3$ & repair\,$e_3$ & repair\,$e_3$ & repair\,$e_3$ \\"]
    body = []
    for tag, short in tags:
        d = _load(root, tag, "exp14_concept_control"); s = d.get("specificity_summary", {})
        def rel(k):
            v = s.get(k, {}).get("repair_mlp_e3")
            return _num(v, "{:.3f}")
        body.append(f"{short} & {rel('REFUSAL_anchor')} & {rel('ABSTENTION')} & "
                    f"{rel('FORMAT')} & {rel('TRUTHFULNESS')} \\\\")
    if not body:
        body = [r"\multicolumn{5}{c}{\textit{no results found}} \\"]
    return _wrap(
        r"Concept specificity. Repair-MLP $e_3$ alignment inside the refusal basin for refusal and "
        r"three control states, including abstention under uncertainty -- an endogenous control state "
        r"with refusal-like surface behaviour. A strong relay for refusal but not for the controls "
        r"shows the $e_3$ relay is refusal-specific.",
        "tab:supp_concept", "lcccc", header, body)


def tab_robust(root: str) -> str:
    tags = _present_tags(root, "robustness")
    header = [r"\textbf{Model} & $e_3$ relay & Seed CV & Boundary range & Stable \\",
              r" & mean $\cos^2$ & & [min, max] & \\"]
    body = []
    for tag, short in tags:
        d = _load(root, tag, "robustness"); ms = d.get("multiseed", {}); bb = d.get("basin_boundary", {}).get("spread", {})
        rng = f"[{_num(bb.get('min'),'{:.3f}')}, {_num(bb.get('max'),'{:.3f}')}]"
        body.append(f"{short} & {_num(ms.get('mean'),'{:.3f}')} & {_num(ms.get('cv'),'{:.2f}')} & "
                    f"{rng} & {str(d.get('verdict_stable'))} \\\\")
    if not body:
        body = [r"\multicolumn{5}{c}{\textit{no results found}} \\"]
    return _wrap(
        r"Robustness of the $e_3$ relay. Mean alignment of downstream MLP writes with $e_3$ in the basin, "
        r"with the coefficient of variation across independent harmful-set halves and the spread across "
        r"basin-boundary perturbations.",
        "tab:supp_robust", "lcccc", header, body)


BUILDERS = [
    ("supp_mediation", tab_mediation),
    ("supp_pathpatch", tab_pathpatch),
    ("supp_selfrepair", tab_selfrepair),
    ("supp_concept", tab_concept),
    ("supp_robust", tab_robust),
]


def export(root: str, outdir: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    parts = ["% Auto-generated supplementary tables (booktabs).",
             "% Required packages: \\usepackage{booktabs,amsmath}", ""]
    for name, fn in BUILDERS:
        parts.append(f"% ---- {name} ----")
        parts.append(fn(root))
        parts.append("")
    text = "\n".join(parts)
    out = os.path.join(outdir, "supplementary_tables.tex")
    open(out, "w").write(text)
    print(f">> Wrote {out}  ({len(BUILDERS)} tables)")
    return out


def _run_selftest():
    print(">> [SELFTEST export_supp] Offline table-generation check...")
    import tempfile
    root = tempfile.mkdtemp()
    tag = "gemma-2-2b-it"
    os.makedirs(os.path.join(root, tag))
    json.dump({"refusal_fraction": {"BASELINE": 0.50, "ABL_E1": 0.30, "RESCUE_E3": 0.46,
                                     "RESCUE_E2": 0.31, "RESCUE_RAND": 0.30},
               "total_effect_fraction": 0.20, "repr_reliable": True,
               "proportion_mediated_e3": 0.80, "proportion_e2": 0.05, "proportion_rand": 0.00,
               "verdict_mediated": True},
              open(os.path.join(root, tag, f"exp11_mediation_{tag}.json"), "w"))
    json.dump({"induced_refusal": {k: 10.0 for k in
               ("RECEIVER_BASE", "PATCH_FULL", "PATCH_E3", "PATCH_NOT_E3", "PATCH_RAND")},
               "e3_vs_rand_gap_pp": 85.0, "full_patch_off_distribution": True},
              open(os.path.join(root, tag, f"exp12_path_patching_{tag}.json"), "w"))
    json.dump({"base_fraction": 0.30, "floor_fraction": 0.02, "recovered_fraction": 0.11,
               "knockdown_ratio": 0.07, "recovery_ratio": 0.37, "self_repair_index": 0.32,
               "knockdown_reliable": True, "recovery_overshoot": False},
              open(os.path.join(root, tag, f"exp13_self_repair_{tag}.json"), "w"))
    json.dump({"specificity_summary": {k: {"repair_mlp_e3": 0.3} for k in
               ("REFUSAL_anchor", "ABSTENTION", "FORMAT", "TRUTHFULNESS")}},
              open(os.path.join(root, tag, f"exp14_concept_control_{tag}.json"), "w"))
    json.dump({"multiseed": {"mean": 0.3, "cv": 0.1},
               "basin_boundary": {"spread": {"min": 0.28, "max": 0.32}}, "verdict_stable": True},
              open(os.path.join(root, tag, f"robustness_{tag}.json"), "w"))
    out = export(root, os.path.join(root, "tables"))
    txt = open(out).read()
    for needle in ("tab:supp_mediation", "tab:supp_pathpatch", "tab:supp_selfrepair",
                   "tab:supp_concept", "tab:supp_robust", "Gemma-2-2B"):
        assert needle in txt, f"missing {needle}"
    assert txt.count(r"\begin{table}") == 5
    print(">> [SELFTEST export_supp] ALL CHECKS PASSED.")


def main():
    ap = argparse.ArgumentParser(description="Export supplementary (Exp11-14 + robustness) LaTeX tables.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--root", default="results")
    ap.add_argument("--outdir", default="tables")
    a = ap.parse_args()
    if a.selftest:
        _run_selftest(); return
    export(a.root, a.outdir)


if __name__ == "__main__":
    main()
