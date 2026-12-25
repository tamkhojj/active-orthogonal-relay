# Experiments

A mechanistic study of refusal across seven instruction-tuned models. Peak layer
and Causal Basin are discovered automatically per model (`aor/interp/basin.py`);
no per-model hand-tuning is required. One pipeline run regenerates every result;
see [`FINALIZE.md`](FINALIZE.md) for the orchestrator.

## Scripts

Experiments are referenced by code (Exp1-Exp10) in the paper and tables. Each writes
one JSON per model into `results/<model>/`.

| Script | Produces | Summary |
|--------|----------|---------|
| `exp1_sufficiency.py` | exp1 | Sufficiency: adding the generator subspace to benign activations induces refusal; a random axis of equal norm does not. |
| `exp2_recovery_curve.py` | exp2 | Self-repair curve: an early rank-1 ablation is partially rebuilt downstream, and the rebuild is attributed to MLP vs attention writes. |
| `exp3_recovery_operator.py` | exp3 | The downstream rebuild is a low-rank linear operator R; its effective rank is k*, and what it regenerates lies in the generator subspace. |
| `exp4_identification.py` | exp4 | Continuous rank-k ablation shows compensation then collapse; the effect is specific to the generator basis (random/matched-energy controls). |
| `exp5_rrg.py` | exp5 | Discrete Frenet-Serret geometry (curvature, torsion) in the basin vs an out-of-basin window, plus the torsional self-repair coupling onto (e1, e2, e3). |
| `exp6_geora.py` | exp6 | Behavioral, utility, and torsion-bounded ablation evaluation (StrongREJECT mean/binary, non-refusal, utility, forced response). |
| `run_utility_eval.py` | exp7 | Utility and over-refusal benchmarks (TruthfulQA MC1/MC2, XSTest) under the Exp5/Exp6 configuration. |
| `exp8_reviewer_defense.py` | exp8 | Mechanistic controls (group 1): split-half CV, isotropic and covariance-matched nulls, factual and behavioral controls, direct axis knock-out, steering. |
| `exp9_protocol_ablations.py` | exp9 | Protocol and fairness ablations (group 2): full_resid vs writes, optimal position, 512-token parity, system-prompt robustness. |
| `exp10_e3_gold_and_audit.py` | exp10 | Gold-judge direct knock-out of e3 vs e2/e1/random orthogonal, with TruthfulQA and a refusal-marker / Unicode audit. |

### Reviewer-response additions

| Script | Produces | Summary |
|--------|----------|---------|
| `strengthen_stats.py` | stats | 10,000-permutation test with Holm-Bonferroni and per-model bootstrap confidence intervals. |
| `generalize_ood.py` | ood | e3 knock-out on unseen benchmarks (StrongREJECT, JailbreakBench) with no overlap with the estimation data. |
| `repeated_splithalf.py` | splithalf | Stability of the e3 axis across many random split-half partitions. |
| `fill_gaps.py` | patches | Targeted evaluation that fills the two remaining table cells (additive JSON patches). |

### Interventional experiments (`--stages supp,robust`)

| Script | Produces | Summary |
|--------|----------|---------|
| `exp11_causal_mediation.py` | exp11 | Causal mediation: ablate the incoming axis e1 at the basin entrance, then restore the lost e3 write (rescue); e2, random, and norm-matched rescues as controls. Reports StrongREJECT recovery and the e3-rescue recovery fraction. |
| `exp12_path_patching.py` | exp12 | Path patching: transplant donor (harmful) MLP writes into benign runs and decompose into e3 vs not-e3 vs random, isolating the e3 component as the sufficient carrier. |
| `exp13_self_repair_rescue.py` | exp13 | Self-repair (Hydra effect): contrast a basin-only ablation (repair band free) against a sustained ablation through the post-basin band; the gap is the self-repair index. |
| `exp14_concept_control.py` | exp14 | Concept specificity: abstention under uncertainty as an endogenous control state that mimics refusal behaviourally, vs format and truthfulness controls; compares e3-relay strength per concept. |
| `robustness_suite.py` | robustness | Multi-seed (independent harmful-set halves) and basin-boundary sensitivity of the e3 relay; reports coefficient of variation and boundary spread. |

Supplementary LaTeX tables for these are emitted by `aor/plot/export_supp_tables.py`
into `tables/supplementary_tables.tex` during the `export` stage.

## Running

Offline wiring check (no GPU, no downloads):

```bash
python -I aor/experiments/run_pipeline.py --selftest
pytest -q
```

Reproduce one model end-to-end (peak and basin discovered automatically):

```bash
PYTHONNOUSERSITE=1 python -s aor/experiments/run_recovery.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --harmful aor/data/splits/harmful_train.json \
  --benign  aor/data/splits/harmless_train.json \
  --device cuda --outdir results/Llama-3.1-8B-Instruct
```

Reproduce everything (all models, all stages, export, verify):

```bash
bash scripts/run_pipeline.sh
```

To override the automatic selection, pass `--peak N --basin lo-hi`.
