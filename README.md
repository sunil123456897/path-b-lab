# Path B Lab: Non-Autoregressive & Energy-Based Reasoning Architectures

Controlled experimental laboratory testing 7 radical non-autoregressive / energy-based / local-learning neural architectures on a single NVIDIA RTX 5060 (8 GB VRAM), from fast Stage-1 elimination to Stage-4 natural-language and hidden-field stress tests.

Full experiment ledger and every metric: [hypotheses.md](hypotheses.md) and [`results/`](results/).

## Key Results Summary

### Stage 1: 7-Branch Elimination on `DynaRel-Seq` (90s wall-clock each)
- **Killed (0.0-0.3% OOD exact):** `StandardTransformer 4L`, `LoopedTransformer (BPTT)`, `Circular PC`, `Circular PC-ALM`, `Fixed-Point Looped Flow`, `Uncertain Fast-Weight Unifier`, `Good-View Text-JEPA`, `Energy-NCA`.
- **Survived:** `Dyson-Attention Energy` (0-BPTT, **96.7%** OOD exact, **100.0%** multi-solution) and `OPF Multi-Energy` (0-BPTT, **99.95%** ID SAT, **84.1%** OOD exact).

### Stage 2 & 2B: Kill-Tests and `CavityFactorGraphEnergy` (from scratch, ZERO LLM, ZERO `Conv1d`, 0-BPTT)
- **3-Body $K=3$ Asymmetric Horn Logic (`HyperLogic-OOD`, depth `5.0 -> 10.5`, 90s):**
  - `StandardTransformer 4L`: `62.3%` ID exact -> `6.3%` OOD exact.
  - `CavityFactorGraphEnergy` (`1.63M`, Hollow-Cavity Cross-Attention): **`89.2%` ID exact -> `76.7%` OOD exact** (`12.2x` Transformer, `99.1%` OOD `det_acc`, `97.5%` OOD `UNK`).
- **Messy Variable-Gap English Prose (`ProseRel-OOD`, double negations + dual-entity distractors, 120s):**
  - `Full-Doc ModernBERT` (`10M` trainable): `2.2%` ID -> `0.0%` OOD depth.
  - `CavityFactorGraphEnergy` from scratch (`1.65M`): **`75.4%` ID -> `66.9%` OOD depth** (`100.0%` `det_acc`).

### Stage 3 & 4: Hidden Fields (Bolt #1) & Zero-Shot Unseen Antonyms (Bolt #2b)
- **Bolt #1 (`Cyclic-ShortestPath-Seq`, ZERO distance labels, `ID L=3.98 -> OOD L=8.58`):**
  - `StandardTransformer 4L`: `3.2%` ID exact / `0.0%` OOD exact.
  - `LyapunovLatentCavity` (`856K`, archived `v1` log `stage4_bolt1_lyapunov.json`; script updated in-place to `v1b` `stage4_bolt1b_scale_equiv.json`, both superseded by Stage 5): `85.0%` ID exact (`26.5x` Transformer, `84.0%` stable at `T=64`), `0.0%` OOD exact.
- **Bolt #2b (100% Frozen `Qwen2.5-3B-Instruct` + `4,130`-param Linear 0-BPTT Energy; `137.3s` frozen encoding + `10.0s` head training = `147.3s` total, ZERO sentence labels; uses exact query-name string match `M[c, i]` against input `ep.names`):**
  - `val_id`: **`98.4%`** exact (`sat 99.0%`, `unk 96.2%`).
  - `ood_depth_seen` (~250w deep cycles): **`94.8%`** exact (`T=32: 85.7% -> T=64: 94.8%`, `+9.1 pp` test-time scaling; vs `0.0%` for `ModernBERT`).
  - `multi_sol_unseen` (100% unseen English antonyms `ally/rival/enemies/partners/supports/opposes`, 0 anchors): **`90.0%`** full-graph exact (`97.7%` unseen edge sign, `98.2%` edge consistency; vs `0.0%-0.25%` before).
  - `ood_unseen_lex` (unseen antonyms + unseen anchors + `N=11..15` deep cycles): `97.5%` unseen edge sign, `77.2%` unseen anchor sign, **`27.1%`** full-episode exact (`0.0%` before). *(Note: Bolt #2b changed 3 factors vs Bolt #2 v1; direct Qwen3B CoT/NLI baseline remains open.)*

### Stage 5: Pure Path-B Breakthrough — Autonomous OOD Hidden Fields (`GreensTropicalCavity`, ZERO LLM!)
- **`Cyclic-ShortestPath-Seq` (ZERO LLM, ZERO parser, ZERO distance labels, ZERO hardcoded `START`/`GOAL`/`LINK`):**
  - `StandardTransformer 4L` / `LoopedTransformer`: `3.2%` ID exact -> `0.0%` OOD exact.
  - **`GreensTropicalCavity` (`743K`, alpha-equivariant `[VAR]` abstraction + Green's-function point-source softmax + shared directed/transpose metric + scalar energy functional):**
    - Single 90s run (`stage5_greens_tropical_sp.json`): **`100.00%`** (`1,500/1,500`) on `val_id` (`T=8..64`) AND **`100.00%`** (`1,500/1,500`) on `ood_depth` (`L=8.58`, `T=12..64`, both `soft_beta16` and `hard_min`).
    - **Deterministic 1,200-step 3-Seed Verification (`42 / 101 / 202`, `stage5_multiseed_extreme_unseen.json`):**
      - `hard_min` (zero-temperature Tropical limit): **`100.0 / 100.0 / 100.0%`** on `val_id` (`3,000/3,000`), **`100.0 / 100.0 / 100.0%`** on `ood_depth` (`L=8.58`, `3,000/3,000`), and **`100.0 / 100.0 / 100.0%`** (`900/900`, `T=16: 32.3% -> T=32..64: 100.0%`) on **Extreme OOD (`L=17.22`, `N=39.2`, 4.5x deeper, 100% UNSEEN entity IDs `24..63`)**, with **`|r(phi, d_S)| = 1.0000`** and **`|r(phi, d_G)| = 1.0000`** on all 3 seeds!
      - `soft_beta16`: `val_id` `100.0 / 100.0 / 100.0%`, `ood_depth` `100.0 / 56.6 / 61.5%`, `ood_extreme_ent` `100.0 / 0.0 / 0.0%` (showing finite-temperature Boltzmann entropy drift vs exact `hard_min`).
- **Adversarial Stress-Test (`Stage-5B`: Leak-Free Directed Weighted Cyclic Dijkstra `W1=1, W2=2, W4=4` + reverse traps + `S-[NOISE]->G`, `stage5b_directed_dijkstra.json`):**
  - Open optimization instability: committed re-run stalled at `val_id 14.2% / 13.2%`, `ood_depth 0.0%` (`F1 56.3% / 55.2%`), `|r(d_fwd)| = 0.401` (`Ctrl-0`: `val_id 61.8%`, `ood_depth 0.9%`, `ood_extreme_ent 0.0%`), exposing strong sensitivity to initialization when `S-[NOISE]->G` shorts graph diameter to 1 at step 0.

## Testing & Reproducing Experiments

Install dependencies (`pip install -r requirements.txt`) and run the fast CPU mathematical-invariant & anti-cheat test suite:

```bash
pytest -q tests/test_invariants.py
```

Full GPU experiments require PyTorch with CUDA and `transformers` (plus locally cached `answerdotai/ModernBERT-base`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct` for Stages 3-4):

```bash
# Stage 1: Full 7-branch elimination
python run_stage1.py --only all

# Stage 2 & 2B: Prose & 3-body Horn logic kill-tests + Hollow-Cavity Factor Graph
python stage2_prose.py
python stage2_hyperlogic.py
python stage2_factor_graph.py

# Stage 3: Pretrained ModernBERT transfer & Cyclic Shortest-Path hidden field
python stage3_testA_pretrained_prose.py
python stage3_testB_latent_field.py

# Stage 4: Final surgical bolts
python stage4_bolt1_lyapunov_latent.py
python stage4_bolt2_qwen_cavity.py
python stage4_bolt2b_qwen3b_fixed.py

# Stage 5: Pure Path-B GreensTropicalCavity (100% OOD + 3-seed extreme unseen entities + directed Dijkstra stress test)
python stage5_greens_tropical.py
python stage5_verify_multiseed_extreme.py
python stage5b_directed_dijkstra.py
```
