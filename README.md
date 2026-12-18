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
  - `LyapunovLatentCavity` (`856K`, monotone tropical + contractive diffusion): **`85.0%` ID exact** (`26.5x` Transformer, `84.0%` stable at `T=64` with zero oscillation), while autonomous OOD-diameter exactness (`0.0%`) remains an open research problem.
- **Bolt #2b (100% Frozen `Qwen2.5-3B-Instruct` + `4,130`-param Linear 0-BPTT Energy, 10s training, ZERO sentence labels):**
  - `val_id`: **`98.4%`** exact (`sat 99.0%`, `unk 96.2%`).
  - `ood_depth_seen` (~250w deep cycles): **`94.8%`** exact (`T=32: 85.7% -> T=64: 94.8%`, `+9.1 pp` test-time scaling; vs `0.0%` for `ModernBERT`).
  - `multi_sol_unseen` (100% unseen English antonyms `ally/rival/enemies/partners/supports/opposes`, 0 anchors): **`90.0%`** full-graph exact (`97.7%` unseen edge sign, `98.2%` edge consistency; vs `0.0%-0.25%` before).
  - `ood_unseen_lex` (unseen antonyms + unseen anchors + `N=11..15` deep cycles): `97.5%` unseen edge sign, `77.2%` unseen anchor sign, **`27.1%`** full-episode exact (`0.0%` before).

### Stage 5: Pure Path-B Breakthrough — Autonomous OOD Hidden Fields (`GreensTropicalCavity`, ZERO LLM!)
- **`Cyclic-ShortestPath-Seq` (ZERO LLM, ZERO parser, ZERO distance labels, ZERO hardcoded `START`/`GOAL`/`LINK`):**
  - `StandardTransformer 4L` / `LoopedTransformer`: `3.2%` ID exact -> `0.0%` OOD exact.
  - **`GreensTropicalCavity` (`743K`, alpha-equivariant `[VAR]` abstraction + Green's-function point-source softmax + shared directed/transpose metric + scalar energy functional):**
    - **`val_id` (`L=3.98`):** **`100.00%`** (`1,500/1,500`).
    - **`ood_depth` (`L=8.58`, `T=12..64`):** **`100.00%`** (`1,500/1,500`, zero oscillation, `T=4: 0% -> T=8: 50.3% -> T=12..64: 100.0%`).
    - **3-Seed + Extreme OOD (`L=17.22`, `N=39.2`, 4.5x deeper, 100% UNSEEN entity IDs `24..63`):** **`100.00%` (`900/900` across ALL 3 independent seeds `42, 101, 202`!)** at the zero-temperature Tropical limit (`hard_min T=32`), autonomously discovering exact Bellman-Ford potentials **`|r(phi, d_S)| = 1.0000`** and **`|r(phi, d_G)| = 1.0000`** on every seed!
- **Adversarial Stress-Test (`Stage-5B`: Leak-Free Directed Weighted Cyclic Dijkstra `W1=1, W2=2, W4=4` + reverse traps + `S-[NOISE]->G`):**
  - `v2` autonomously discovered 1000x directed asymmetry (`0.25 vs 507.4`), blocked `NOISE` in both directions (`559.6 / 113.2`), ordered `W1 < W2 < W4`, hit `|r(phi, d_fwd)| = 0.9666` on unseen entities, and beat `StdTF 4L` `8x` on `ood_depth` (`7.2%` vs `0.9%`), while exposing an open `NULL`-slot collapse saddle (`v3`) when `S-[NOISE]->G` shorts diameter to 1 at step 0.

## Reproducing Experiments

Requires Python 3.10+, PyTorch with CUDA, and `transformers` (plus locally cached `answerdotai/ModernBERT-base`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct` for Stages 3-4).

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
