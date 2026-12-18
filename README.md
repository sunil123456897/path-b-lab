# Path B Lab: Non-Autoregressive & Energy-Based Reasoning Architectures

Controlled experimental laboratory testing 7 radical non-autoregressive / energy-based / local-learning neural architectures on a single NVIDIA RTX 5060 (8 GB VRAM), from fast Stage-1 elimination through Stage-7 cyclic dynamic knowledge editing and anti-background text encoders.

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
  - `Ctrl-0` (`StdTF 4L`): `val_id 61.8%`, `ood_depth 0.9%`, `ood_extreme_ent 0.0%` (local 0-hop probe OOD `1.3%`, unweighted BFS `0.0%`, undirected Dijkstra `0.0%`).
  - **`GreensTropicalGeneral` (`751K`, 3 deterministic seeds `42 / 101 / 202`, 2,000 steps each, ZERO LLM, ZERO weight/dir/dist labels):**
    - Solved the initialization saddle via learned-arity unary/binary factor separation, exact shift-gauge metric `w_fwd = exp(u - u_min) >= 1.0` (eliminates Boltzmann negative cycles), cosine-threshold entity binding, null-free amplitude-weighted entropy, and Phase-1 `softplus` -> step-400 continuous handoff to exact-zero `ReLU` + high-threshold Occam sweep.
    - `hard_min` (`T=32..64`): `val_id` **`95.5 / 100.0 / 100.0%`** (mean `98.50%`), `ood_depth` **`97.6 / 100.0 / 100.0%`** (mean **`99.20%`**, `110x` `Ctrl-0`), **`ood_extreme_ent` (100% unseen IDs `24..63`) `99.25 / 100.0 / 100.0%`** (mean **`99.75%`**, `1,197/1,200`), blocking `NOISE` (`1808..2000`) and reverse traps (`1982..2000`) on all 3 seeds (`|r_ext| = 0.944..0.977`).
    - *Epistemic caveat:* discovered active ratios are super-linear (`1 : 5.1..7.5 : 10.4..17.6` vs `1 : 2 : 4`) because an exact-Dijkstra audit confirms `(1, 7.03, 16.18)` gives wider BCE margin on `99.10%` of `train_id` and `100.0%` on all 3 eval splits (task-target identifiability, Chen Thm 6).

### Stage 6: Anti-Background Path-B Text Encoders (Chen 2026 Thms 1, 6, 7 & TANSAR 2026, ZERO Generative LLM!)
- **Controlled Slow-Topic ($\alpha=0.96$) vs Fast-Polarity ($\beta=0.80$, Bayes opt `90.0%`) from scratch (`stage6_antibg_text_pathb.json`, 2L RoPE, 0 LLM):**
  - `LeJEPA-SIGReg` (Chen Thm 1): captures slow topic (`94.60%`), fails fast polarity (`66.87%`, next-$B'$ `62.70%`).
  - `Cue-Residualized` (Chen Thm 7, **0 polarity labels**): **`100.00%`** polarity, **`89.63%`** next-$B'$ (matches `90.0%` Bayes opt).
  - `Fixed-Target` (Chen Thm 6): suppresses topic (`10.37%`), **`100.00%`** polarity, **`89.63%`** next-$B'$.
- **Real Unseen English Antonyms (`ally/rival/enemies/partners/supports/opposes`) on 149M NON-LLM `ModernBERT-base` (`20.7x` smaller than `Qwen2.5-3B`, ZERO generative LLM):**
  - `B1` (`Frozen MLM Raw`): `Lambda_K = 976.01`, `mu2 = 0.9533`, `antonym_cos = +0.9979`, `val_id 26.33%`, `multi_sol_unseen 0.50%`.
  - `B2` (`Frozen MLM + TANSAR Mean-Centring`): `Lambda_K` drops **`3.84x`** (`976.01 -> 253.93`), `mu2` drops **`2.93x`** (`0.9533 -> 0.3258`), `val_id` jumps `26.33% -> 46.50%` (`edge_sign 78.03% -> 93.96%`), **but unseen antonyms remain at chance (`edge 53.01%`, `multi_sol_unseen 0.25%`)**, proving centring cannot recover polarity collapsed by MLM.
  - **`B4a` (`Mean-Pooled Generic-NLI ModernBERT-base` on public SNLI+MNLI `all-nli`, `dev=82.6%`, ZERO ProseRel overlap + TANSAR Mean-Centring + `1,570`-param 0-BPTT Energy):** `val_id` **`96.50%`** (`edge/anc 100.0%`), `ood_depth_seen` **`89.00%`** (`T=32: 84.83% -> T=64: 89.00%`), `ood_unseen_lex` unseen `edge_sign` **`88.17%`** & unseen `anc_sign` **`100.00%`** (`+22.8 pp` over 20x larger `Qwen2.5-3B`!), `multi_sol_unseen` **`54.25%`** exact (**`108.5x`** vs MLM `0.50%`), ZERO LLM!
  - `B4b` (`3D NLI-logit Thm-6 bottleneck`, `40` params): `antonym_cos = -0.0507` (`partners/enemies = -0.804`, `supports/opposes = -0.750`; remaining failure mode is unseen double negation `"false that ... rival/ally"` at `+0.983`), `ood_unseen_lex 22.67%`, `multi_sol_unseen 41.50%`.

### Stage 7: Zero-Gradient Cyclic Dynamic Knowledge Editing + Clopper-Pearson Calibration (`stage7_cyclic_dynamic_editing.json`, ZERO LLM, ZERO Parser!)
- Directly overcomes the DAG-only & external-parser limitation of TANSAR (`arXiv:2611.12374v1`) across **700 strictly cyclic worlds** with **0 gradient steps**:
  - **Part A (`CavityFactorGraphEnergy`, `1.65M`, 300 cyclic English prose worlds `N=8..12`, `M=24`):**
    - `T0` pre-edit base exact: **`100.0%`** (`300/300`)
    - `T1` counterfactual anchor flip propagating around full cycle: **`100.0%`** (`stale_node_rate = 0.00%`)
    - `T2` stale-kept conflicting fact injection -> UNSAT detection: **`100.0%`** (`300/300`)
    - `T3` exact rollback (`Del`): **`100.0%`**, `max_logit_drift = 0.00e+00` (bit-exact!), median GPU latency **`68.28 ms`**.
  - **Part B (`GreensTropicalCavity`, `751K`, 400 cyclic shortest-path suites, ZERO LLM):**
    - `ood_depth` (`n=200`, `L: 8.56 -> del: 11.94 / cut: 5.59`): `T0 = 100.0%`, `T1_reroute = 100.0%`, `T2_shortcut = 100.0%`, `T3_rollback = 100.0%` (`drift = 0.0`, `stale = 0.0%`), **`11.44 ms`**.
    - `ood_extreme_unseen_ent` (`n=200`, **100% unseen IDs `24..63`**, `L: 17.16 -> del: 20.20 / cut: 11.61`): `T0 = 100.0%`, `T1_reroute = 100.0%`, `T2_shortcut = 100.0%`, `T3_rollback = 100.0%` (`drift = 0.0`, `stale = 0.0%`), **`15.21 ms`**.
  - **Clopper-Pearson Selective-Risk Gate (TANSAR Eq. 11, `N_cal=500`, `delta=0.05`, fixed `M=21` grid):** On `CavityFactorGraphEnergy` (`val_id base_err = 10.1%`, `ood_depth_seen = 16.9%`, `ood_unseen_syntax = 49.5%`), exact finite-sample Clopper-Pearson honestly **abstains (`tau=None, cov=0.000`)** at both `alpha=0.05` and `alpha=0.10`, exposing linear `sat_head` overconfidence on frustrated-cycle / `UNK` errors rather than issuing an invalid safety bound.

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

# Stage 5: Pure Path-B GreensTropicalCavity (100% OOD + 3-seed extreme unseen entities + 3-seed directed Dijkstra)
python stage5_greens_tropical.py
python stage5_verify_multiseed_extreme.py
python stage5b_directed_dijkstra.py

# Stage 6: Anti-background Path-B text encoders (Chen 2026 Thms 1/6/7 + TANSAR on 149M non-LLM ModernBERT)
python stage6_antibg_text_pathb.py

# Stage 7: Zero-gradient cyclic dynamic knowledge editing + Clopper-Pearson gate (0 LLM, 0 parser)
python stage7_cyclic_dynamic_editing.py
```
