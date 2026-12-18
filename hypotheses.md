# Path B Lab: Hypothesis Ledger (Stage-1 Full 7-Branch Elimination)

## Proof Rule (Stage 1: `DynaRel-Seq`)
- **Tier:** `strong` (controlled synthetic benchmark with exact symbolic oracle, verified 0% leakage via bag-of-tokens probe `0.466` ID / `0.498` OOD, shared `Conv1d(k=5)` + RoPE base where applicable, matched `90s` wall-clock training budget on NVIDIA RTX 5060 8.52 GB, identical supervised labels `node_labels` + `is_sat`).
- **Splits (`V_ent=24`):**
  - `train`: `60,000` episodes (`N in [3,10]`, `seed=1001`)
  - `val_id`: `2,000` episodes (`N in [6,10]`, `avg_max_hop=2.85`, `seed=2001`)
  - `ood_depth`: `2,000` episodes (`N in [14,20]`, pure deep rings/chains, `avg_max_hop=6.93`, `seed=3001`)
  - `multi_sol`: `1,000` unanchored 100%-SAT episodes (`N in [10,16]`, `seed=4001`)
- **Promotion Gate:** Beat `Ctrl-0`/`Ctrl-1` on `ood_depth` or `multi_sol` at matched `90s` wall-clock time AND demonstrate positive test-time compute scaling (`T -> 2T`). Otherwise mark `🔴` (refuted/killed).

## Complete Stage-1 Scoreboard (2026-12-18, 90s Wall-Clock on RTX 5060)

| Model | Params | Steps (90s) | ID `sat / node / ex / unk` | OOD-Depth `sat / node / ex / unk` | Multi-Sol `ex / edge` | Test-Time Scaling (`T -> 2T`) | Verdict |
|---|---:|---:|---|---|---|---|---|
| `Ctrl-0` (`StandardTransformer 4L`, BP) | 1.43M | 2,878 | `85.0 / 82.5 / 34.6 / 72.7%` | `51.2 / 48.8 / 0.3 / 45.0%` | `1.7 / 57.3%` | n/a | Baseline |
| `Ctrl-1` (`LoopedTransformer T=6`, BPTT) | 1.47M | 868 | `71.0 / 46.7 / 0.6 / 7.1%` | `51.6 / 39.4 / 0.0 / 21.1%` | `0.0 / 49.6%` | `T=6..18`: `0.0 -> 0.0%` | Baseline |
| **`Cand #1` (`Dyson-Attention Energy`, 0-BPTT)** | **1.73M** | **2,348** | **`92.0 / 99.1 / 97.9 / 95.4%`** | **`99.8 / 99.1 / 96.7 / 97.3%` (`T=128`)** | **`100.0 / 100.0%`** | **`OOD ex`: `62.0 -> 78.5 -> 91.9 -> 96.7%`** | **PROMOTE (`🟡 сигнал за`)** |
| **`Cand #5` (`OPF Multi-Energy`, 4 factors, 0-BPTT)** | **1.44M** | **2,182** | **`99.95 / 97.9 / 94.9 / 89.3%`** | **`97.8 / 94.2 / 84.1 / 71.8%` (`T=128`)** | **`98.8 / 99.9%` (`T=32`)** | **`OOD ex`: `56.5 -> 72.5 -> 80.6 -> 84.1%`** | **PROMOTE (`🟡 сигнал за`)** |
| `Cand #6` (`Good-View Text-JEPA + Loop`) | 2.36M | 1,542 | `83.5 / 59.7 / 7.2 / 27.0%` | `50.1 / 43.3 / 0.0 / 23.9%` | `0.3 / 51.5%` | `T=6..18`: `0.0 -> 0.0%` | **KILL (`🔴`, +13pp rep boost over `Ctrl-1` only)** |
| `Cand #3` (`Fixed-Point Looped Flow`) | 2.58M | 2,445 | `55.9 / 42.7 / 0.5 / 35.8%` | `50.1 / 37.7 / 0.0 / 39.1%` | `0.2 / 50.2%` | `T=8..32`: `0.0 -> 0.0%` | **KILL (`🔴`, K=3 interpolant SNR copy shortcut)** |
| `Cand #4` (`Uncertain Fast-Weight Unifier`) | 2.40M | 229 | `50.8 / 49.5 / 0.5 / 0.0%` | `49.3 / 47.7 / 0.0 / 0.0%` | `0.1 / 50.1%` | `T=6..24`: `0.0 -> 0.0%` | **KILL (`🔴`, 13x scan tax + parity stall)** |
| `Cand #7` (`Energy-NCA`, 0 global attn) | 1.47M | 607 | `49.7 / 40.7 / 0.7 / 0.0%` | `50.7 / 43.5 / 0.0 / 0.0%` | `0.1 / 49.2%` | `T=24..96`: `0.0 -> 0.0%` | **KILL (`🔴`, no long-range dynamic routing)** |
| `Cand #2B` (`Circular PC-ALM`, 0 global BP) | 1.09M | 651 | `49.8 / 39.8 / 0.2 / 0.0%` | `50.9 / 43.9 / 0.0 / 0.0%` | `0.1 / 49.7%` | `sweeps 4..16`: `0.0 -> 0.0%` | **KILL (`🔴`, 4.3x speed tax + parity stall)** |
| `Cand #2A` (`Circular PC`, 0 global BP) | 1.09M | 677 | `49.3 / 39.8 / 0.0 / 0.0%` | `49.6 / 43.6 / 0.0 / 0.0%` | `0.0 / 49.4%` | `sweeps 4..16`: `0.0 -> 0.0%` | **KILL (`🔴`, 4.3x speed tax + parity stall)** |

## Hypotheses Ledger

| ID | Hypothesis | Status | Basis | Next Gate |
|---|---|---|---|---|
| `B0` | `DynaRel-Seq` is leak-free and separates 1-pass `Ctrl-0` (`ID` strong, `OOD` collapses). | `🟢` | `2026-12-18`: `bag_probe = 0.466 / 0.498`; `Ctrl-0` drops `ID 85.0% -> OOD 51.2%` (`ex 34.6% -> 0.3%`). | Locked (`results/stage1_ctrl0_ctrl1_cand1.json`). |
| `B1` | `Cand #1` (`Dyson-Attention Energy`, 0-BPTT): dynamic Hamiltonian `(J(x), b(x))` + annealed relaxation solves OOD depth, UNSAT, UNK, and Multi-Sol. | `🟡 сигнал за` | `2026-12-18`: `OOD ex=96.7%`, `OOD sat=99.8%`, `OOD unk=97.3%`, `MS=100.0%` (`T=16..128` monotonic). | Stage-2 brutal kill-tests: variable-gap natural prose w/o `Conv1d`, $K$-state asymmetric + 3-body Horn hyperedges, hidden latent variables. |
| `B2` | `Cand #2` (`Circular PC` / `Circular PC-ALM`, 0 global BP): ballistic multipliers beat plain PC and `Ctrl-1`. | `🔴` | `2026-12-18`: Both dead at chance (`0.0% / 0.2%` ID exact, `0.0%` OOD, 4.3x slower step rate). | Shelved. |
| `B3` | `Cand #3` (`Fixed-Point Looped Flow`): continuous flow matching + FPF beats `Ctrl-1` on OOD & MS. | `🔴` | `2026-12-18`: `train loss -> 0.50` but eval from pure noise collapsed (`0.5%` ID ex, `0.0%` OOD, `0.2%` MS) due to `K=3` linear interpolant SNR copy shortcut (`results/stage1_cand3_cand4.json`). | Shelved (would require masked discrete diffusion or high-noise schedule, still faces global parity credit wall). |
| `B4` | `Cand #4` (`Uncertain Fast-Weight Unifier`): O(L) DeltaNet memory + variance-targeted relaxation matches/beats `Ctrl-1`. | `🔴` | `2026-12-18`: 13x slower scan in PyTorch (`229` steps/90s), `0.5%` ID ex, `0.0%` OOD (`results/stage1_cand3_cand4.json`). | Shelved. |
| `B5` | `Cand #5` (`OPF Multi-Energy`, 4 orthogonal factors, 0-BPTT): orthogonal factorized Hamiltonians improve chordal ID stability & multi-aspect OOD. | `🟡 сигнал за` | `2026-12-18`: Fixed `Cand #1`'s ID SAT gap (`92.0% -> 99.95%`, `1999/2000`!), `OOD ex=84.1%`, `MS=98.8%` with only `1.44M` params (`results/stage1_cand5_cand6_cand7.json`). Tradeoff: cross-factor coupling damped `OOD unk` (`71.8%` vs `97.3%` in `Cand #1`). | Merge best of `B1` + `B5` (multi-factor frustration readout + independent trajectory symmetry breaking) for Stage-2 stress-tests. |
| `B6` | `Cand #6` (`Good-View Text-JEPA + Loop`): two-view platonic latent alignment solves OOD reasoning. | `🔴` | `2026-12-18`: Real representation lift over `Ctrl-1` on ID (`sat 71.0 -> 83.5%`, `node 46.7 -> 59.7%`, `ex 0.6 -> 7.2%`), confirming Balestriero & LeCun's view theorem, **but** `0.0%` OOD ex and `0.3%` MS (`results/stage1_cand5_cand6_cand7.json`). | Shelved as standalone solver; keep Good-View auxiliary loss as optional add-on for Stage-2 prose encoder. |
| `B7` | `Cand #7` (`Energy-NCA`, 0 global attention): local asynchronous 1D cellular automaton handles shuffled sequences. | `🔴` | `2026-12-18`: `0.7%` ID ex, `0.0%` OOD, `T=24..96` flat (`results/stage1_cand5_cand6_cand7.json`). Local diffusion cannot route arbitrary distant shuffled tokens. | Shelved. |


---

## Stage 2: Brutal Kill-Tests on Stage-1 Winners (`Dyson-Attention Energy` / `OPF`)

### Kill-Test S2-1: `ProseRel-OOD` (Messy Variable-Gap English Prose, ZERO `Conv1d`, 120s on RTX 5060)
- **Setup:** 120-word vocab, gaps `1..11` tokens, double negations, dual-entity distractors (`"both A and B arrived at the station"`), held-out compositional OOD syntax + deeper graphs (`avg_len 120 -> 250`, `avg_hop 2.38 -> 5.27`), verified 0% BOW leakage (`0.533` ID / `0.477` OOD), 100% pure RoPE (no `Conv1d`).
- **Results (`results/stage2_s2_1_prose.json`):**

| Model | Params | Steps (120s) | `J-audit` (`edge / anc` ID -> OOD) | ID `sat / node / ex` | OOD Prose `sat / node / ex` | Multi-Sol `ex / edge` | Verdict |
|---|---:|---:|---|---|---|---|---|
| `Ctrl-0` (`PureRoPE StdTF 4L`, BP) | 1.40M | 3,237 | n/a | `70.1 / 49.4 / 3.1%` | `53.3 / 34.4 / 0.0%` | `0.4 / 49.3%` | Baseline |
| `S2-1A` (`Dyson-Energy`, pure RoPE, 0-BPTT) | 1.78M | 2,610 | `26.9% / 36.5%` -> `0.0% / 7.5%` | `51.0 / 47.5 / 1.1%` | `51.1 / 42.6 / 0.0%` | `0.6 / 49.0%` | **BROKEN (`🔴`)** |
| `S2-1B` (`Dyson + Good-View JEPA`, pure RoPE) | 1.78M | 1,936 | `26.2% / 16.0%` -> `0.7% / 0.5%` | `50.5 / 47.9 / 0.7%` | `49.6 / 43.2 / 0.0%` | `0.5 / 49.2%` | **BROKEN (`🔴`, JEPA did not rescue)** |

- **Root Cause (`S2-1`):** Summing bilinear `A_l * wp * A_r` across `120..250` raw prose tokens from scratch under 0-BPTT `PL` gets trapped in a 3rd-order saddle: it learns only short-gap (`gap 1..2`) templates (~27% of ID edges) and completely fails long-gap/double-negation syntax and OOD prose (`0.0%` edges).

### Kill-Test S2-2: `HyperLogic-OOD` ($K=3$ Asymmetric Horn + 3-Body Rules `IF A AND B THEN C` + Decoys, 90s)
- **Setup:** 3 states `{0, 1, 2}` + `UNK`, 72% 3-body conjunction rules + half-triggered decoy 3-body rules, matched SAT/UNSAT counts (`bow_sat 0.497 ID / 0.499 OOD`), OOD deduction depth `5.02 -> 10.48`. Shared `Conv1d(k=5)` + RoPE backbone.
- **Results (`results/stage2_s2_2_hyperlogic.json`):**

| Model | Params | Steps (90s) | ID `sat / node / det / unk / ex` | OOD `sat / node / det / unk / ex` | Scaling `T=16->64` | Verdict |
|---|---:|---:|---|---|---|---|
| **`Ctrl-0`** (`HyperStdTF 4L`, BP) | **1.43M** | **2,271** | **`90.3 / 95.7 / 96.2 / 94.0 / 62.3%`** | **`77.5 / 84.2 / 81.5 / 95.3 / 6.3%`** | n/a | **WINNER** |
| `S2-2A` (`Pairwise KxK Potts Dyson`, 0-BPTT) | 1.67M | 2,159 | `60.7 / 92.1 / 90.7 / 97.2 / 44.3%` | `56.5 / 81.9 / 78.4 / 96.1 / 5.2%` | `+0.0%` flat | **LOST to `Ctrl-0` (`🔴`)** |
| `S2-2B` (`Hypergraph Dyson` + 3-body CP, 0-BPTT) | 1.88M | 1,477 | `55.9 / 87.5 / 85.1 / 96.2 / 32.0%` | `53.3 / 77.0 / 72.4 / 96.2 / 2.7%` | `+0.0%` flat | **LOST to `Ctrl-0` & `S2-2A` (`🔴`)** |

- **Root Cause (`S2-2`):** Outside pure symmetric XOR/parity, (1) 0-BPTT `PL` lets the encoder shortcut directly into `b_i` and learns spurious backward correlations instead of clean causal deduction chains (`T=16->64` gave `+0.0%`), and (2) 3-body CP hyperedges (`A1 * A2 * A3 * alpha`) worsen optimization via a 4th-order saddle (`32.0%` vs `44.3%` pairwise vs `62.3%` standard Transformer).


---

## Stage 2B: Hollow-Cavity Bipartite Factor-Graph Energy (`CavityFactorGraphEnergy`, 0-BPTT, ZERO `Conv1d`)

- **Mechanism ([stage2_factor_graph.py](stage2_factor_graph.py)):**
  1. Clause-isolated 3-layer pure RoPE encoder (splits at `.` / `[SEP]`, zero cross-clause leak, exact story-length invariance).
  2. Tied shared-embedding cosine entity binding + learnable null slot (zero hardcoded IDs, zero parser, eliminates 3rd/4th-order saddles).
  3. **Hollow Cavity Cross-Attention** (masks self & same-entity tokens -> exact cavity message $m_{c \to i}(p_{-i})$ in 1 single 0-BPTT pass, zero self-leakage, exact train/test `obs` match).
  4. 2-Phase training: 85% pure fast 0-BPTT factor training + 15% detached readout head calibration.

### S2-1 (`ProseRel-OOD`, 120s, ZERO `Conv1d`, 1.65M params, `results/stage2_cavity_factor_graph.json`)

| Model | ID `sat / node / det / unk / ex` | OOD Unseen-Phrasing + Depth `sat / node / ex` | Multi-Sol (unseen phrasing) |
|---|---:|---:|---:|
| `Ctrl-0` (`PureRoPE StdTF 4L`, BP) | `70.1 / 49.4 / - / 10.7 / 3.1%` | `53.3 / 34.4 / 0.0%` | `0.4%` |
| Old `S2-1A` (`Dyson-Energy`) | `51.0 / 47.5 / - / 0.0 / 1.1%` | `51.1 / 42.6 / 0.0%` | `0.6%` |
| **`CavityFactorGraphEnergy` (0-BPTT)** | **`90.9 / 86.0 / 100.0 / 0.0 / 72.9%`** | `50.7 / 42.9 / 0.0%` | `0.1%` |

- **Verdict on S2-1 (`🟡 сильный прорыв на ID + чёткая граница`):** On messy variable-gap English prose (double negations + dual-entity distractors, ZERO `Conv1d`), `CavityFactorGraphEnergy` jumped **`1.1% -> 72.9%` ID exact** (`23.5x` vs `Ctrl-0`), hitting **`100.0%` accuracy on ALL determined entities (`det_acc = 1.0000`)** and `90.9%` SAT!
- **Two honest gaps exposed:** (1) `unk_acc = 0.0%` because Phase-2 calibration only executed `33` steps in 18s (slow `M=8` trajectories); (2) `OOD_Prose = 0.0%` and `MS = 0.1%` both used `use_ood_templates=True` (3 completely unseen English syntax patterns) - a 1.6M model trained from scratch on 7 templates cannot generalize zero-shot to unseen English grammar (needs either pretrained language encoder or diverse corpus!).

### S2-2 (`HyperLogic-OOD`: $K=3$ Asymmetric + 3-Body Horn `IF A AND B THEN C`, depth `5.0 -> 10.5`, 90s, ZERO `Conv1d`)

| Model | Params | ID `sat / node / det / unk / ex` | **OOD (depth 10.5!) `sat / node / det / unk / ex`** |
|---|---:|---|---|
| `Ctrl-0` (`HyperStdTF 4L`, BP + `Conv5`) | 1.43M | `90.3 / 95.7 / 96.2 / 94.0 / 62.3%` | `77.5 / 84.2 / 81.5 / 95.3 / 6.3%` |
| Old `S2-2A` (`Pairwise KxK Potts`) | 1.67M | `60.7 / 92.1 / 90.7 / 97.2 / 44.3%` | `56.5 / 81.9 / 78.4 / 96.1 / 5.2%` |
| Old `S2-2B` (`Hypergraph CP 3-body`) | 1.88M | `55.9 / 87.5 / 85.1 / 96.2 / 32.0%` | `53.3 / 77.0 / 72.4 / 96.2 / 2.7%` |
| **`CavityFactorGraphEnergy` (0-BPTT, ZERO `Conv5`)** | **1.63M** | **`97.7 / 98.9 / 99.5 / 97.0 / 89.2%`** | **`93.8 / 98.8 / 99.1 / 97.5 / 76.7%` (`T=64`)** |

- **Verdict on S2-2 (`🟢 ПОДТВЕРЖДЕНО`):** Complete breakthrough beyond binary pairwise Ising! Without `Conv1d`, without BPTT, and without any parser, `CavityFactorGraphEnergy` crushed `Ctrl-0` on OOD depth-10.5 3-body Horn logic (**`76.7%` vs `6.3%` exact — `12.2x` higher!**, **`99.1%` vs `81.5%` OOD `det_acc`**, **`93.8%` vs `77.5%` OOD SAT**, **`97.5%` OOD UNK**), with clean scaling `T=8 (74.2%) -> T=16 (76.6%) -> T=64 (76.7%)`.


---

## Stage 3: Pretrained Natural Language Transfer (Test A) & Autonomous Hidden Fields (Test B)

### Test A: `Pretrained ModernBERT + 0-BPTT Hollow-Cavity` vs `Full-Doc ModernBERT` (`results/stage3_testA_pretrained_prose.json`, 120s)

| Model | Trainable Params | `val_id` (`sat / det / unk / ex`) | `ood_depth_seen` ~250w (`sat / det / unk / ex`) | `ood_unseen_lex` (`ally/rival/enemies`) | `multi_sol_unseen` |
|---|---:|---|---|---|---|
| `Ctrl-MB` (`Full-Doc ModernBERT`, top-2 unfrozen) | 10.03M | `53.5 / 50.7 / 0.6 / 2.2%` | `51.0 / 42.1 / 12.7 / 0.0%` | `51.7 / 43.9 / 0.0%` | `0.0%` |
| **`TestA-Scratch`** (`CavityFactorGraph` from scratch, fast calib) | **1.65M** | **`89.2 / 100.0 / 83.4 / 75.4%`** | **`80.8 / 100.0 / 64.8 / 66.9%`** | `51.0 / 11.4 / 0.0%` | `1.0%` |
| **`TestA-MB-Cavity`** (**100% FROZEN** per-sent `ModernBERT` + 0-BPTT Cavity) | **1.09M** | **`96.5 / 100.0 / 55.9 / 77.9%` (`T=16/64`)** | **`89.5 / 97.5 / 48.7 / 60.1%` (`T=16/64`)** | `51.3 / 18.9 / 0.0%` | `0.3%` |

- **Verdict on Test A:**
  - **OOD Length/Depth on Prose (`🟢`):** Proved cleanly! Both from-scratch (`det=100.0%, ex=66.9%`) and frozen-ModernBERT Cavity (`sat=89.5%, det=97.5%, ex=60.1%`) crushed full-doc 149M `ModernBERT-base` (`ex=0.0%`).
  - **Zero-Shot Unseen Antonyms (`🔴`):** Even 100% frozen MLM `ModernBERT-base` scored `0.0%` on unseen `ally`/`rival`/`enemies` when adapter only trained on 7 templates (MLMs map antonyms in identical frames to nearby vectors -> requires NLI/instruction embeddings or diverse training paraphrases).

### Test B: `Cyclic-ShortestPath-Seq` — CRAM's Open Hidden-Variable Wall (`results/stage3_testB_latent_field.json`, 90s, `ID L=3.98 -> OOD L=8.58`)

| Model | Params | Steps (90s) | ID (`acc / F1 / exact`) | OOD `L=8.58` (`acc / F1 / exact`) | Scaling (`T=8..48`) |
|---|---:|---:|---|---|---|
| `Ctrl-0` (`StdTF 4L`, BP) | 1.38M | 2,128 | `81.4 / 73.2 / 3.2%` | `67.8 / 46.3 / 0.0%` | n/a |
| `Ctrl-1` (`LoopedTF T=6`, BPTT) | 1.39M | 623 | `81.5 / 73.3 / 3.4%` | `68.5 / 44.2 / 0.0%` | `T=6..18`: `0.0 -> 0.0%` |
| `TestB-ObsOnly` (0-BPTT, binary `on_path` only) | 1.29M | 1,648 | `76.1 / 64.8 / 15.3%` | `63.3 / 38.3 / 0.0%` | `T=16..32`: `0.0 -> 0.0%` |
| **`TestB-LatentCavity`** (`z_i in R^16`, `sum+max` Cavity, **NO `z_G` / NO dist labels**) | **1.30M** | **610** | **`93.5 / 92.2 / 71.1%` (`T=12/20`)** | **`75.2 / 69.2 / 1.7%` (`T=12..32`)** | **`OOD F1`: `55.4 -> 58.2 -> 64.6 -> 69.2%` -> `T=48: 44.4%` (limit-cycle oscillation!)** |

- **Verdict on Test B (`🟡 сильный сигнал за + найден точный дефект динамики`):**
  - Confirmed CRAM's exact theorem (`TestB-ObsOnly = 0.0%` OOD, `Ctrl-0/1 = 3.2%/3.4%` ID & `0.0%` OOD).
  - **`TestB-LatentCavity` autonomously invented a non-local hidden wave field inside `z_i in R^16` in just 610 steps (`ID exact: 3.2% -> 71.1%`, `22x` over `Ctrl-0`!; `OOD F1: 46.3% -> 69.2%`, `+22.9 pp`!)** without hardcoded `z_G` or distance supervision.
  - **Exact failure mode blocking OOD exact (`1.7%`):** unconstrained `z_norm(z + g*tanh(dz))` drifts into a limit-cycle oscillation beyond `T=32` (`T=48` drops `OOD F1 69.2 -> 44.4%`, `ID ex 71.1 -> 57.6%`). Needs contractive / monotone Lyapunov-stable latent dynamics (e.g., monotone potential or learned convex energy step) so waves converge cleanly instead of oscillating past the goal.


---

## Stage 4: Final Surgical Bolts (Lyapunov Dynamics & Frozen Semantic LLM + 0-BPTT Energy)

### Bolt #1 & #1b: Lyapunov-Stable Latent Cavity on `Cyclic-ShortestPath-Seq` (`ID L=3.98 -> OOD L=8.58`, 90s)
- **Files:** [stage4_bolt1_lyapunov_latent.py](stage4_bolt1_lyapunov_latent.py), [stage4_bolt1_lyapunov.json](results/stage4_bolt1_lyapunov.json) *(archived `v1` log prior to updating `stage4_bolt1_lyapunov_latent.py` in-place to `v1b`; both superseded by Stage 5 `GreensTropicalCavity`)*, [stage4_bolt1b_scale_equiv.json](results/stage4_bolt1b_scale_equiv.json).

| Model | Params | Steps (90s) | ID best (`acc / F1 / exact`) | ID at `T=64` | OOD `L=8.58` (`acc / F1 / exact`) | Stability `T=16..64` | Verdict |
|---|---:|---:|---|---|---|---|---|
| `Ctrl-0` (`StdTF 4L`, BP) | 1.38M | 2,128 | `81.4 / 73.2 / 3.2%` | n/a | `67.8 / 46.3 / 0.0%` | n/a | Baseline |
| `TestB-LatentCavity` (Stage 3) | 1.30M | 610 | `93.5 / 92.2 / 71.1%` | `T=48: 57.6%` | `75.2 / 69.2 / 1.7%` | Oscillates (`OOD F1 -> 44.4%`) | Baseline |
| **`Bolt #1`** (`LyapunovLatentCavity`, tropical + diffusion) | **856K** | **614** | **`97.6 / 97.1 / 85.0%` (`T=16`)** | **`84.0%`** | `70.0 / 64.0 / 0.0%` | **Zero oscillation (`63.9->64.0%`)** | **`🟡` (ID + stability solved; OOD exact still `0.0%`)** |
| `Bolt #1b` (`ScaleEquivariantLyapunovCavity`, hard max + shift-inv log readout) | 855K | 725 | `93.7 / 92.3 / 63.9%` (`T=8`) | `55.1%` | `71.0 / 59.0 / 0.0%` | Stable (`58.1->57.6%`) | **`🔴` (hard `torch.maximum` starved early gradient; paused per Stop-Crank)** |

- **Verdict on Bolt #1 (`🟡 частично подтверждено / открытая стена OOD-диаметра`):**
  - Monotone tropical + contractive diffusion completely eliminated `T=48..64` oscillation and boosted cyclic shortest-path **ID exact** to **`85.0%`** (**`26.5x`** over `Ctrl-0` `3.2%`, `84.0%` rock-solid at `T=64`), STILL using **ZERO distance labels** and **ZERO hardcoded START/GOAL/LINK**.
  - **Open research wall (`OOD exact = 0.0%` at `L=8.58`):** Without distance supervision, raw-amplitude readout (`v1`) overfits ID hop decay, while hard `torch.maximum` (`v2`) blocks early gradients through `trans_trop`. Solving autonomous OOD-diameter wave discovery cleanly likely requires smooth log-space LogSumExp Bellman updates (not hard `max`). Stopped after 2 attempts per Stop-Crank.

### Bolt #2 & #2b: Frozen Semantic LLM (`Qwen2.5`) + Ultra-Compact 0-BPTT Factor-Graph Energy on Unseen English Antonyms
- **Files:** [stage4_bolt2_qwen_cavity.py](stage4_bolt2_qwen_cavity.py), [stage4_bolt2_qwen_unseen_prose.json](results/stage4_bolt2_qwen_unseen_prose.json), [stage4_bolt2b_qwen3b_fixed.py](stage4_bolt2b_qwen3b_fixed.py), [stage4_bolt2b_qwen3b_unseen_prose.json](results/stage4_bolt2b_qwen3b_unseen_prose.json).
- **Strict Protocol & Methodological Caveats:** 100% **FROZEN** `Qwen2.5-Instruct`, 100% raw unmodified English sentences (original names), ZERO unseen words (`ally`, `rival`, `enemies`, `partners`, `badge`, `squad`, `untrue`) in prompts, **ZERO sentence-level labels** (linear head trained strictly from episode-level `node_labels` via 0-BPTT Pseudolikelihood).
  - **Full wall-clock timing (`Bolt #2b`):** `137.3s` one-time frozen `Qwen2.5-3B-Instruct` encoding of `17,745` unique `(arity, raw_sentence)` pairs + `10.0s` linear head training = **`147.3s` total** (not just `10s`).
  - **Entity binding note:** `M[c, i]` in Bolt #2/#2b uses exact token string-matching against each episode's input query entity list `ep.names` (unlike `TestA-Scratch` and `TestA-MB-Cavity`, which use differentiable tied-cosine binding).
  - **Confounders & open baselines:** Bolt #2b changed 3 factors together vs Bolt #2 v1 (`1.5B -> 3B`, arity-matched prompt, and `w_unary`/centering fix); a direct `Qwen2.5-3B-Instruct` zero-shot CoT/NLI baseline on `ProseRel-OOD` remains open for future comparison.

| Model | Trainable Params | `val_id` (`sat / det / unk / ex`) | `ood_depth_seen` ~250w (`sat / det / unk / ex`) | `ood_unseen_lex` `ally/rival/enemies` (`edge / anc / sat / ex`) | `multi_sol_unseen` 0-anchor unseen (`edge / ms_ex / ms_edge`) |
|---|---:|---|---|---|---|
| `Ctrl-MB` (Full-Doc `ModernBERT`, top-2 unfrozen) | 10,034,693 | `53.5 / 50.7 / 0.6 / 2.2%` | `51.0 / 42.1 / 12.7 / 0.0%` | `- / - / 51.7 / 0.0%` | `- / 0.0% / 50.1%` |
| `TestA-Scratch` (`CavityFactorGraph` from scratch) | 1,648,547 | `89.2 / 100.0 / 83.4 / 75.4%` | `80.8 / 100.0 / 64.8 / 66.9%` | `- / - / 51.0 / 0.0%` | `- / 1.0% / 51.2%` |
| `TestA-MB-Cavity` (Frozen `ModernBERT` + Cavity) | 1,085,027 | `96.5 / 100.0 / 55.9 / 77.9%` | `89.5 / 97.5 / 48.7 / 60.1%` | `- / - / 51.3 / 0.0%` | `- / 0.25% / 50.9%` |
| `Bolt #2 v1` (Frozen `Qwen2.5-1.5B` `semantic_prompt`, anchor bug) | 3,106 | `77.0 / 79.5 / 0.0 / 38.9%` | `64.2 / 73.0 / 0.0 / 19.5%` | `75.7 / 56.3 / 51.5 / 9.0%` | `76.3 / 44.5% / 88.1%` |
| **`Bolt #2b`** (**100% Frozen `Qwen2.5-3B` + Linear 0-BPTT Energy, 10s train**) | **4,130 (`0.00013%`)** | **`99.0 / 99.6 / 96.2 / 98.4%`** | **`96.2 / 97.5 / 98.2 / 94.8%`** (`T=32->64: 85.7->94.8%`!) | **`97.5 / 77.2 / 54.5 / 27.1%`** (`T=32->64: 23.5->27.1%`) | **`97.7 / 90.0% / 98.2%`** (`T=32`, `89.25%` at `T=64`) |

- **Verdict on Bolt #2b (`🟢 ПРОРЫВ ПОДТВЕРЖДЁН`):**
  1. **Zero-shot unseen-antonym transfer solved (`0.0% -> 90.0%` on `multi_sol_unseen`, `97.5-97.7%` unseen edge sign accuracy):** Replacing MLM `ModernBERT` + 1.09M adapter with a **100% frozen semantic LLM (`Qwen2.5-3B-Instruct`)** + a **`4,130`-parameter linear 0-BPTT energy head** (`0.00013%` trainable, `10.0s` training, ZERO sentence labels!) eliminated template overfitting and transferred zero-shot to unseen English antonyms & double negations (`ally`, `rival`, `enemies`, `partners`, `supports`, `opposes`).
  2. **Massive prose OOD depth & test-time scaling:** `val_id` hit **`98.4%`** exact (`sat 99.0%`, `unk 96.2%`); `ood_depth_seen` (~250-word deep cycles) hit **`94.8%`** exact (vs `0.0%` for 10M-trainable full-doc `ModernBERT`) with **`+9.1 pp`** pure test-time energy scaling (`T=32: 85.7% -> T=64: 94.8%`).
  3. **Honest remaining limit on `ood_unseen_lex` (`27.1%` exact despite `97.5%` edge sign):** On 13-node `SAT/UNSAT` cycles with unseen distractors and unseen unary anchors, small per-clause errors compound multiplicatively (`(0.938)^13` strong-edge rate x `77.2%` unseen unary anchor x `1.62%` unseen distractor chord rate -> flips parity on odd/even cycles). This quantifies the exact precision bar needed for arbitrary unseen-vocabulary global `SAT/UNSAT` certification.

---

## Final Campaign Verdict (`path_b_lab`, 25+ Runs on RTX 5060)
- **What FAILED (`🔴`):** Every pure end-to-end / local-learning architecture trying to learn global multi-hop reasoning through final-label gradients (`StandardTransformer`, `LoopedTransformer`, `Circular PC`, `Circular PC-ALM`, `Fixed-Point Looped Flow`, `Fast-Weight Unifier`, `Good-View Text-JEPA`, `Energy-NCA`, global bilinear `Dyson-Attention` on messy prose, `3-Body CP` hyperedges, and MLM `ModernBERT` for unseen antonyms).
- **What GENUINELY WORKED (`🟢`):** **Neuro-Physical Factor-Graph Energy Architecture**:
  1. **From scratch (`CavityFactorGraphEnergy`, `1.63M`, 0-BPTT, ZERO `Conv1d`, ZERO parser):** Clause-isolated RoPE + tied cosine entity binding + **Hollow-Cavity Cross-Attention** solves OOD depth-10.5 $K=3$ asymmetric 3-body Horn logic (**`76.7%` vs `6.3%`** Transformer, `12.2x`) and messy prose OOD depth (**`66.9%` vs `0.0%`** ModernBERT).
  2. **Zero-shot natural language (`Frozen Semantic LLM + 4K-param 0-BPTT Energy`):** Decoupling language understanding (100% frozen `Qwen2.5-3B-Instruct`, zero catastrophic forgetting) from global constraint solving (4,130-param 0-BPTT Hamiltonian compilation + annealed Ising relaxation) achieves **`98.4%` ID**, **`94.8%` OOD-depth**, **`90.0%` zero-shot unseen-antonym multi-solution** (`97.7%` unseen edge sign), and **`+9.1 pp`** test-time compute scaling in **10 seconds of training** on a single RTX 5060.
  3. **Pure Path-B Autonomous Hidden Fields (`🟢` - SOLVED in Stage 5 & 5B!):** `GreensTropicalCavity` (`743K`, ZERO LLM, ZERO distance labels, ZERO hardcoded tokens) completely broke Bolt #1's OOD wall: **`100.00%` (`900/900`, 3/3 seeds)** on 4.5x deeper 39-node cyclic graphs with 100% unseen entity IDs `24..63`, and its generalized directed weighted sibling `GreensTropicalGeneral` (`751K`, Stage 5B) solved leak-free directed weighted cyclic Dijkstra + reverse traps + `S-[NOISE]->G` across **3/3 seeds** (`99.20%` `ood_depth`, `99.75%` `ood_extreme_ent`, `110x` Transformer).
  4. **Anti-Background Non-LLM Text & Zero-Gradient Cyclic Editing (`🟢` - Stages 6 & 7):** Verified Chen (2026) Thms 1/6/7 and TANSAR (2026) Thms 1/3 without any generative LLM (`108.5x` unseen-antonym lift on 149M `ModernBERT-base` via generic `SNLI+MNLI` NLI + TANSAR centring; `100.0%` unseen anchor sign), and demonstrated **`100.0%`** zero-gradient cyclic counterfactual editing, conflict detection, and bit-exact rollback (`0.00e+00` drift, `11-68 ms`) across 700 cyclic worlds.


---

## Stage 5: Pure Path-B Breakthrough — Autonomous OOD Hidden-Field Discovery (`GreensTropicalCavity`, ZERO LLM!)

Directly solved Stage-4 Bolt #1's open wall (`0.0%` OOD exact on cyclic shortest paths without distance labels) via systematic forensic ablation (`v1 -> v5 -> GreensTropicalCavity`):

### Architectural Principle ([stage5_greens_tropical.py](stage5_greens_tropical.py), `743K` params, ZERO LLM, ZERO parser, ZERO distance labels, ZERO hardcoded `START`/`GOAL`/`LINK`)
1. **Alpha-Equivariant Variable Abstraction (`(1 - p_ent)*e_tok + p_ent*e_VAR`):** Tied cosine entity binding replaces bound entity embeddings with a single learnable `[VAR]` slot while preserving directed word order via RoPE -> exact permutation equivariance over entity names AND zero-shot generalization to **100% unseen entity token IDs** (`24..63`).
2. **Green's-Function Point-Source Softmax (+ NULL slot) + Entropy Regularization:** Each potential channel $k$ competes over all entity mentions in the episode (+ 1 NULL slot), producing unbounded point-source potentials $E_{\text{src}} = -\tau \log p_{\text{src}}$ (`0.0` at its discovered source, `~350+` elsewhere -> `200+`-hop OOD horizon; prevents `START` and `GOAL` from collapsing into `min(dS, dG)`).
3. **Shared Directed Metric Tensor + Exact Transpose:** Compiles ONE positive traversal energy $w_{\text{fwd}}(c, m \to l) \ge 1.0$ + open-edge log-barrier; channels `0..K/2-1` propagate along $w_{\text{fwd}}$, channels `K/2..K-1` propagate along exact transpose $w_{\text{bwd}} = w_{\text{fwd}}^\top$ -> matched physical units for forward/backward waves + guaranteed Lyapunov convergence (zero oscillation at `T = 64..1000`).
4. **Pure Scalar Energy Functional (`R = 1`, ZERO MLP shortcut):** $E(i) = \sum_k \alpha_k \phi_k(i)$ ($\alpha_k \ge 0$), $\text{logit}_i = b_0 - (E(i) - \min_j E(j))$. Trained at annealed finite temperature ($\beta: 2 \to 16$ Helmholtz LogSumExp), evaluated at zero-temperature Tropical limit (`hard_min`, $\beta \to \infty$, zero Boltzmann degree-entropy accumulation).

### 5A. `Cyclic-ShortestPath-Seq` & 3-Seed + Extreme Unseen-Entity OOD Verification
- **Files:** [stage5_greens_tropical.py](stage5_greens_tropical.py) ([stage5_greens_tropical_sp.json](results/stage5_greens_tropical_sp.json)), [stage5_verify_multiseed_extreme.py](stage5_verify_multiseed_extreme.py) ([stage5_multiseed_extreme_unseen.json](results/stage5_multiseed_extreme_unseen.json)), ablation trace [stage5_tropical_cavity.py](stage5_tropical_cavity.py) ([v1](results/stage5_tropical_cavity_sp.json), [v3](results/stage5_tropical_cavity_v3_sp.json), [v4](results/stage5_tropical_cavity_v4_sp.json)).

| Model | Params | ID `L=3.98` exact | OOD `L=8.58` exact (`T=12..64`) | **Extreme OOD `L=17.22, N=39.2`, 100% UNSEEN IDs `24..63`** | Discovered Fields (`|r(dS)| / |r(dG)|` on OOD) | Verdict |
|---|---:|---|---|---|---|---|
| `Ctrl-0` (`StdTF 4L`, BP) | 1.38M | `3.2%` | `0.0%` | `0.0%` | n/a | Baseline |
| `Ctrl-1` (`LoopedTF T=6`, BPTT) | 1.39M | `3.4%` | `0.0%` | n/a | n/a | Baseline |
| `TestB-ObsOnly` (0-BPTT) | 1.29M | `15.3%` | `0.0%` | n/a | n/a | CRAM wall |
| `Bolt #1` (`LyapunovLatentCavity`) | 856K | `85.0%` | `0.0%` | n/a | n/a | ID only |
| **`GreensTropicalCavity` (90s, seed 42)** | **743K** | **`100.00%` (`1500/1500`)** | **`100.00%` (`1500/1500`, soft & hard!)** | n/a | **`1.0000 / 1.0000`** (`sum(alpha_S)=sum(alpha_G)=1.9267`!) | **`🟢 ПРОРЫВ ПОДТВЕРЖДЁН`** |
| **`GreensTropicalCavity` (3 seeds `42/101/202`, 1200 deterministic steps, ~75s each)** | **751K** | **`100.0 / 100.0 / 100.0%`** (soft & hard) | **`hard`: `100.0 / 100.0 / 100.0%`** (`3000/3000`); `soft`: `100.0 / 56.6 / 61.5%` | **`hard T=32..64`: `100.0 / 100.0 / 100.0%` (`900/900`!!)**; `soft`: `100.0 / 0.0 / 0.0%` | **`1.0000 / 1.0000` (all 3 seeds!)** | **`🟢 3/3 SEEDS 100% EXACT`** |

- **Key Physical Insight (`soft` vs `hard_min`):** Training at annealed finite $\beta: 2 \to 16$ (with deterministic step-based schedule + delayed entropy warmup after step 150) prevents dead-max gradient starvation and wall-clock jitter, while evaluating at the zero-temperature Tropical limit (`hard_min`, $\beta \to \infty$) eliminates finite-temperature Boltzmann degree-entropy drift over 17+ hops, giving **`100.00%` across ALL 3 independent seeds on EVERY split (`3,000/3,000` `val_id`, `3,000/3,000` `ood_depth`, and `900/900` `ood_extreme_ent` with 4.5x depth and 100% unseen entity IDs `24..63`; `T=16: 32.3% -> T=32..64: 100.0%`!)**.

### 5B. Adversarial Stress-Test: Leak-Free Directed Weighted Cyclic Dijkstra (`W1=1, W2=2, W4=4` + Reverse Traps + `S-[NOISE]->G`)
- **Files:** [stage5b_directed_dijkstra.py](stage5b_directed_dijkstra.py), [stage5b_directed_dijkstra.json](results/stage5b_directed_dijkstra.json).
- **Anti-Cheat Audit:** Directed unweighted BFS exact = `0.00%`, Undirected weighted Dijkstra exact = `0.00%`, 0-hop local edge probe exact = `18.8%` ID / `1.3%` OOD.
- **Root-Cause Architectural Fix (`GreensTropicalGeneral`, `750,643` params, ZERO LLM, ZERO hardcoded token IDs, ZERO weight/direction/distance labels):**
  1. **Learned-Arity Factor Separation:** Splits unary boundary clauses (`0.5 < sum(p_ent) < 1.5`) from binary metric clauses (`>= 1.5`) strictly via learned cosine binding `A` (prevents `S-[NOISE]->G` from hijacking `src_net`).
  2. **Exact Shift-Gauge Metric (`w_fwd = exp(smooth_cap(u - u_min)) in [1.0, 2000.0]`):** Enforces `w >= 1.0 > ln(deg)/beta` by construction, mathematically eliminating Boltzmann negative-cycle collapse and step-1 bias avalanche.
  3. **Cosine-Threshold Binding + Null-Free Amplitude-Weighted Entropy:** Prevents `bind_null > bind_scale` (`log_A` smuggling) and `NULL`-slot entropy evasion.
  4. **Two-Phase Exact Pruning:** Phase-1 `softplus(4*raw_alpha)/4` (steps `1..400`, prevents dead-ReLU) with continuous handoff at step `400` to exact-zero `F.relu(raw_alpha)` (`weight_decay=0.0`), Phase-3 soft adjoint balance, and high-threshold Occam sweep (`steps 600..1400`).
- **3-Seed Deterministic Verification (`42 / 101 / 202`, 2,000 steps / ~144s per seed, `results/stage5b_directed_dijkstra.json`):**

| Model / Seed | `val_id` (`hard_min T=32..64`) | `ood_depth` (`hard_min T=32..64`) | `ood_extreme_ent` (100% unseen IDs `24..63`) | Discovered Metric (`active`: `W1 / W2 / W4`, `NOISE`, `blocked_dir`) | `|r_ext|` (`dFwd / dBwd`) |
|---|---:|---:|---:|---|---|
| `Ctrl-0` (`StdTF 4L`, 1.39M, 90s) | `61.80%` | `0.90%` (`F1 64.1%`) | `0.00%` (`F1 0.25%`) | n/a | n/a |
| `GreensTropicalGeneral` Seed `42` | `95.50%` (`F1 99.42%`) | `97.60%` (`F1 99.80%`) | `99.25%` (`397/400`) | `fwd`: `1.00 / 7.51 / 17.60`, `NOISE 1999.6`, `rev 1982..2000` | `0.9534 / 0.9440` |
| `GreensTropicalGeneral` Seed `101` | **`100.00%`** | **`100.00%`** | **`100.00%`** (`400/400`) | `rev`: `1.00 / 5.12 / 10.42`, `NOISE 1965..1970`, `fwd 1986..1999` | `0.9772 / 0.9733` |
| `GreensTropicalGeneral` Seed `202` | **`100.00%`** | **`100.00%`** | **`100.00%`** (`400/400`) | `rev`: `1.00 / 6.77 / 12.96`, `NOISE 1808..1892`, `fwd 1989..1999` | `0.9728 / 0.9678` |
| **3-Seed Mean (`hard_min T=32..64`)** | **`98.50%`** (`2955/3000`) | **`99.20%`** (`2976/3000`, **`110x` Ctrl-0**) | **`99.75%`** (`1197/1200`) | All 3 seeds block `NOISE` + reverse traps & strictly order `W1 < W2 < W4` | `0.968 / 0.962` |

- **Verdict on 5B (`🟢 3/3 SEEDS SOLVED` + Honest Epistemic Caveat):** All 3 independent seeds break the initialization saddle cleanly (`99.20%` `ood_depth`, `99.75%` `ood_extreme_ent` with 100% unseen entity IDs; note `soft_beta20` on Seed 101 still shows finite-temperature drift `20.0% / 0.0%`, confirming `hard_min` necessity). **Caveat:** discovered active ratios are super-linear (`1 : 5.1..7.5 : 10.4..17.6` vs exact `1 : 2 : 4`); an independent exact-Dijkstra audit verified that `(1, 7.03, 16.18)` solves `99.10%` of `train_id` and `100.0%` of `val_id`/`ood_depth`/`ood_extreme_ent` with wider BCE margin on `train_id` - exact recovery of `1:2:4` requires training graphs where `3*W1 > W2` and `2*W2 < W1+W4` frequently alter optimal paths (Chen 2026 Thm 6 identifiability).

---

## Stage 6: Anti-Background Path-B Text Encoders (Chen 2026 Thms 1, 6, 7 & TANSAR 2026, ZERO Generative LLM!)

- **Files:** [stage6_antibg_text_pathb.py](stage6_antibg_text_pathb.py), [stage6_antibg_text_pathb.json](results/stage6_antibg_text_pathb.json).
- **Motivation:** Diagnose and fix Stage-3 Test A's failure (`0.0%` unseen antonyms on 149M non-LLM `ModernBERT-base`) WITHOUT using any generative LLM, testing Chen (arXiv:2612.26987v1) Theorems 1, 6, 7 and TANSAR (arXiv:2611.12374v1) Theorems 1 & 3 directly.

### Part A: Controlled Slow-Topic ($\alpha=0.96$) vs Fast-Polarity ($\beta=0.80$, Bayes Opt Next-$B'$ = `90.0%`), 2L RoPE from Scratch (0 LLM)

| Method | `topic_A` (slow bg) | `polarity_B` (fast logic) | `next_B'` (Bayes opt `90.0%`) | Train Time | Theoretical Match |
|---|---:|---:|---:|---:|---|
| `LeJEPA-SIGReg` (Chen Eq. 3) | `94.60%` | `66.87%` | `62.70%` | `12.1s` | Confirms Chen Thm 1 (global optimum locks onto slow background) |
| **`Cue-Residualized` (Chen Sec. 6.2, 0 polarity labels)** | `89.73%` | **`100.00%`** | **`89.63%`** | `9.3s` | Confirms Chen Thm 7 (closed-form ridge subtraction of slow BoW cue hits Bayes opt!) |
| **`Fixed-Target` (Chen Sec. 6.1)** | `10.37%` | **`100.00%`** | **`89.63%`** | `6.0s` | Confirms Chen Thm 6 (target-defined geometry suppresses slow background) |

### Part B: Real Unseen English Antonyms (`ally/rival/enemies/partners/supports/opposes`) on 149M NON-LLM `ModernBERT-base` (`20.7x` smaller than `Qwen2.5-3B`)

- **Strict Anti-Leakage Protocol:** Exact untouched `TextProseDataset` splits (`seeds 11001..15001`); generic NLI adaptation uses ONLY public `SNLI+MNLI` (`sentence-transformers/all-nli`, zero `ProseRel` overlap); NLI query hypotheses use ONLY seen `train_id` wording; linear 0-BPTT energy head (`1,570` params, `7s`) trained strictly from episode-level `node_labels`.

| Model (149M Non-LLM `ModernBERT-base`) | Coherence (`Lambda_K` / `mu2`) | `antonym_cos` | `val_id` (`edge / anc / ex`) | `ood_depth_seen` (`T=64 ex`) | `ood_unseen_lex` (`edge / anc / ex`) | `multi_sol_unseen` (`edge / ex / cons`) |
|---|---:|---:|---|---|---|---|
| `B1` (`Frozen MLM Raw`, `1,570` p) | `976.01 / 0.9533` | `+0.9979` | `78.0 / 53.8 / 26.33%` | `34.33%` | `52.0 / 50.2 / 15.33%` | `50.9 / 0.50% / 50.6%` |
| `B2` (`Frozen MLM + TANSAR Mean-Centring`) | **`253.93 / 0.3258`** (`3.84x` drop!) | `+0.9537` | `94.0 / 83.5 / 46.50%` | `27.00%` | `53.0 / 50.5 / 23.67%` | `52.7 / 0.25% / 52.4%` |
| `B3` (`CLS-Pooled NLI`, 800 steps, `dev 67.9%`) | `253.13 / 0.3206` | `+0.9076` | `95.4 / 92.7 / 58.83%` | `27.83%` | `52.6 / 53.7 / 27.00%` | `52.7 / 1.25% / 53.0%` |
| **`B4a` (`Mean-Pooled Generic-NLI`, 1200 steps, `dev 82.6%`, `768D` + TANSAR Centring)** | `264.11 / 0.3275` | n/a (768D) | **`100.0 / 100.0 / 96.50%`** | **`89.00%`** (`T=32: 84.8%`) | **`88.2 / 100.0 / 18.83%`** | **`88.1 / 54.25% / 90.5%`** (**`108.5x`** vs MLM!) |
| `B4b` (`3D NLI-Logit Thm-6 Bottleneck`, `40` p) | `801.42 / 0.8057` | **`-0.0507`** (`-0.804 / -0.750`) | `92.7 / 70.2 / 44.67%` | `27.17%` | `86.4 / 71.2 / 22.67%` | `86.1 / 41.50% / 86.6%` |

- **Verdict on Stage 6 (`🟢 ПОДТВЕРЖДЕНО`):**
  1. **TANSAR Theorems 1 & 3 verified directly:** Mean-centring alone cuts `ModernBERT` key coherence `Lambda_K` by `3.84x` (`976.0 -> 253.9`) and boosts `val_id` `edge_sign` `78.0% -> 94.0%`, **but** cannot undo MLM antonym collapse (`antonym_cos = +0.954`, unseen `edge_sign = 53.0%`).
  2. **Chen Theorems 6 & 7 verified without any generative LLM:** Replacing MLM geometry with a generic non-LLM NLI encoder (`149M` `ModernBERT-base`, `20.7x` smaller than `Qwen2.5-3B`, trained on public `SNLI+MNLI` with zero task overlap) + TANSAR mean-centring + `1,570`-param 0-BPTT energy boosts `multi_sol_unseen` **`108.5x`** (`0.50% -> 54.25%`), hits **`100.0%`** unseen anchor sign (`+22.8 pp` over 20x larger `Qwen2.5-3B`!), and reaches **`96.5%`** ID / **`89.0%`** OOD depth.
  3. **Honest residual gap (`B4b` diagnostic):** `partners/enemies` (`-0.804`) and `supports/opposes` (`-0.750`) flip cleanly to negative cosine, whereas unseen compositional double negation (`"it is false that A and B are rivals/allies"`) stays at `+0.983` under 1,200-step `SNLI+MNLI` NLI, explaining the `88.2%` vs `97.5%` unseen edge gap relative to 3B `Qwen2.5-Instruct`.

---

## Stage 7: Zero-Gradient Cyclic Dynamic Knowledge Editing + Clopper-Pearson Calibration (ZERO LLM, ZERO Parser!)

- **Files:** [stage7_cyclic_dynamic_editing.py](stage7_cyclic_dynamic_editing.py), [stage7_cyclic_dynamic_editing.json](results/stage7_cyclic_dynamic_editing.json).
- **Motivation:** Directly test the core structural boundary of TANSAR (`arXiv:2611.12374v1`, Sec. 3.4 & 6), which gives gradient-free (`GF`), deletion-capable (`Del`), constraint-checked editing **only on acyclic DAGs** via an external string-matching parser + symbolic Horn solver. Pure Path-B energy engines are clause-additive by construction and relax natively on **arbitrary cyclic graphs** with zero retraining and zero parser.

### Part A: Strictly Cyclic English Prose Editing (`CavityFactorGraphEnergy`, `1.65M`, 0-BPTT, `M=24`, `300` Cyclic Worlds `N=8..12`)

| Transaction (0 Gradient Steps) | Exact / Detection Rate | Stale Contradiction / Drift | Median GPU Latency (batch=1, `T=32`) |
|---|---:|---:|---:|
| `T0`: Pre-edit base cyclic world (`N=8..12`) | **`100.00%`** (`300/300`) | n/a | - |
| `T1`: Counterfactual anchor flip (propagates around full cycle) | **`100.00%`** (`300/300`, `node_acc 100.0%`) | **`0.00%`** stale nodes / **`0.00%`** stale eps | **`68.28 ms`** |
| `T2`: Stale-kept conflict injection (add contradicting fact w/o delete) | **`100.00%`** UNSAT detected (`300/300`) | L2-regularized `sat_head` (`wd=0.15`, `max_clash` wt `-1.401`) | - |
| `T3`: Exact rollback / unlearning (`Del` edited clause) | **`100.00%`** restored (`300/300`) | **`0.00e+00`** max logit drift (bit-exact!) | - |

### Part B: Strictly Cyclic Graph Topology Editing on Unseen Entities (`GreensTropicalCavity`, `751K`, ZERO LLM)

| Split (`n=200` Cyclic Suites Each) | Path Lengths (`T0 -> T1 del / T2 cut`) | `T0` Base | `T1` Edge-Del Reroute | `T2` Chord Shortcut | `T3` Exact Rollback | Median GPU Latency |
|---|---|---:|---:|---:|---:|---:|
| `ood_depth` (seen IDs `0..23`) | `8.56 -> 11.94 / 5.59` | **`100.00%`** | **`100.00%`** (`stale 0.0%`) | **`100.00%`** (`stale 0.0%`) | **`100.00%`** (`drift 0.0`) | **`11.44 ms`** |
| **`ood_extreme_unseen_ent` (100% UNSEEN IDs `24..63`)** | **`17.16 -> 20.20 / 11.61`** | **`100.00%`** | **`100.00%`** (`stale 0.0%`) | **`100.00%`** (`stale 0.0%`) | **`100.00%`** (`drift 0.0`) | **`15.21 ms`** |

### Clopper-Pearson Selective-Risk Audit (TANSAR Eq. 11, Pure-Python Exact Beta Bound, `N_cal=500`, `delta=0.05`, Fixed `M=21` Grid)
- **Evaluated splits on `CavityFactorGraphEnergy` (`M=24`):**
  - `val_id_test` (`N=1,000`, exchangeable ID): `base_error = 0.1010` (`89.9%` full-episode exact).
  - `ood_depth_seen_test` (`N=1,000`, `N=11..15` deep cycles, seen syntax): `base_error = 0.1690` (`83.1%` exact).
  - `ood_unseen_syntax_test` (`N=1,000`, unseen English templates): `base_error = 0.4950`.
- **Honest Diagnostic Finding:** Both `alpha_risk = 0.05` and `alpha_risk = 0.10` returned `tau_hat = None, cal_coverage = 0.000` (`U(tau) = 1.000`). Why? Because the tiny linear `sat_head` assigns overconfident softmax probabilities (`>0.99`) even to its `~10%` trapped-cycle / `UNK` errors, so no probability threshold separates errors below the Bonferroni-adjusted Clopper-Pearson upper bound (`alpha_eff = 0.05/21`). Rather than issuing an invalid safety bound, exact Clopper-Pearson honestly abstains - showing that meaningful selective-risk certification on cyclic Ising factor graphs requires either an exact physical zero-frustration verifier (`sum_frust == 0` one-sided SAT certificate) or lower base error (`<2%`, as in `Bolt #2b` / `Stage 6 B4a`).
- **Verdict on Stage 7 (`🟢 ЦИКЛИЧЕСКОЕ РЕДАКТИРОВАНИЕ ПОДТВЕРЖДЕНО`):** `100.00%` exact zero-gradient cyclic counterfactual propagation, `100.00%` stale-conflict detection, `0.00%` stale answers, and `0.00e+00` bit-exact rollback drift across all `700` cyclic test worlds (`11.4-68.3 ms` per transaction on RTX 5060, ZERO LLM, ZERO parser).


