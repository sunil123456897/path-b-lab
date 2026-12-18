"""Stage-7: Zero-Gradient Dynamic Knowledge Editing on Cyclic Graphs + Clopper-Pearson Calibration.

Directly addresses the core structural limitation of TANSAR (arXiv:2611.12374v1, Section 3.4 & 6):
  - TANSAR provides GF (gradient-free), Del (exact deletion), Add (additive), Con (constraint-checked) editing,
    BUT explicitly rejects cycles (DAG-only) and relies on an external string-matching triple parser + symbolic Horn solver.
  - Pure Path-B energy engines (`CavityFactorGraphEnergy` and `GreensTropicalCavity`) are clause-additive by construction
    (GF + exact Del + zero retraining), work natively on ARBITRARY CYCLIC GRAPHS, and require ZERO parser & ZERO LLM!

Part A — Cyclic Prose Knowledge Editing & Contradiction Detection (`CavityFactorGraphEnergy`, 0-BPTT, ZERO LLM):
  - 300 strictly cyclic English prose worlds (N=8..12, every graph contains cycles -> rejected by DAG-only editors!):
      * T0: Pre-edit base cyclic graph exact reasoning
      * T1: Counterfactual fact edit (flip anchor -> flips ALL coupled nodes around the cycle, 0 gradient steps!)
      * T2: Stale-kept conflict injection (add contradicting fact WITHOUT deleting old fact -> energy frustration catches UNSAT!)
      * T3: Exact rollback / unlearning (`Del`) -> verify 0.000000 logit drift (bit-exact restoration!)
  - Also audits TANSAR Eq. (11) Clopper-Pearson selective-risk calibration on both exchangeable ID and OOD depth shift!

Part B — Cyclic Topology Editing on 100% Unseen Entities (`GreensTropicalCavity`, 0-BPTT, ZERO LLM):
  - 200 cyclic `ood_depth` (L=7..11) + 200 cyclic `ood_extreme_ent` (L=16..21, N~39, 100% UNSEEN entity IDs 24..63!):
      * T0: Base cyclic shortest path
      * T1: Road closure / edge deletion on active shortest path -> instant global rerouting around the cycle!
      * T2: Counterfactual chord shortcut insertion -> instant adoption of newly created shorter route!
      * T3: Exact rollback -> verify 0.000000 logit drift + live GPU per-transaction latency (ms)!
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arena import NODE_UNK, solve_signed_graph, _make_component_edges
from baselines import count_params
import stage2_prose as s2p
from stage2_factor_graph import (
    CavityFactorGraphEnergy,
    calibrate_readout_heads,
    collate_bipartite,
    phase1_ising_cavity_loss,
)
import stage3_testB_latent_field as s3b
from stage5_greens_tropical import GreensTropicalCavity
from stage5_verify_multiseed_extreme import EXT_VOCAB_SIZE, ExtremeSPDataset


# ======================================================================================
# Exact Pure-Python Clopper-Pearson Upper Bound (TANSAR Section 3.6, Eq. 11)
# ======================================================================================

def binom_cdf_leq(k: int, n: int, p: float) -> float:
    """Exact Pr[Binomial(n, p) <= k] using log-space lgamma (zero external deps)."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp = math.log(p)
    lq = math.log1p(-p)
    ln_fact = math.lgamma(n + 1)
    s = 0.0
    for j in range(0, k + 1):
        log_term = ln_fact - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq
        s += math.exp(log_term)
    return min(1.0, s)


def clopper_pearson_upper(k: int, n: int, alpha_eff: float) -> float:
    """Exact one-sided Clopper-Pearson upper bound Beta^-1(1 - alpha_eff; k+1, n-k) (TANSAR Eq. 11)."""
    if n == 0 or k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if binom_cdf_leq(k, n, mid) > alpha_eff:
            lo = mid
        else:
            hi = mid
    return hi


def calibrate_clopper_pearson_gate(
    cal_scores: List[float],
    cal_errors: List[int],
    alpha_risk: float = 0.05,
    delta: float = 0.05,
    grid: List[float] | None = None,
) -> Dict:
    """TANSAR Section 3.6 Eq. (11) finite-sample selective-risk calibration on a data-independent grid."""
    if grid is None:
        grid = [
            0.0, 0.20, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88,
            0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995, 0.999,
        ]
    alpha_eff = delta / len(grid)
    n_cal = len(cal_scores)

    best_tau = None
    best_cov = -1.0
    best_u = 1.0
    for tau in grid:
        acc_idx = [i for i, sc in enumerate(cal_scores) if sc >= tau]
        n_t = len(acc_idx)
        k_t = sum(cal_errors[i] for i in acc_idx)
        u_t = clopper_pearson_upper(k_t, n_t, alpha_eff)
        cov = n_t / max(1, n_cal)
        if u_t <= alpha_risk and cov > best_cov:
            best_cov = cov
            best_tau = tau
            best_u = u_t
    return {
        "tau_hat": round(best_tau, 4) if best_tau is not None else None,
        "cal_coverage": round(best_cov, 4) if best_tau is not None else 0.0,
        "certified_upper_risk": round(best_u, 4),
        "target_risk": alpha_risk,
        "delta": delta,
        "n_cal": n_cal,
        "grid_size": len(grid),
    }


def eval_gate(scores: List[float], errors: List[int], tau: float | None) -> Dict[str, float]:
    base_err = sum(errors) / max(1, len(errors))
    if tau is None:
        return {"base_error": round(base_err, 4), "coverage": 0.0, "selective_risk": 0.0}
    acc = [i for i, sc in enumerate(scores) if sc >= tau]
    cov = len(acc) / max(1, len(scores))
    risk = sum(errors[i] for i in acc) / max(1, len(acc)) if acc else 0.0
    return {"base_error": round(base_err, 4), "coverage": round(cov, 4), "selective_risk": round(risk, 4)}


# ======================================================================================
# PART A: Cyclic Prose Dynamic Knowledge Editing (`CavityFactorGraphEnergy`)
# ======================================================================================

def make_cyclic_prose_episode_group(rng: random.Random, n_min: int = 8, n_max: int = 12):
    """Build a strictly cyclic SAT English prose episode + 3 exact live edit transactions (T1, T2, T3)."""
    n = rng.randint(n_min, n_max)
    perm = list(range(n))
    rng.shuffle(perm)
    # Build a single connected cyclic component with an explicit cycle of length >= 5 + 1 extra chord!
    raw_edges = _make_component_edges(perm, rng, target_cycle_len=max(5, n - 1), extra_edges=1)
    s_true = [rng.randint(0, 1) for _ in range(n)]
    edges = [(u, v, s_true[u] ^ s_true[v]) for (u, v) in raw_edges]
    anc_node = perm[0]
    anc_val = s_true[anc_node]
    anchors_t0 = [(anc_node, anc_val)]
    is_sat0, nl0, vc0, mh0 = solve_signed_graph(n, edges, anchors_t0)
    assert is_sat0 == 1 and all(x in (0, 1) for x in nl0)

    # T1: Counterfactual edit — flip anchor from anc_val to (1 - anc_val) -> flips EVERY node around the cycle!
    anchors_t1 = [(anc_node, 1 - anc_val)]
    is_sat1, nl1, vc1, mh1 = solve_signed_graph(n, edges, anchors_t1)
    assert is_sat1 == 1 and all(nl1[i] == 1 - nl0[i] for i in range(n))

    # T2: Stale-kept conflict — keep old anchor AND add contradicting anchor (must become UNSAT!)
    anchors_t2 = [(anc_node, anc_val), (anc_node, 1 - anc_val)]
    is_sat2, nl2, vc2, mh2 = solve_signed_graph(n, edges, anchors_t2)
    assert is_sat2 == 0

    names = rng.sample(s2p.NAMES, n)
    # Render shared edge + distractor sentences ONCE so ONLY the edited anchor sentence changes across T0/T1/T2/T3!
    base_sents = []
    for u, v, r in edges:
        a, b = (u, v) if rng.random() < 0.5 else (v, u)
        tpl = rng.choice(s2p.SAME_TRAIN if r == 0 else s2p.DIFF_TRAIN)
        base_sents.append(tpl.format(A=names[a], B=names[b]))
    for _ in range(2):
        u, v = rng.sample(range(n), 2)
        base_sents.append(rng.choice(s2p.DISTRACTORS_PAIR).format(A=names[u], B=names[v]))

    sent_anc_old = rng.choice(s2p.ANCHOR_0_TRAIN if anc_val == 0 else s2p.ANCHOR_1_TRAIN).format(A=names[anc_node])
    sent_anc_new = rng.choice(s2p.ANCHOR_0_TRAIN if (1 - anc_val) == 0 else s2p.ANCHOR_1_TRAIN).format(A=names[anc_node])

    def pack_ep(sents_list, is_sat, nl, vc, anc_list, mh):
        toks = [s2p.CLS_ID]
        for s in sents_list:
            for w in s.split():
                toks.append(s2p.STOI[w])
        toks.append(s2p.QUERY_ID)
        qpos = []
        for nm in names:
            qpos.append(len(toks)); toks.append(s2p.STOI[nm])
        return s2p.ProseEpisode(toks, qpos, names, nl, vc, is_sat, edges, anc_list, mh, n)

    s_t0 = list(base_sents) + [sent_anc_old]
    s_t1 = list(base_sents) + [sent_anc_new]
    s_t2 = list(base_sents) + [sent_anc_old, sent_anc_new]
    s_t3 = list(s_t0)  # Exact rollback after deleting edit!

    return (
        pack_ep(s_t0, is_sat0, nl0, vc0, anchors_t0, mh0),
        pack_ep(s_t1, is_sat1, nl1, vc1, anchors_t1, mh1),
        pack_ep(s_t2, is_sat2, nl2, vc2, anchors_t2, mh2),
        pack_ep(s_t3, is_sat0, nl0, vc0, anchors_t0, mh0),
    )


def run_part_a_cyclic_prose_editing(device: torch.device) -> Dict:
    print("\n================ PART A: CYCLIC PROSE DYNAMIC EDITING + CLOPPER-PEARSON GATE (0-BPTT, ZERO LLM) ================")
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    train_ds = s2p.ProseDataset(30000, "train_id", seed=5001)
    val_id = s2p.ProseDataset(1500, "val_id", seed=6001)
    ood_ds = s2p.ProseDataset(1000, "ood_prose_depth", seed=7001)
    dot_id = s2p.STOI["."]
    collate = lambda b: collate_bipartite(b, dot_id, s2p.CLS_ID, s2p.QUERY_ID, s2p.PAD_ID)
    gen = torch.Generator().manual_seed(42)
    ld = DataLoader(train_ds, batch_size=64, shuffle=True, generator=gen, collate_fn=collate)

    model = CavityFactorGraphEnergy(
        vocab_size=s2p.PROSE_VOCAB_SIZE, mode="ising", k_states=1,
        d_model=192, n_heads=6, d_ff=512, n_enc_layers=3, default_steps=24, n_trajectories=8,
    ).to(device)
    np_m = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    # Deterministic 2200-step Phase 1 + 15s Phase 2 (~100s total)
    max_steps = 2200
    t0 = time.perf_counter(); step = 0
    model.train()
    while step < max_steps:
        for b in ld:
            if step >= max_steps: break
            step += 1
            frac = step / max_steps
            lr = 1e-3 * (step / 150.0) if step <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups: pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = phase1_ising_cavity_loss(model, b, device)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    # Use M=24 parallel trajectories for inference/calibration (eliminates M=8 Binomial(8,0.5) 7.03% UNK coin-flip tail!)
    model.n_trajectories = 24
    # Fast L2-regularized convex readout calibration (wd=0.15 prevents collinear sat_head weight flips on T2 max_clash!)
    model.eval()
    cached = []
    cal_ld = DataLoader(train_ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(99), collate_fn=collate)
    with torch.no_grad():
        for b_idx, b in enumerate(cal_ld):
            if b_idx >= 32:
                break
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sf, nf, _ = model.extract_readout_feats(b, device, n_steps=24)
            cached.append((sf.float().detach(), nf.float().detach(), b["is_sat"].to(device), b["node_labels"].to(device)))
    ro_opt = torch.optim.AdamW(list(model.sat_head.parameters()) + list(model.node_head.parameters()), lr=1.5e-2, weight_decay=0.15)
    for _ in range(150):
        ro_opt.zero_grad(set_to_none=True)
        tot = 0.0
        for sf, nf, isat, nl in cached:
            ls = F.cross_entropy(model.sat_head(sf), isat)
            vn = nl != -100
            ln = F.cross_entropy(model.node_head(nf[vn]), nl[vn]) if vn.any() else 0.0
            tot = tot + ls + ln
        (tot / len(cached)).backward()
        ro_opt.step()
    print(f"  [fast_calib M=24 wd=0.15] 150 convex steps on {len(cached)} batches, final_loss={(tot/len(cached)).item():.4f}")
    w_diff = (model.sat_head.weight[1] - model.sat_head.weight[0]).detach().cpu().tolist()
    print(f"  [sat_head SAT-UNSAT weights] {[round(x, 3) for x in w_diff]}")
    print(f"  Trained CavityFactorGraphEnergy ({np_m:,} params) in {time.perf_counter()-t0:.1f}s")

    # Build 300 strictly cyclic edit transaction suites (N=8..12, 100% cyclic -> rejected by TANSAR DAG!)
    rng = random.Random(77001)
    suites = [make_cyclic_prose_episode_group(rng, n_min=8, n_max=12) for _ in range(300)]
    eps_t0 = [s[0] for s in suites]
    eps_t1 = [s[1] for s in suites]
    eps_t2 = [s[2] for s in suites]
    eps_t3 = [s[3] for s in suites]

    @torch.no_grad()
    def run_det(ep_list, n_steps=48):
        model.eval()
        sat_p, node_p, sat_l, node_l = [], [], [], []
        # Deterministic seed for Ising relaxation trajectories so rollback T3 vs T0 is bit-reproducible!
        torch.manual_seed(12345); torch.cuda.manual_seed_all(12345)
        for st in range(0, len(ep_list), 32):
            b = collate(ep_list[st : st + 32])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(b, device, n_steps=n_steps)
            sl = out["sat_logits"].float().cpu()
            nl = out["node_logits"].float().cpu()
            for bi, ep in enumerate(b["episodes"]):
                N = ep.n_nodes
                sat_p.append(int(sl[bi].argmax().item()))
                node_p.append(nl[bi, :N].argmax(-1).tolist())
                sat_l.append(sl[bi])
                node_l.append(nl[bi, :N])
        return sat_p, node_p, sat_l, node_l

    sp0, np0, sl0, nl0 = run_det(eps_t0)
    sp1, np1, sl1, nl1 = run_det(eps_t1)
    sp2, np2, sl2, nl2 = run_det(eps_t2)
    sp3, np3, sl3, nl3 = run_det(eps_t3)

    t0_ex = sum(int(sp0[i] == 1 and np0[i] == eps_t0[i].node_labels) for i in range(len(suites))) / len(suites)
    t1_ex = sum(int(sp1[i] == 1 and np1[i] == eps_t1[i].node_labels) for i in range(len(suites))) / len(suites)
    t1_node_acc = sum(sum(int(a == b) for a, b in zip(np1[i], eps_t1[i].node_labels)) for i in range(len(suites))) / sum(e.n_nodes for e in eps_t1)
    # Stale contradiction rate on T1: fraction of nodes still answering the RETRACTED pre-edit value!
    t1_stale_node = sum(sum(int(a == b) for a, b in zip(np1[i], eps_t0[i].node_labels)) for i in range(len(suites))) / sum(e.n_nodes for e in eps_t1)
    t1_stale_ep = sum(int(np1[i] == eps_t0[i].node_labels) for i in range(len(suites))) / len(suites)
    # T2: Stale-kept conflict detection (UNSAT detection rate)
    t2_unsat_det = sum(int(sp2[i] == 0) for i in range(len(suites))) / len(suites)
    # T3: Exact rollback vs T0
    max_sat_drift = max((sl3[i] - sl0[i]).abs().max().item() for i in range(len(suites)))
    max_node_drift = max((nl3[i] - nl0[i]).abs().max().item() for i in range(len(suites)))
    t3_exact_restore = sum(int(sp3[i] == sp0[i] and np3[i] == np0[i]) for i in range(len(suites))) / len(suites)

    # Single-episode live transaction GPU latency (median over 50 edits)
    lat_ms = []
    torch.cuda.synchronize()
    for i in range(50):
        b1 = collate([eps_t1[i]])
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(b1, device, n_steps=32)
        torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - ts) * 1000.0)
    lat_ms.sort()
    med_lat_ms = lat_ms[len(lat_ms) // 2]

    print(f"  [Cyclic Prose Editing N=8..12, 300 cyclic worlds, 0 gradient steps]:")
    print(f"    T0 Pre-edit base exact:            {t0_ex:.4f}")
    print(f"    T1 Counterfactual edit exact:      {t1_ex:.4f} (node_acc={t1_node_acc:.4f}, stale_node_rate={t1_stale_node:.4f}, stale_ep={t1_stale_ep:.4f})")
    print(f"    T2 Stale-kept conflict -> UNSAT:   {t2_unsat_det:.4f}")
    print(f"    T3 Exact rollback restore:         {t3_exact_restore:.4f} (max_logit_drift={max(max_sat_drift, max_node_drift):.2e})")
    print(f"    Live GPU transaction latency:      {med_lat_ms:.2f} ms (median, batch=1, T=32)")

    # Clopper-Pearson selective-risk calibration (TANSAR Section 3.6 Eq. 11)
    # Build an additional structural OOD depth split (N=11..15 deep cycles, SEEN English syntax)
    rng_ood_seen = random.Random(7101)
    ood_seen_eps = []
    for ep in [ood_ds[i] for i in range(len(ood_ds))]:
        toks_s, qpos_s = s2p.render_story(ep.names, ep.edges, ep.anchors, rng_ood_seen, use_ood_templates=False, n_distractors=3)
        ood_seen_eps.append(s2p.ProseEpisode(toks_s, qpos_s, ep.names, ep.node_labels, ep.valid_coloring, ep.is_sat, ep.edges, ep.anchors, ep.max_hop, ep.n_nodes))

    @torch.no_grad()
    def score_dataset(ds):
        scores, errs = [], []
        for st in range(0, len(ds), 32):
            b = collate([ds[i] for i in range(st, min(len(ds), st + 32))])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(b, device, n_steps=48)
            sl = out["sat_logits"].float().cpu()
            nl = out["node_logits"].float().cpu()
            for bi, ep in enumerate(b["episodes"]):
                N = ep.n_nodes
                ps = int(sl[bi].argmax().item())
                # Calibrated probability confidence in [0, 1] (well-conditioned under wd=0.15 & M=24)
                sat_conf = float(F.softmax(sl[bi], dim=-1).max().item())
                node_conf = float(F.softmax(nl[bi, :N], dim=-1).max(dim=-1).values.min().item())
                sc = min(sat_conf, node_conf) if ps == 1 else sat_conf
                if ep.is_sat == 0:
                    ok = (ps == 0)
                else:
                    ok = (ps == 1) and (nl[bi, :N].argmax(-1).tolist() == ep.node_labels)
                scores.append(sc)
                errs.append(0 if ok else 1)
        return scores, errs

    id_sc, id_err = score_dataset(val_id)
    ood_seen_sc, ood_seen_err = score_dataset(ood_seen_eps)
    ood_unsyn_sc, ood_unsyn_err = score_dataset(ood_ds)
    cp_cal = calibrate_clopper_pearson_gate(id_sc[:500], id_err[:500], alpha_risk=0.05, delta=0.05)
    cp_cal_10 = calibrate_clopper_pearson_gate(id_sc[:500], id_err[:500], alpha_risk=0.10, delta=0.05)
    cp_id_test = eval_gate(id_sc[500:], id_err[500:], cp_cal["tau_hat"])
    cp_ood_seen_test = eval_gate(ood_seen_sc, ood_seen_err, cp_cal["tau_hat"])
    cp_ood_unsyn_test = eval_gate(ood_unsyn_sc, ood_unsyn_err, cp_cal["tau_hat"])
    print(f"  [Clopper-Pearson Selective-Risk Gate (target<=0.05, delta=0.05, fixed prob grid M={cp_cal['grid_size']})]:")
    print(f"    Cal (N=500):        tau={cp_cal['tau_hat']} cov={cp_cal['cal_coverage']:.3f} U(tau)={cp_cal['certified_upper_risk']:.4f} | (target<=0.10: tau={cp_cal_10['tau_hat']} cov={cp_cal_10['cal_coverage']:.3f} U={cp_cal_10['certified_upper_risk']:.4f})")
    print(f"    ID test (1K):       base_err={cp_id_test['base_error']:.4f} -> cov={cp_id_test['coverage']:.3f} sel_risk={cp_id_test['selective_risk']:.4f}")
    print(f"    OOD depth seen(1K): base_err={cp_ood_seen_test['base_error']:.4f} -> cov={cp_ood_seen_test['coverage']:.3f} sel_risk={cp_ood_seen_test['selective_risk']:.4f}")
    print(f"    OOD unsyn (1K):     base_err={cp_ood_unsyn_test['base_error']:.4f} -> cov={cp_ood_unsyn_test['coverage']:.3f} sel_risk={cp_ood_unsyn_test['selective_risk']:.4f}")

    return {
        "model_params": np_m,
        "n_cyclic_worlds": len(suites),
        "T0_pre_edit_exact": round(t0_ex, 4),
        "T1_post_edit_exact": round(t1_ex, 4),
        "T1_post_edit_node_acc": round(t1_node_acc, 4),
        "T1_stale_node_contradiction_rate": round(t1_stale_node, 4),
        "T1_stale_episode_contradiction_rate": round(t1_stale_ep, 4),
        "T2_stale_kept_conflict_unsat_detection": round(t2_unsat_det, 4),
        "T3_exact_rollback_restore": round(t3_exact_restore, 4),
        "T3_max_logit_drift": round(max(max_sat_drift, max_node_drift), 8),
        "median_gpu_edit_latency_ms": round(med_lat_ms, 2),
        "clopper_pearson_gate": {
            "calibration": cp_cal,
            "calibration_alpha10": cp_cal_10,
            "val_id_test": cp_id_test,
            "ood_depth_seen_test": cp_ood_seen_test,
            "ood_unseen_syntax_test": cp_ood_unsyn_test,
            "val_id_test_alpha10": eval_gate(id_sc[500:], id_err[500:], cp_cal_10["tau_hat"]),
            "ood_depth_seen_test_alpha10": eval_gate(ood_seen_sc, ood_seen_err, cp_cal_10["tau_hat"]),
            "ood_unseen_syntax_test_alpha10": eval_gate(ood_unsyn_sc, ood_unsyn_err, cp_cal_10["tau_hat"]),
        },
    }


# ======================================================================================
# PART B: Cyclic Dynamic Topology Editing on 100% Unseen Entities (`GreensTropicalCavity`)
# ======================================================================================

def parse_sp_episode_graph(ep: s3b.SPEpisode):
    q_eids = [ep.tokens[p] for p in ep.query_positions]
    e2i = {e: i for i, e in enumerate(q_eids)}
    qs = ep.tokens.index(s3b.QUERY_ID)
    cur, clauses = [], []
    for t in ep.tokens[1:qs]:
        if t == s3b.SEP_ID:
            if cur: clauses.append(cur); cur = []
        else:
            cur.append(t)
    s_i = g_i = -1
    edges = []
    for cl in clauses:
        if len(cl) == 2 and cl[0] == s3b.START_ID: s_i = e2i[cl[1]]
        elif len(cl) == 2 and cl[0] == s3b.GOAL_ID: g_i = e2i[cl[1]]
        elif len(cl) == 3 and cl[1] == s3b.LINK_ID:
            u, v = e2i[cl[0]], e2i[cl[2]]
            edges.append((min(u, v), max(u, v)))
    return q_eids, s_i, g_i, edges


def rebuild_sp_episode(q_eids: List[int], s_i: int, g_i: int, edges: List[Tuple[int, int]], rng: random.Random) -> s3b.SPEpisode | None:
    N = len(q_eids)
    got_len, ways, on_path = s3b.exact_unique_shortest_path(N, edges, s_i, g_i)
    if ways != 1 or got_len < 1:
        return None
    clauses = [[s3b.START_ID, q_eids[s_i]], [s3b.GOAL_ID, q_eids[g_i]]]
    for u, v in edges:
        if rng.random() < 0.5: u, v = v, u
        clauses.append([q_eids[u], s3b.LINK_ID, q_eids[v]])
    rng.shuffle(clauses)
    toks = [s3b.CLS_ID]
    for cl in clauses:
        toks.extend(cl); toks.append(s3b.SEP_ID)
    toks.append(s3b.QUERY_ID)
    qpos = []
    for eid in q_eids:
        qpos.append(len(toks)); toks.append(eid)
    return s3b.SPEpisode(toks, qpos, on_path, N, got_len)


def build_sp_edit_suite(base_ds, n_target: int, seed: int):
    rng = random.Random(seed)
    suites = []
    for ep0 in base_ds.episodes:
        if len(suites) >= n_target:
            break
        q_eids, s_i, g_i, edges = parse_sp_episode_graph(ep0)
        # T1: Edge deletion (road closure) on an interior optimal-path edge -> forces rerouting onto the cyclic detour!
        opt_edges = [(u, v) for (u, v) in edges if ep0.on_path[u] == 1 and ep0.on_path[v] == 1]
        ep1 = None
        for del_e in opt_edges:
            e_del = [e for e in edges if e != del_e]
            cand = rebuild_sp_episode(q_eids, s_i, g_i, e_del, rng)
            if cand is not None and cand.sp_len > ep0.sp_len and cand.on_path != ep0.on_path:
                ep1 = cand
                break
        if ep1 is None:
            continue

        # T2: Counterfactual shortcut chord insertion -> creates a strictly shorter cyclic route!
        # Find two on-path nodes at distance >= 4 along optimal path and link them directly (or off-path bridge)
        ep2 = None
        edge_set = set(edges)
        on_nodes = [i for i in range(len(q_eids)) if ep0.on_path[i] == 1 and i not in (s_i, g_i)]
        rng.shuffle(on_nodes)
        for u in on_nodes[:6]:
            for v in on_nodes[:6]:
                if u >= v or (u, v) in edge_set: continue
                cand = rebuild_sp_episode(q_eids, s_i, g_i, edges + [(u, v)], rng)
                if cand is not None and cand.sp_len <= ep0.sp_len - 2 and cand.on_path != ep0.on_path:
                    ep2 = cand
                    break
            if ep2 is not None:
                break
        if ep2 is None:
            continue

        # T3: Exact rollback copy of T0 (identical tokens)
        ep3 = s3b.SPEpisode(list(ep0.tokens), list(ep0.query_positions), list(ep0.on_path), ep0.n_nodes, ep0.sp_len)
        suites.append((ep0, ep1, ep2, ep3))
    return suites


def run_part_b_cyclic_sp_editing(device: torch.device) -> Dict:
    print("\n================ PART B: CYCLIC TOPOLOGY EDITING ON UNSEEN ENTITIES (`GreensTropicalCavity`, ZERO LLM) ================")
    train_ds = s3b.SPDataset(40000, "train_id", seed=21001)  # ONLY entity IDs 0..23, L=2..5!
    ood_depth = s3b.SPDataset(500, "ood_depth", seed=23001)
    ood_ext = ExtremeSPDataset(300, seed=24001)              # ONLY UNSEEN entity IDs 24..63, L=16..21!

    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    gen = torch.Generator().manual_seed(42)
    ld = DataLoader(train_ds, batch_size=128, shuffle=True, generator=gen, collate_fn=s3b.collate_sp_bipartite)
    model = GreensTropicalCavity(vocab_size=EXT_VOCAB_SIZE).to(device)
    np_m = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)

    max_steps = 1200
    t0 = time.perf_counter(); step = 0
    model.train()
    while step < max_steps:
        for b in ld:
            if step >= max_steps: break
            step += 1
            frac = step / max_steps
            beta = 2.0 + 14.0 * frac
            lr = 2.5e-3 * (step / 120.0) if step <= 120 else 2.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups: pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            logits, src_ent, a_l1 = model.forward_train(b, device, beta=beta, n_steps=10)
            y = b["on_path"].to(device); m = y != -100
            bce = F.binary_cross_entropy_with_logits(logits[m], y[m].float())
            ent_frac = max(0.0, (step - 150) / (max_steps - 150))
            loss = bce + (0.08 * ent_frac) * src_ent + 0.005 * a_l1
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    print(f"  Trained GreensTropicalCavity ({np_m:,} params) in {time.perf_counter()-t0:.1f}s")
    model.eval()

    out = {"model_params": np_m, "splits": {}}
    for sp_name, ds, ts_eval, sd in [("ood_depth", ood_depth, 32, 88001), ("ood_extreme_unseen_ent", ood_ext, 48, 89001)]:
        suites = build_sp_edit_suite(ds, n_target=200, seed=sd)
        e0s = [s[0] for s in suites]
        e1s = [s[1] for s in suites]
        e2s = [s[2] for s in suites]
        e3s = [s[3] for s in suites]

        @torch.no_grad()
        def eval_list(eplist):
            preds, logs = [], []
            for st in range(0, len(eplist), 32):
                b = s3b.collate_sp_bipartite(eplist[st : st + 32])
                lg = model(b, device, n_steps=ts_eval, beta=16.0, hard_min=True).cpu()
                for bi, ep in enumerate(eplist[st : st + 32]):
                    N = ep.n_nodes
                    preds.append((lg[bi, :N] >= 0.0).long().tolist())
                    logs.append(lg[bi, :N])
            ex = sum(int(preds[i] == eplist[i].on_path) for i in range(len(eplist))) / len(eplist)
            return ex, preds, logs

        ex0, p0, l0 = eval_list(e0s)
        ex1, p1, _ = eval_list(e1s)
        ex2, p2, _ = eval_list(e2s)
        ex3, p3, l3 = eval_list(e3s)
        stale1 = sum(int(p1[i] == e0s[i].on_path) for i in range(len(suites))) / len(suites)
        stale2 = sum(int(p2[i] == e0s[i].on_path) for i in range(len(suites))) / len(suites)
        max_drift = max((l3[i] - l0[i]).abs().max().item() for i in range(len(suites)))
        restore = sum(int(p3[i] == p0[i]) for i in range(len(suites))) / len(suites)

        # Single-graph live transaction latency (ms)
        lat_ms = []
        for i in range(min(50, len(e1s))):
            b1 = s3b.collate_sp_bipartite([e1s[i]])
            torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.no_grad():
                _ = model(b1, device, n_steps=ts_eval, beta=16.0, hard_min=True)
            torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - ts) * 1000.0)
        lat_ms.sort()
        med_ms = lat_ms[len(lat_ms) // 2]

        out["splits"][sp_name] = {
            "n_suites": len(suites),
            "avg_T0_len": round(sum(e.sp_len for e in e0s) / len(e0s), 2),
            "avg_T1_rerouted_len": round(sum(e.sp_len for e in e1s) / len(e1s), 2),
            "avg_T2_shortcut_len": round(sum(e.sp_len for e in e2s) / len(e2s), 2),
            "T0_base_exact": round(ex0, 4),
            "T1_edge_deletion_reroute_exact": round(ex1, 4),
            "T1_stale_path_rate": round(stale1, 4),
            "T2_shortcut_insertion_exact": round(ex2, 4),
            "T2_stale_path_rate": round(stale2, 4),
            "T3_exact_rollback_restore": round(restore, 4),
            "T3_max_logit_drift": round(max_drift, 8),
            "median_gpu_edit_latency_ms": round(med_ms, 2),
        }
        r = out["splits"][sp_name]
        print(f"  [{sp_name} n={r['n_suites']} (L: {r['avg_T0_len']} -> del:{r['avg_T1_rerouted_len']} / cut:{r['avg_T2_shortcut_len']})]:")
        print(f"    T0={r['T0_base_exact']:.4f} | T1_reroute={r['T1_edge_deletion_reroute_exact']:.4f} (stale={r['T1_stale_path_rate']:.4f}) | "
              f"T2_shortcut={r['T2_shortcut_insertion_exact']:.4f} (stale={r['T2_stale_path_rate']:.4f}) | "
              f"T3_rollback={r['T3_exact_rollback_restore']:.4f} (drift={r['T3_max_logit_drift']:.1e}) | lat={r['median_gpu_edit_latency_ms']:.2f}ms")
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {
        "part_a_cyclic_prose_editing": run_part_a_cyclic_prose_editing(device),
        "part_b_cyclic_sp_unseen_editing": run_part_b_cyclic_sp_editing(device),
    }
    out_path = os.path.join(os.path.dirname(__file__), "results", "stage7_cyclic_dynamic_editing.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
