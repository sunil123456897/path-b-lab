"""Fast CPU mathematical-invariant and anti-cheat test suite for path-b-lab."""

from __future__ import annotations

import json
import os
import random
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import stage2_hyperlogic as s2h
import stage3_testB_latent_field as s3b
import stage5b_directed_dijkstra as s5b
from stage2_factor_graph import CavityFactorGraphEnergy, collate_bipartite
from stage5_greens_tropical import GreensTropicalCavity


def test_hollow_cavity_zero_self_leakage():
    """Mutating node i's belief p_i MUST NOT change cavity message m_{c->i} arriving at node i."""
    torch.manual_seed(0)
    ds = s2h.HyperDataset(4, "val_id", seed=77)
    batch = collate_bipartite([ds[i] for i in range(4)], delim_id=s2h.SEP_ID, cls_id=s2h.CLS_ID, query_id=s2h.QUERY_ID, pad_id=s2h.PAD_ID)
    model = CavityFactorGraphEnergy(vocab_size=s2h.HL_VOCAB_SIZE, mode="horn", k_states=3, d_model=64, n_heads=4, d_ff=128, n_enc_layers=1).eval()
    device = torch.device("cpu")

    with torch.no_grad():
        h_c, A_bind, cav_mask = model.encode_clauses(
            batch["clause_toks"], batch["clause_tok_mask"], batch["clause_valid"], batch["query_toks"], batch["node_mask"]
        )
        B, N = batch["node_mask"].shape
        p1 = torch.softmax(torch.randn(B, N, 3), dim=-1)
        obs = torch.ones(B, N, 1)
        m1 = model.compute_cavity_messages(h_c, A_bind, cav_mask, batch["clause_valid"], p1, obs)

        # Perturb node 0's belief strongly and verify cavity message arriving at node 0 is invariant!
        p2 = p1.clone()
        p2[:, 0, :] = torch.tensor([0.98, 0.01, 0.01])
        m2 = model.compute_cavity_messages(h_c, A_bind, cav_mask, batch["clause_valid"], p2, obs)

        # Compare messages arriving specifically at node 0 across all clauses
        diff_node0 = (m1[:, :, 0, :] - m2[:, :, 0, :]).abs().max().item()
        assert diff_node0 < 1e-4, f"Hollow-cavity self-leakage detected: max diff={diff_node0}"


def test_greens_tropical_alpha_equivariance_unseen_entities():
    """Renaming entities to completely unseen token IDs must preserve compiled metric & logits (alpha-equivalence)."""
    torch.manual_seed(1)
    ep = s3b.generate_sp_episode(random.Random(99), "val_id")
    # Build an alpha-renamed copy mapping entity IDs 0..23 -> unseen IDs 30..53!
    rng = random.Random(123)
    unseen_map = {s3b.ENT_OFFSET + k: s3b.ENT_OFFSET + 30 + k for k in range(24)}
    renamed_toks = [unseen_map.get(t, t) for t in ep.tokens]
    ep_renamed = s3b.SPEpisode(renamed_toks, list(ep.query_positions), list(ep.on_path), ep.n_nodes, ep.sp_len)

    model = GreensTropicalCavity(vocab_size=s3b.ENT_OFFSET + 64, d_model=64, n_heads=4, d_ff=128, n_enc_layers=1, d_fac=32, k_pot=8).eval()
    # Sharpen bind_scale so tied cosine entity binding is crisp even at random init
    with torch.no_grad():
        model.bind_scale.fill_(30.0)
        model.bind_null.fill_(15.0)
        b1 = s3b.collate_sp_bipartite([ep])
        b2 = s3b.collate_sp_bipartite([ep_renamed])
        l1 = model(b1, torch.device("cpu"), n_steps=8, beta=16.0, hard_min=True)
        l2 = model(b2, torch.device("cpu"), n_steps=8, beta=16.0, hard_min=True)
        max_diff = (l1 - l2).abs().max().item()
        assert max_diff < 5e-3, f"Alpha-equivariance violated under unseen entity renaming: max_diff={max_diff}"


def test_greens_tropical_lyapunov_monotonicity_on_cycles():
    """Hard-min tropical relaxation must be monotonically non-increasing and converge with zero oscillation on cycles."""
    torch.manual_seed(2)
    ep = s3b.generate_sp_episode(random.Random(55), "ood_depth")
    b = s3b.collate_sp_bipartite([ep])
    model = GreensTropicalCavity(vocab_size=s3b.SP_VOCAB_SIZE, d_model=64, n_heads=4, d_ff=128, n_enc_layers=1, d_fac=32, k_pot=8).eval()
    device = torch.device("cpu")

    with torch.no_grad():
        A, p_ent, log_A, log_w_src, e_src_flat, w_pair, nm, _ = model.compile_energy(b, device)
        phis = [model.relax(A, p_ent, log_A, log_w_src, e_src_flat, w_pair, nm, n_steps=t, beta=16.0, hard_min=True) for t in range(1, 20)]
        for t in range(len(phis) - 1):
            inc = (phis[t + 1] - phis[t]).max().item()
            assert inc <= 1e-5, f"Lyapunov monotonicity violated at step {t}: max increase={inc}"
        phi32 = model.relax(A, p_ent, log_A, log_w_src, e_src_flat, w_pair, nm, n_steps=32, beta=16.0, hard_min=True)
        phi48 = model.relax(A, p_ent, log_A, log_w_src, e_src_flat, w_pair, nm, n_steps=48, beta=16.0, hard_min=True)
        assert (phi48 - phi32).abs().max().item() < 1e-5, "Oscillation detected between T=32 and T=48!"


def test_stage5b_dijkstra_anti_cheat_invariants():
    """Every val_id/ood_depth Stage-5B episode must defeat unweighted BFS and undirected Dijkstra."""
    rng = random.Random(777)
    for regime in ("val_id", "ood_depth"):
        for _ in range(15):
            ep = s5b.generate_dijk_episode(rng, regime)
            q_eids = [ep.tokens[p] for p in ep.query_positions]
            e2i = {e: i for i, e in enumerate(q_eids)}
            q_start = ep.tokens.index(s5b.QUERY_ID)
            cur, clauses = [], []
            for t in ep.tokens[1:q_start]:
                if t == s5b.SEP_ID:
                    if cur: clauses.append(cur); cur = []
                else:
                    cur.append(t)
            s_idx = g_idx = -1
            dir_edges = []
            w_map = {s5b.W1_ID: 1, s5b.W2_ID: 2, s5b.W4_ID: 4}
            for cl in clauses:
                if len(cl) == 2 and cl[0] == s5b.START_ID: s_idx = e2i[cl[1]]
                elif len(cl) == 2 and cl[0] == s5b.GOAL_ID: g_idx = e2i[cl[1]]
                elif len(cl) == 3 and cl[1] in w_map:
                    dir_edges.append((e2i[cl[0]], e2i[cl[2]], w_map[cl[1]]))
            _, _, ways, mask, _, _ = s5b.exact_directed_dijkstra(ep.n_nodes, dir_edges, s_idx, g_idx)
            assert ways == 1 and mask == ep.on_path
            assert s5b.exact_directed_unweighted_bfs_mask(ep.n_nodes, dir_edges, s_idx, g_idx) != ep.on_path
            assert s5b.exact_undirected_dijkstra_mask(ep.n_nodes, dir_edges, s_idx, g_idx) != ep.on_path


def test_committed_result_jsons_valid():
    """All committed JSON logs in results/ must parse cleanly and Stage-5 breakthrough log must match claim."""
    res_dir = os.path.join(ROOT, "results")
    files = [f for f in os.listdir(res_dir) if f.endswith(".json")]
    assert len(files) >= 15
    for fn in files:
        with open(os.path.join(res_dir, fn), "r", encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict)

    with open(os.path.join(res_dir, "stage5_greens_tropical_sp.json"), "r", encoding="utf-8") as f:
        s5 = json.load(f)
    assert s5["evals"]["hard_min"]["T=12"]["ood"]["path_exact"] == 1.0
    assert s5["evals"]["hard_min"]["T=64"]["ood"]["path_exact"] == 1.0
    assert s5["field_audit_ood"]["best_dS_abs_corr"] == 1.0
    assert s5["field_audit_ood"]["best_dG_abs_corr"] == 1.0

    with open(os.path.join(res_dir, "stage5_multiseed_extreme_unseen.json"), "r", encoding="utf-8") as f:
        ms = json.load(f)
    for sd in ("42", "101", "202"):
        r = ms["seeds"][sd]
        assert r["val_id_hard_T16"]["path_exact"] == 1.0
        assert r["ood_depth_hard_T24"]["path_exact"] == 1.0
        assert r["ood_extreme_unseen_hard_T32"]["path_exact"] == 1.0
        assert r["ood_extreme_unseen_hard_T64"]["path_exact"] == 1.0
        assert r["audit_ood"]["best_dS_abs_corr"] == 1.0
        assert r["audit_ood"]["best_dG_abs_corr"] == 1.0
