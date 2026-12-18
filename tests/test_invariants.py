"""Fast CPU mathematical-invariant and anti-cheat test suite for path-b-lab."""

from __future__ import annotations

import json
import math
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
import stage6_antibg_text_pathb as s6
import stage7_cyclic_dynamic_editing as s7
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


def test_stage5b_shift_gauge_and_exact_transpose():
    """GreensTropicalGeneral must enforce w_fwd >= 1.0 (zero negative cycles), min valid weight == 1.0, and w_bwd == w_fwd.T."""
    torch.manual_seed(3)
    eps = [s5b.generate_dijk_episode(random.Random(88 + i), "val_id") for i in range(2)]
    b = s5b.collate_dijk_bipartite(eps)
    model = s5b.GreensTropicalGeneral(vocab_size=s5b.DIJK_VOCAB_SIZE, d_model=64, n_heads=4, d_ff=128, n_enc_layers=1, d_fac=32, k_pot=8).eval()
    with torch.no_grad():
        A, p_ent, log_A, log_w_src, e_src_flat, w_pair, w_fwd, nm, _, _ = model.compile_energy(b, torch.device("cpu"))
        assert w_fwd.min().item() >= 1.0 - 1e-5, f"Negative-cycle risk: w_fwd min={w_fwd.min().item()}"
        Kh = model.k_pot // 2
        assert torch.allclose(w_pair[..., 0], w_fwd, atol=1e-5)
        assert torch.allclose(w_pair[..., Kh], w_fwd.transpose(2, 3), atol=1e-5)
        # Verify exact shift-gauge normalization: minimum valid pair edge in each episode equals 1.0
        valid_pair = (log_w_src > math.log(0.25)) & (p_ent.squeeze(-1).unsqueeze(-1) > 0.25)
        for bi in range(w_fwd.size(0)):
            vp = w_fwd[bi][valid_pair[bi]]
            assert vp.numel() > 0
            assert abs(vp.min().item() - 1.0) < 1e-3, f"Shift-gauge min weight drifted: {vp.min().item()}"


def test_tansar_coherence_mean_centring_reduction():
    """TANSAR coherence metric must show sharp Lambda_K & mu2 drop when mean-centring an anisotropic cone."""
    g = torch.Generator().manual_seed(42)
    base = torch.ones(1, 64)
    vecs = base + 0.1 * torch.randn(128, 64, generator=g)
    raw = s6.compute_tansar_coherence(vecs)
    cen = s6.compute_tansar_coherence(vecs - vecs.mean(dim=0, keepdim=True))
    assert raw["Lambda_K"] > 100.0 and raw["mu2_rms"] > 0.85
    assert cen["Lambda_K"] < raw["Lambda_K"] / 5.0
    assert cen["mu2_rms"] < raw["mu2_rms"] / 4.0


def test_clopper_pearson_upper_mathematical_bounds():
    """Pure-Python Clopper-Pearson upper bound must match exact analytical k=0 formula and monotonicity invariants."""
    n = 100
    alpha = 0.05
    expected_k0 = 1.0 - (alpha ** (1.0 / n))
    u0 = s7.clopper_pearson_upper(0, n, alpha)
    assert abs(u0 - expected_k0) < 1e-6, f"k=0 mismatch: got {u0}, expected {expected_k0}"
    u1 = s7.clopper_pearson_upper(1, n, alpha)
    u5 = s7.clopper_pearson_upper(5, n, alpha)
    un = s7.clopper_pearson_upper(n, n, alpha)
    assert 0.0 < u0 < u1 < u5 < un == 1.0
    assert s7.clopper_pearson_upper(0, 50, alpha) > s7.clopper_pearson_upper(0, 200, alpha)
    assert s7.clopper_pearson_upper(0, 0, alpha) == 1.0


def test_committed_result_jsons_valid():
    """All committed JSON logs in results/ must parse cleanly and Stage-5/5B/6/7 logs must match claims."""
    res_dir = os.path.join(ROOT, "results")
    files = [f for f in os.listdir(res_dir) if f.endswith(".json")]
    assert len(files) >= 17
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

    with open(os.path.join(res_dir, "stage5b_directed_dijkstra.json"), "r", encoding="utf-8") as f:
        s5b_res = json.load(f)
    for sd in ("42", "101", "202"):
        r = s5b_res["greens_tropical_multiseed"][sd]
        assert r["evals"]["hard_min"]["T=64"]["val_id"]["path_exact"] >= 0.95
        assert r["evals"]["hard_min"]["T=64"]["ood_depth"]["path_exact"] >= 0.97
        assert r["evals"]["hard_min"]["T=64"]["ood_extreme_ent"]["path_exact"] >= 0.99
        dm = r["physics_audit_ood_extreme_ent"]["discovered_metric"]
        assert dm["NOISE"]["fwd_mean"] > 1500.0 and dm["NOISE"]["rev_mean"] > 1500.0

    with open(os.path.join(res_dir, "stage6_antibg_text_pathb.json"), "r", encoding="utf-8") as f:
        s6_res = json.load(f)
    pa = s6_res["part_a_controlled_chen_thm1_6_7"]["methods"]
    assert pa["cue_residualized_thm7"]["next_polarity_Bprime_acc"] - pa["lejepa_sigreg_thm1"]["next_polarity_Bprime_acc"] > 0.20
    pb = s6_res["part_b_nonllm_modernbert_unseen_antonyms"]
    assert pb["B2_mlm_tansar_centered"]["coherence_pair_keys"]["Lambda_K"] < pb["B1_mlm_raw"]["coherence_pair_keys"]["Lambda_K"] / 3.0
    assert pb["B4a_nli_meanpool_768d_centered"]["evals"]["multi_sol_unseen"]["T=64"]["exact_acc"] > 0.50
    assert pb["B4a_nli_meanpool_768d_centered"]["j_audit"]["ood_unseen_lex"]["anchor_sign_acc"] == 1.0

    with open(os.path.join(res_dir, "stage7_cyclic_dynamic_editing.json"), "r", encoding="utf-8") as f:
        s7_res = json.load(f)
    pa7 = s7_res["part_a_cyclic_prose_editing"]
    assert pa7["T0_pre_edit_exact"] == 1.0
    assert pa7["T1_post_edit_exact"] == 1.0
    assert pa7["T1_stale_node_contradiction_rate"] == 0.0
    assert pa7["T2_stale_kept_conflict_unsat_detection"] == 1.0
    assert pa7["T3_exact_rollback_restore"] == 1.0
    assert pa7["T3_max_logit_drift"] == 0.0
    for sp in ("ood_depth", "ood_extreme_unseen_ent"):
        sp_r = s7_res["part_b_cyclic_sp_unseen_editing"]["splits"][sp]
        assert sp_r["T0_base_exact"] == 1.0
        assert sp_r["T1_edge_deletion_reroute_exact"] == 1.0
        assert sp_r["T2_shortcut_insertion_exact"] == 1.0
        assert sp_r["T3_exact_rollback_restore"] == 1.0
        assert sp_r["T3_max_logit_drift"] == 0.0
