"""Stage-3 Test A: Pretrained Clause Encoder (ModernBERT-base) + 0-BPTT Hollow-Cavity Factor Graph.

Cleanly separates:
  1. val_id:           N=5..8,  seen English templates (double negation + dual-entity distractors)
  2. ood_depth_seen:   N=11..15, SEEN English templates, ~250 tokens, deep cycles (pure Graph/Length OOD!)
  3. ood_unseen_lex:   N=11..15, UNSEEN English words & syntax ("ally", "rival", "enemies", "partners",
                       "conflicting", "untrue", "witnesses") + deep cycles (true zero-shot NLP + Depth OOD!)
  4. multi_sol_unseen: N=8..12, 0 anchors, UNSEEN English words & syntax (zero-shot symmetry breaking!)

Three-way matched 120s race on RTX 5060:
  - Ctrl-MB:         Full-document ModernBERT-base (top 2 layers unfrozen + heads, standard Backprop)
  - TestA-Scratch:   From-scratch CavityFactorGraphEnergy (1.65M, pure RoPE, fixed fast UNK calibration)
  - TestA-MB-Cavity: 100% FROZEN per-sentence ModernBERT-base + lightweight trainable 0-BPTT Cavity Factor Graph!
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from arena import NODE_UNK, check_assignment_consistency, solve_signed_graph, _make_component_edges
from baselines import RMSNorm, TransformerBlock, count_params
import stage2_prose as s2p
from stage2_factor_graph import (
    CavityFactorGraphEnergy,
    CavityFactorLayer,
    collate_bipartite,
    eval_cavity,
    phase1_ising_cavity_loss,
)

# Completely UNSEEN English synonyms + syntax for true zero-shot NLP OOD!
SAME_UNSEEN = [
    "official investigators confirmed that {A} is a loyal ally of {B} .",
    "despite the debate , it is false that {A} is a rival of {B} .",
    "{A} and {B} are close partners in the identical coalition .",
    "witnesses testified that {A} supports the exact faction of {B} .",
]

DIFF_UNSEEN = [
    "official investigators confirmed that {A} is a bitter rival of {B} .",
    "despite the debate , it is false that {A} is an ally of {B} .",
    "{A} and {B} are bitter enemies belonging to conflicting camps .",
    "witnesses testified that {A} opposes the faction of {B} .",
]

ANCHOR_0_UNSEEN = [
    "witnesses swore that {A} wears the red badge .",
    "it is untrue that {A} joined the blue squad .",
]

ANCHOR_1_UNSEEN = [
    "witnesses swore that {A} wears the blue badge .",
    "it is untrue that {A} joined the red squad .",
]

DISTRACTORS_UNSEEN = [
    "meanwhile , {A} and {B} sat quietly near the window .",
    "a courier handed a sealed envelope to {A} before lunch .",
]


@dataclass
class TextProseEpisode:
    sentences: List[str]            # raw natural English sentences!
    names: List[str]                # query entity names, length N
    node_labels: List[int]          # length N in {0, 1, 2=UNK}
    valid_coloring: List[int]
    is_sat: int
    edges: List[Tuple[int, int, int]]
    anchors: List[Tuple[int, int]]
    max_hop: int
    n_nodes: int
    # Also keep word-id encoding for TestA-Scratch (OOV words map to PAD/0 cleanly)
    scratch_tokens: List[int]


def generate_text_episode(rng: random.Random, regime: str) -> TextProseEpisode:
    if regime == "train_id":
        n = rng.randint(3, 8)
        want_unsat = rng.random() < 0.50
        has_unk = (n >= 6) and (rng.random() < 0.40)
        extra_chords = rng.randint(0, 1)
        unseen_lex = False
        n_dist = rng.randint(1, 3)
    elif regime == "val_id":
        n = rng.randint(5, 8)
        want_unsat = rng.random() < 0.50
        has_unk = (n >= 6) and (rng.random() < 0.40)
        extra_chords = rng.randint(0, 1)
        unseen_lex = False
        n_dist = rng.randint(1, 3)
    elif regime == "ood_depth_seen":
        n = rng.randint(11, 15)
        want_unsat = rng.random() < 0.50
        has_unk = rng.random() < 0.40
        extra_chords = 0
        unseen_lex = False
        n_dist = rng.randint(2, 4)
    elif regime == "ood_unseen_lex":
        n = rng.randint(11, 15)
        want_unsat = rng.random() < 0.50
        has_unk = rng.random() < 0.40
        extra_chords = 0
        unseen_lex = True
        n_dist = rng.randint(2, 4)
    elif regime == "multi_sol_unseen":
        n = rng.randint(8, 12)
        want_unsat = False
        has_unk = False
        extra_chords = rng.randint(1, 2)
        unseen_lex = True
        n_dist = rng.randint(1, 3)
    else:
        raise ValueError(regime)

    perm = list(range(n))
    rng.shuffle(perm)
    if has_unk and n >= 6:
        sp = rng.randint(max(3, n // 2), n - 3)
        comps = [perm[:sp], perm[sp:]]
    else:
        comps = [perm]

    raw_edges = []
    cyc_e = None
    for ic, comp in enumerate(comps):
        ce = _make_component_edges(comp, rng, target_cycle_len=len(comp) if len(comp) >= 3 else None, extra_edges=extra_chords)
        if ic == 0 and len(comp) >= 3:
            cyc_e = (min(comp[0], comp[-1]), max(comp[0], comp[-1]))
        raw_edges.extend(ce)

    s_true = [rng.randint(0, 1) for _ in range(n)]
    edges = [(u, v, s_true[u] ^ s_true[v]) for (u, v) in raw_edges]
    anchors = []
    if regime != "multi_sol_unseen":
        anchors.append((comps[0][0], s_true[comps[0][0]]))
        if regime == "train_id" and len(comps[0]) >= 4 and rng.random() < 0.35:
            anchors.append((comps[0][len(comps[0]) // 2], s_true[comps[0][len(comps[0]) // 2]]))

    if want_unsat and len(edges) > 0:
        fidx = next((i for i, (u, v, r) in enumerate(edges) if (min(u, v), max(u, v)) == cyc_e), rng.randrange(len(edges)))
        u, v, r = edges[fidx]
        edges[fidx] = (u, v, 1 - r)

    is_sat, nl, vc, mh = solve_signed_graph(n, edges, anchors)
    if want_unsat and is_sat == 1:
        for i, (u, v, r) in enumerate(edges):
            te = list(edges)
            te[i] = (u, v, 1 - r)
            s2, n2, v2, m2 = solve_signed_graph(n, te, anchors)
            if s2 == 0:
                edges, is_sat, nl, vc, mh = te, s2, n2, v2, m2
                break

    chosen = rng.sample(s2p.NAMES, n)
    qo = list(range(n))
    rng.shuffle(qo)
    inv = [0] * n
    for ni, oi in enumerate(qo):
        inv[oi] = ni
    re_names = [chosen[o] for o in qo]
    re_nl = [nl[o] for o in qo]
    re_vc = [vc[o] for o in qo]
    re_edges = [(inv[u], inv[v], r) for (u, v, r) in edges]
    re_anchors = [(inv[u], val) for (u, val) in anchors]

    same_p = SAME_UNSEEN if unseen_lex else s2p.SAME_TRAIN
    diff_p = DIFF_UNSEEN if unseen_lex else s2p.DIFF_TRAIN
    a0_p = ANCHOR_0_UNSEEN if unseen_lex else s2p.ANCHOR_0_TRAIN
    a1_p = ANCHOR_1_UNSEEN if unseen_lex else s2p.ANCHOR_1_TRAIN
    dp_p = DISTRACTORS_UNSEEN if unseen_lex else (s2p.DISTRACTORS_PAIR + s2p.DISTRACTORS_SINGLE)

    sents: List[str] = []
    for u, val in re_anchors:
        sents.append(rng.choice(a0_p if val == 0 else a1_p).format(A=re_names[u]))
    for u, v, r in re_edges:
        if rng.random() < 0.5:
            u, v = v, u
        sents.append(rng.choice(same_p if r == 0 else diff_p).format(A=re_names[u], B=re_names[v]))
    for _ in range(n_dist):
        tpl = rng.choice(dp_p)
        if "{B}" in tpl and n >= 2:
            u, v = rng.sample(range(n), 2)
            sents.append(tpl.format(A=re_names[u], B=re_names[v]))
        else:
            u = rng.randrange(n)
            sents.append(tpl.format(A=re_names[u]))
    rng.shuffle(sents)

    # Scratch token IDs (unknown words cleanly mapped to PAD=0 for scratch baseline)
    stoks = [s2p.CLS_ID]
    for s in sents:
        for w in s.split():
            stoks.append(s2p.STOI.get(w, s2p.PAD_ID))
    stoks.append(s2p.QUERY_ID)
    for nm in re_names:
        stoks.append(s2p.STOI[nm])

    return TextProseEpisode(sents, re_names, re_nl, re_vc, is_sat, re_edges, re_anchors, mh, n, stoks)


class TextProseDataset(Dataset):
    def __init__(self, n_samples: int, regime: str, seed: int):
        self.regime = regime
        rng = random.Random(seed)
        self.episodes = [generate_text_episode(rng, regime) for _ in range(n_samples)]

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        return self.episodes[i]


# ---------------- Word-Level Alignment Helper for BPE ModernBERT ----------------

def tokenize_clauses_word_aligned(
    episodes: List[TextProseEpisode],
    tokenizer,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Tokenize sentences with ModernBERT BPE while tracking exact word-index pooling and query entity spans.

    Zero hardcoded names: binds multi-subword entities cleanly via subword-pooled frozen ModernBERT input embeddings!
    """
    B = len(episodes)
    flat_sents: List[str] = []
    sent_counts = [len(ep.sentences) for ep in episodes]
    max_c = max(sent_counts)
    max_n = max(ep.n_nodes for ep in episodes)

    # Flatten all sentences as pre-split word lists so word_ids() maps every BPE subword to its exact word!
    word_lists: List[List[str]] = []
    for ep in episodes:
        for s in ep.sentences:
            word_lists.append(s.split())

    enc = tokenizer(word_lists, is_split_into_words=True, padding=True, truncation=True, max_length=40, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)            # (S_tot, L_bpe)
    attention_mask = enc["attention_mask"].to(device)  # (S_tot, L_bpe)

    # Build word pooling indices: map each sentence's BPE tokens -> word positions 0..max_w-1
    max_w = max(len(wl) for wl in word_lists)
    S_tot, L_bpe = input_ids.shape
    bpe_to_word = torch.full((S_tot, L_bpe), -1, dtype=torch.long)
    word_valid = torch.zeros((B, max_c, max_w), dtype=torch.bool)
    clause_valid = torch.zeros((B, max_c), dtype=torch.bool)
    flat_to_bc = torch.zeros((S_tot, 2), dtype=torch.long)

    s_ptr = 0
    for b, ep in enumerate(episodes):
        for c in range(len(ep.sentences)):
            clause_valid[b, c] = True
            flat_to_bc[s_ptr, 0] = b
            flat_to_bc[s_ptr, 1] = c
            wids = enc.word_ids(batch_index=s_ptr)
            nw = len(word_lists[s_ptr])
            word_valid[b, c, :nw] = True
            for t_idx, wid in enumerate(wids):
                if wid is not None and wid < max_w:
                    bpe_to_word[s_ptr, t_idx] = wid
            s_ptr += 1

    # Tokenize query entity names with the SAME tokenizer (to get frozen embedding vector for each query entity!)
    flat_qnames = [nm for ep in episodes for nm in ep.names]
    q_enc = tokenizer([[nm] for nm in flat_qnames], is_split_into_words=True, padding=True, return_tensors="pt")
    q_input_ids = q_enc["input_ids"].to(device)
    q_attn_mask = q_enc["attention_mask"].to(device)
    # Exclude special [CLS]/[SEP] tokens when averaging subwords of each entity name
    q_sub_mask = torch.zeros_like(q_attn_mask, dtype=torch.bool)
    for idx_q in range(len(flat_qnames)):
        wids = q_enc.word_ids(batch_index=idx_q)
        for ti, wid in enumerate(wids):
            if wid is not None:
                q_sub_mask[idx_q, ti] = True

    node_mask = torch.zeros((B, max_n), dtype=torch.bool)
    node_labels = torch.full((B, max_n), -100, dtype=torch.long)
    is_sat = torch.zeros((B,), dtype=torch.long)
    q_to_bn = torch.zeros((len(flat_qnames), 2), dtype=torch.long)
    q_ptr = 0
    for b, ep in enumerate(episodes):
        N = ep.n_nodes
        node_mask[b, :N] = True
        if ep.is_sat == 1:
            node_labels[b, :N] = torch.tensor(ep.node_labels, dtype=torch.long)
        is_sat[b] = ep.is_sat
        for i in range(N):
            q_to_bn[q_ptr, 0] = b
            q_to_bn[q_ptr, 1] = i
            q_ptr += 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "bpe_to_word": bpe_to_word.to(device),
        "flat_to_bc": flat_to_bc.to(device),
        "word_valid": word_valid.to(device),
        "clause_valid": clause_valid.to(device),
        "max_c": max_c,
        "max_w": max_w,
        "q_input_ids": q_input_ids,
        "q_sub_mask": q_sub_mask.to(device),
        "q_to_bn": q_to_bn.to(device),
        "node_mask": node_mask.to(device),
        "node_labels": node_labels.to(device),
        "is_sat": is_sat.to(device),
        "episodes": episodes,
    }


def pool_subwords_to_words(
    sub_h: torch.Tensor,       # (S_tot, L_bpe, D)
    bpe_to_word: torch.Tensor, # (S_tot, L_bpe) in -1..max_w-1
    flat_to_bc: torch.Tensor,  # (S_tot, 2)
    B: int,
    max_c: int,
    max_w: int,
) -> torch.Tensor:
    """Mean-pool BPE subword states into word-level tensor (B, max_c, max_w, D)."""
    S_tot, L_bpe, D = sub_h.shape
    w_sum = torch.zeros((S_tot, max_w, D), device=sub_h.device, dtype=torch.float32)
    w_cnt = torch.zeros((S_tot, max_w, 1), device=sub_h.device, dtype=torch.float32)

    valid = bpe_to_word >= 0
    idx = bpe_to_word.clamp(min=0).unsqueeze(-1).expand(S_tot, L_bpe, D)
    src = sub_h.float() * valid.unsqueeze(-1).float()
    w_sum.scatter_add_(1, idx, src)
    w_cnt.scatter_add_(1, bpe_to_word.clamp(min=0).unsqueeze(-1), valid.unsqueeze(-1).float())
    w_mean = w_sum / w_cnt.clamp(min=1.0)  # (S_tot, max_w, D)

    out = torch.zeros((B, max_c, max_w, D), device=sub_h.device, dtype=sub_h.dtype)
    out[flat_to_bc[:, 0], flat_to_bc[:, 1]] = w_mean.to(sub_h.dtype)
    return out


# ---------------- Model 1: Pretrained Frozen ModernBERT + 0-BPTT Hollow-Cavity Factor Graph ----------------

class PretrainedCavityFactorGraph(nn.Module):
    """100% FROZEN per-sentence ModernBERT-base + trainable 0-BPTT Hollow-Cavity Factor Graph (~1.2M trainable)."""

    def __init__(self, mb_model: nn.Module, d_model: int = 192, n_heads: int = 6, d_ff: int = 512, n_trajectories: int = 8):
        super().__init__()
        self.mb = mb_model
        for p in self.mb.parameters():
            p.requires_grad_(False)
        self.mb.eval()

        mb_dim = mb_model.config.hidden_size  # 768
        self.d_model = d_model
        self.n_trajectories = n_trajectories

        # Sharp tied-embedding cosine binding using ModernBERT's FROZEN input subword embeddings!
        self.bind_scale = nn.Parameter(torch.tensor(18.0))
        self.bind_null = nn.Parameter(torch.tensor(11.0))

        # Lightweight trainable adapter (768 -> 192) + 1 pure RoPE refinement layer + Hollow-Cavity Factor Layer!
        self.in_proj = nn.Sequential(RMSNorm(mb_dim), nn.Linear(mb_dim, d_model))
        self.adapt_blk = TransformerBlock(d_model, n_heads, d_ff)
        self.adapt_norm = RMSNorm(d_model)

        self.cavity_layer = CavityFactorLayer(d_model, n_heads, d_ff, k_in=2)  # spin + obs
        self.msg_norm = RMSNorm(d_model)
        self.msg_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.msg_head.weight, std=0.02)
        nn.init.zeros_(self.msg_head.bias)

        # Tiny detached readout heads (0-BPTT!)
        self.sat_head = nn.Linear(6, 2)
        self.node_head = nn.Linear(5, 3)

    def encode_clauses(self, batch: Dict[str, torch.Tensor]):
        B = batch["clause_valid"].size(0)
        max_c, max_w = batch["max_c"], batch["max_w"]
        max_n = batch["node_mask"].size(1)

        with torch.no_grad():
            self.mb.eval()
            # 1. Contextual sentence encodings from FROZEN ModernBERT (preserves 100% of English semantics!)
            mb_out = self.mb(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
            # 2. Frozen static input embeddings for crisp multi-subword entity matching!
            emb_layer = self.mb.get_input_embeddings()
            sub_e = emb_layer(batch["input_ids"])
            q_sub_e = emb_layer(batch["q_input_ids"])

            h_mb = pool_subwords_to_words(mb_out, batch["bpe_to_word"], batch["flat_to_bc"], B, max_c, max_w)
            w_e = pool_subwords_to_words(sub_e, batch["bpe_to_word"], batch["flat_to_bc"], B, max_c, max_w)

            q_m = batch["q_sub_mask"].unsqueeze(-1).float()
            q_mean = (q_sub_e.float() * q_m).sum(dim=1) / q_m.sum(dim=1).clamp(min=1.0)
            q_e = torch.zeros((B, max_n, q_mean.size(-1)), device=q_mean.device, dtype=torch.float32)
            q_e[batch["q_to_bn"][:, 0], batch["q_to_bn"][:, 1]] = q_mean

            # Normalized static word-vs-entity cosine similarity: +1.0 for exact name match, ~0 otherwise!
            cos_sim = torch.einsum("bcld,bnd->bcln", F.normalize(w_e.float(), dim=-1, eps=1e-6), F.normalize(q_e, dim=-1, eps=1e-6))

        # Learnable sharp binding with null slot
        logits = (cos_sim * self.bind_scale.clamp(min=4.0, max=40.0)).masked_fill(~batch["node_mask"][:, None, None, :], -1e4)
        null_col = self.bind_null.clamp(min=2.0, max=25.0).view(1, 1, 1, 1).expand(B, max_c, max_w, 1)
        A_bind = torch.softmax(torch.cat([logits, null_col], dim=-1), dim=-1)[..., :-1]
        A_bind = A_bind * (batch["word_valid"] & batch["clause_valid"].unsqueeze(-1)).unsqueeze(-1).float()

        # Exact cavity mask (excludes self + same-entity tokens + PAD)
        same_ent = torch.einsum("bcln,bcmn->bclm", A_bind.detach(), A_bind.detach()) > 0.35
        eye_w = torch.eye(max_w, device=cos_sim.device, dtype=torch.bool)[None, None, :, :]
        cav_mask = batch["word_valid"][:, :, None, :] & (~eye_w) & (~same_ent)

        # Trainable projection + 1 sentence-local RoPE block
        x = self.in_proj(h_mb.to(self.in_proj[0].weight.dtype)).view(B * max_c, max_w, self.d_model)
        m_flat = batch["word_valid"].view(B * max_c, max_w).clone()
        empty_c = ~m_flat.any(dim=-1)
        if empty_c.any():
            m_flat[empty_c, 0] = True
        x = self.adapt_norm(self.adapt_blk(x, m_flat)).view(B, max_c, max_w, self.d_model)
        h_c = x * batch["clause_valid"][:, :, None, None].to(x.dtype)
        return h_c, A_bind, cav_mask

    def compute_cavity_messages(self, h_c, A_bind, cav_mask, clause_valid, belief, obs_flag):
        has_traj = (belief.dim() == 4)
        B, C, Ls, D = h_c.shape
        if has_traj:
            M = belief.size(1)
            b_aug = torch.cat([belief, obs_flag], dim=-1)
            p_tok = torch.einsum("bcln,bmnk->bmclk", A_bind.to(b_aug.dtype), b_aug).reshape(B * M * C, Ls, 2)
            h_rep = h_c.unsqueeze(1).expand(B, M, C, Ls, D).reshape(B * M * C, Ls, D)
            cm_rep = cav_mask.unsqueeze(1).expand(B, M, C, Ls, Ls).reshape(B * M * C, 1, Ls, Ls)
            y = self.cavity_layer(h_rep, p_tok, cm_rep)
            out_tok = self.msg_head(self.msg_norm(y)).view(B, M, C, Ls, 1).float()
            return torch.einsum("bcln,bmclk->bmcnk", A_bind.float(), out_tok) * clause_valid.float()[:, None, :, None, None]
        else:
            b_aug = torch.cat([belief, obs_flag], dim=-1)
            p_tok = torch.einsum("bcln,bnk->bclk", A_bind.to(b_aug.dtype), b_aug).reshape(B * C, Ls, 2)
            y = self.cavity_layer(h_c.reshape(B * C, Ls, D), p_tok, cav_mask.reshape(B * C, 1, Ls, Ls))
            out_tok = self.msg_head(self.msg_norm(y)).view(B, C, Ls, 1).float()
            return torch.einsum("bcln,bclk->bcnk", A_bind.float(), out_tok) * clause_valid.float()[:, :, None, None]

    @torch.no_grad()
    def relax_ising(self, h_c, A_bind, cav_mask, clause_valid, node_mask, n_steps: int):
        B, C, Ls, _ = h_c.shape
        N = node_mask.size(1)
        M = self.n_trajectories
        nm = node_mask.float()[:, None, :, None]
        s = torch.randn((B, M, N, 1), device=h_c.device, dtype=torch.float32) * 0.03 * nm
        damping = 0.55
        for t in range(n_steps):
            frac = t / max(1, n_steps - 1)
            beta = 0.8 + 2.4 * (frac ** 1.2)
            obs = s.abs().clamp(0.0, 1.0) * nm
            m_ci = self.compute_cavity_messages(h_c, A_bind, cav_mask, clause_valid, s, obs)
            field = m_ci.sum(dim=2)
            if frac < 0.25:
                field = field + torch.randn_like(field) * (0.08 * (1.0 - 4.0 * frac))
            s = ((1.0 - damping) * s + damping * torch.tanh(beta * field)) * nm

        s_hard = torch.where(s >= 0, 1.0, -1.0) * nm
        m_hard = self.compute_cavity_messages(h_c, A_bind, cav_mask, clause_valid, s_hard, nm.expand(B, M, N, 1))
        m_sq = m_hard.squeeze(-1)
        sh_sq = s_hard.squeeze(-1).unsqueeze(2)
        viol = F.relu(-m_sq * sh_sq - 0.3) * clause_valid.float()[:, None, :, None] * node_mask.float()[:, None, None, :]
        sum_frust = viol.sum(dim=(-2, -1))
        max_frust = viol.amax(dim=(-2, -1))
        cnt_frust = (viol > 0.5).float().sum(dim=(-2, -1))
        mean_frust = sum_frust / (m_sq.abs().sum(dim=(-2, -1))).clamp(min=1.0)
        max_clash = (torch.minimum(F.relu(m_sq).sum(dim=2), F.relu(-m_sq).sum(dim=2)) * node_mask.float().unsqueeze(1)).amax(dim=-1)

        best_m = sum_frust.argmin(dim=1)
        bi = torch.arange(B, device=h_c.device)
        mean_abs_s = (s.squeeze(-1).abs().sum(dim=-1) / node_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)).mean(dim=1)
        sat_feats = torch.stack([
            torch.log1p(sum_frust[bi, best_m]),
            torch.log1p(max_frust[bi, best_m]),
            mean_frust[bi, best_m],
            torch.log1p(cnt_frust[bi, best_m]),
            torch.log1p(max_clash[bi, best_m]),
            mean_abs_s,
        ], dim=-1)
        return s.squeeze(-1), sat_feats, best_m

    def extract_readout_feats(self, batch: Dict[str, torch.Tensor], n_steps: int):
        h_c, A_bind, cav = self.encode_clauses(batch)
        s_tr, sat_feats, best_m = self.relax_ising(h_c, A_bind, cav, batch["clause_valid"], batch["node_mask"], n_steps=n_steps)
        ms = s_tr.mean(dim=1)
        ss = s_tr.std(dim=1)
        with torch.no_grad():
            z0 = torch.zeros((s_tr.size(0), s_tr.size(2), 1), device=s_tr.device)
            m0 = self.compute_cavity_messages(h_c, A_bind, cav, batch["clause_valid"], z0, z0).sum(dim=1).squeeze(-1)
        nf = torch.stack([ms, ms.abs(), ss, s_tr.abs().mean(dim=1), torch.log1p(m0.abs())], dim=-1)
        bi = torch.arange(s_tr.size(0), device=s_tr.device)
        return sat_feats, nf, (s_tr[bi, best_m] >= 0).long()

    def forward(self, batch: Dict[str, torch.Tensor], n_steps: int = 24):
        sat_f, node_f, bits = self.extract_readout_feats(batch, n_steps=n_steps)
        return {
            "sat_logits": self.sat_head(sat_f.float()),
            "node_logits": self.node_head(node_f.float()),
            "sampled_bits": bits,
        }


def mb_cavity_phase1_loss(model: PretrainedCavityFactorGraph, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, float]:
    h_c, A_bind, cav = model.encode_clauses(batch)
    nl = batch["node_labels"]
    det = (nl == 0) | (nl == 1)
    unk = (nl == 2)
    if not det.any():
        return torch.tensor(0.0, device=nl.device, requires_grad=True), 0.0
    s_true = torch.where(nl == 1, 1.0, -1.0) * det.float()
    y_bin = (nl == 1).float()
    obs_all = det.float().unsqueeze(-1)

    m_full = model.compute_cavity_messages(h_c, A_bind, cav, batch["clause_valid"], s_true.unsqueeze(-1), obs_all)
    h_full = m_full.sum(dim=1).squeeze(-1)
    keep = (torch.rand_like(s_true) < 0.35).float() * det.float()
    m_part = model.compute_cavity_messages(h_c, A_bind, cav, batch["clause_valid"], (s_true * keep).unsqueeze(-1), keep.unsqueeze(-1))
    h_part = m_part.sum(dim=1).squeeze(-1)
    z0 = torch.zeros_like(s_true).unsqueeze(-1)
    m_0 = model.compute_cavity_messages(h_c, A_bind, cav, batch["clause_valid"], z0, z0)
    h_0 = m_0.sum(dim=1).squeeze(-1)

    loss_pl = (
        F.binary_cross_entropy_with_logits(h_full[det], y_bin[det])
        + 0.5 * F.binary_cross_entropy_with_logits(h_part[det], y_bin[det])
        + 0.35 * F.binary_cross_entropy_with_logits(h_0[det], y_bin[det])
    )
    reg = 0.015 * (m_full.abs().mean() + m_part.abs().mean() + m_0.abs().mean())
    if unk.any():
        reg = reg + 0.1 * h_0[unk].pow(2).mean()
    return loss_pl + reg, loss_pl.item()


# ---------------- Model 2: Full-Document ModernBERT Baseline (Ctrl-MB) ----------------

class FullDocModernBERT(nn.Module):
    """Strong pretrained baseline: feeds ENTIRE story + query names into ModernBERT-base (top 2 layers unfrozen!)."""

    def __init__(self, mb_model: nn.Module):
        super().__init__()
        self.mb = mb_model
        # Freeze lower 20 layers, unfreeze top 2 transformer layers + final norm (~14M trainable params!)
        for p in self.mb.parameters():
            p.requires_grad_(False)
        for layer in self.mb.layers[-2:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        for p in self.mb.final_norm.parameters():
            p.requires_grad_(True)
        h = mb_model.config.hidden_size
        self.sat_head = nn.Linear(h, 2)
        self.node_head = nn.Linear(h, 3)

    def forward(self, input_ids, attention_mask, query_first_bpe):
        out = self.mb(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        B, N = query_first_bpe.shape
        q_h = torch.gather(out, dim=1, index=query_first_bpe.unsqueeze(-1).expand(B, N, out.size(-1)))
        return {"sat_logits": self.sat_head(out[:, 0].float()), "node_logits": self.node_head(q_h.float())}


def collate_fulldoc_mb(episodes: List[TextProseEpisode], tokenizer, device: torch.device):
    B = len(episodes)
    max_n = max(ep.n_nodes for ep in episodes)
    word_lists = []
    q_word_starts = []
    for ep in episodes:
        story_words = []
        for s in ep.sentences:
            story_words.extend(s.split())
        story_words.append("query")
        q_word_starts.append(len(story_words))
        story_words.extend(ep.names)
        word_lists.append(story_words)

    enc = tokenizer(word_lists, is_split_into_words=True, padding=True, truncation=True, max_length=384, return_tensors="pt")
    q_pos = torch.zeros((B, max_n), dtype=torch.long)
    node_labels = torch.full((B, max_n), -100, dtype=torch.long)
    is_sat = torch.zeros((B,), dtype=torch.long)
    for b, ep in enumerate(episodes):
        wids = enc.word_ids(batch_index=b)
        w2first = {}
        for ti, wid in enumerate(wids):
            if wid is not None and wid not in w2first:
                w2first[wid] = ti
        qs = q_word_starts[b]
        for i in range(ep.n_nodes):
            q_pos[b, i] = w2first.get(qs + i, 0)
        if ep.is_sat == 1:
            node_labels[b, :ep.n_nodes] = torch.tensor(ep.node_labels, dtype=torch.long)
        is_sat[b] = ep.is_sat
    return {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "query_first_bpe": q_pos.to(device),
        "node_labels": node_labels.to(device),
        "is_sat": is_sat.to(device),
        "episodes": episodes,
    }


def eval_generic(predict_fn, ds: TextProseDataset, batch_size: int = 32) -> Dict[str, float]:
    sat_ok = sat_tot = node_ok = node_tot = det_ok = det_tot = unk_ok = unk_tot = ex_ok = ex_tot = ms_ok = ms_tot = 0
    ms_edge_sum = 0.0
    for st in range(0, len(ds), batch_size):
        eps = [ds[i] for i in range(st, min(len(ds), st + batch_size))]
        out = predict_fn(eps)
        sp = out["sat_logits"].argmax(-1).cpu()
        np = out["node_logits"].argmax(-1).cpu()
        for bi, ep in enumerate(eps):
            N = ep.n_nodes
            sat_tot += 1
            if sp[bi].item() == ep.is_sat:
                sat_ok += 1
            if ep.is_sat == 1:
                ex_tot += 1
                pred_l = np[bi, :N].tolist()
                if sp[bi].item() == 1 and pred_l == ep.node_labels:
                    ex_ok += 1
                for i in range(N):
                    node_tot += 1
                    if pred_l[i] == ep.node_labels[i]:
                        node_ok += 1
                    if ep.node_labels[i] == NODE_UNK:
                        unk_tot += 1
                        if pred_l[i] == NODE_UNK:
                            unk_ok += 1
                    else:
                        det_tot += 1
                        if pred_l[i] == ep.node_labels[i]:
                            det_ok += 1
            if ds.regime == "multi_sol_unseen":
                ms_tot += 1
                bits = out["sampled_bits"][bi, :N].cpu().tolist() if "sampled_bits" in out else out["node_logits"][bi, :N, :2].argmax(-1).cpu().tolist()
                ok, frac = check_assignment_consistency(bits, ep.edges, ep.anchors)
                if ok: ms_ok += 1
                ms_edge_sum += frac
    r = {
        "sat_acc": sat_ok / max(1, sat_tot),
        "node_acc": node_ok / max(1, node_tot),
        "det_acc": det_ok / max(1, det_tot) if det_tot > 0 else float("nan"),
        "unk_acc": unk_ok / max(1, unk_tot) if unk_tot > 0 else float("nan"),
        "ep_exact": ex_ok / max(1, ex_tot),
    }
    if ms_tot > 0:
        r["multisol_exact"] = ms_ok / ms_tot
        r["multisol_edge_acc"] = ms_edge_sum / ms_tot
    return r


def fast_convex_calib(sat_head, node_head, feat_batches: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Cache detached physics features from ~600 train episodes, then run 300 exact Adam steps in < 0.3 seconds!"""
    opt = torch.optim.Adam(list(sat_head.parameters()) + list(node_head.parameters()), lr=3e-2)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for sf, nf, isat, nl in feat_batches:
            ls = F.cross_entropy(sat_head(sf), isat)
            vn = nl != -100
            ln = F.cross_entropy(node_head(nf[vn]), nl[vn]) if vn.any() else 0.0
            tot = tot + ls + ln
        (tot / len(feat_batches)).backward()
        opt.step()
    print(f"  [fast_calib] 300 convex steps on {len(feat_batches)} cached batches, final_loss={(tot/len(feat_batches)).item():.4f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Building Stage-3 Test A datasets...")
    splits = {
        "train": TextProseDataset(12000, "train_id", seed=11001),
        "val_id": TextProseDataset(600, "val_id", seed=12001),
        "ood_depth_seen": TextProseDataset(600, "ood_depth_seen", seed=13001),
        "ood_unseen_lex": TextProseDataset(600, "ood_unseen_lex", seed=14001),
        "multi_sol_unseen": TextProseDataset(400, "multi_sol_unseen", seed=15001),
    }
    print("Sample OOD UNSEEN-LEX story:", " ".join(splits["ood_unseen_lex"][0].sentences[:4]))

    tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base", local_files_only=True)
    results = {}

    # ---------------- 1. Ctrl-MB: Full-Doc ModernBERT-base (top 2 layers unfrozen, 120s) ----------------
    print("\n================ 1. CTRL-MB: FULL-DOC MODERNBERT-BASE (120s) ================")
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    mb_ctrl = AutoModel.from_pretrained("answerdotai/ModernBERT-base", local_files_only=True, dtype=torch.bfloat16)
    ctrl_model = FullDocModernBERT(mb_ctrl).to(device)
    np_ctrl = count_params(ctrl_model)
    opt_c = torch.optim.AdamW([p for p in ctrl_model.parameters() if p.requires_grad], lr=2e-4, weight_decay=1e-2)
    t0 = time.perf_counter(); steps = 0; last_l = 0.0
    print(f"[ctrl_mb_fulldoc] trainable_params={np_ctrl:,} budget=120s")
    ctrl_model.train()
    while time.perf_counter() - t0 < 120.0:
        idxs = list(range(len(splits["train"])))
        random.Random(42 + steps).shuffle(idxs)
        for st in range(0, len(idxs), 32):
            if time.perf_counter() - t0 >= 120.0: break
            steps += 1
            eps_b = [splits["train"][i] for i in idxs[st:st + 32]]
            b = collate_fulldoc_mb(eps_b, tokenizer, device)
            opt_c.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ctrl_model(b["input_ids"], b["attention_mask"], b["query_first_bpe"])
                vn = b["node_labels"] != -100
                loss = F.cross_entropy(out["sat_logits"], b["is_sat"]) + (F.cross_entropy(out["node_logits"][vn], b["node_labels"][vn]) if vn.any() else 0.0)
            loss.backward(); torch.nn.utils.clip_grad_norm_(ctrl_model.parameters(), 1.0); opt_c.step()
            last_l = loss.item()
            if steps % 250 == 0:
                print(f"  [ctrl_mb] step={steps} t={time.perf_counter()-t0:.1f}s loss={last_l:.4f}")

    ctrl_model.eval()
    @torch.no_grad()
    def pred_ctrl(eps_b):
        b = collate_fulldoc_mb(eps_b, tokenizer, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return ctrl_model(b["input_ids"], b["attention_mask"], b["query_first_bpe"])

    res_ctrl = {"trainable_params": np_ctrl, "steps": steps, "final_loss": round(last_l, 4), "evals": {}}
    for k in ("val_id", "ood_depth_seen", "ood_unseen_lex", "multi_sol_unseen"):
        ev = eval_generic(pred_ctrl, splits[k], batch_size=32)
        res_ctrl["evals"][k] = ev
        print(f"  [ctrl_mb {k}] sat={ev['sat_acc']:.3f} node={ev['node_acc']:.3f} det={ev['det_acc']:.3f} unk={ev['unk_acc']:.3f} ex={ev['ep_exact']:.3f}" + (f" ms={ev['multisol_exact']:.3f}" if "multisol_exact" in ev else ""))
    results["ctrl_mb_fulldoc"] = res_ctrl
    del ctrl_model, mb_ctrl
    torch.cuda.empty_cache()

    # ---------------- 2. TestA-Scratch: CavityFactorGraph from scratch (fixed UNK calib, 120s) ----------------
    print("\n================ 2. TESTA-SCRATCH: CAVITY FACTOR GRAPH FROM SCRATCH (120s) ================")
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    dot_id = s2p.STOI["."]
    class ScratchWrap:
        def __init__(self, ep: TextProseEpisode):
            self.tokens = ep.scratch_tokens
            self.node_labels = ep.node_labels
            self.is_sat = ep.is_sat
            self.n_nodes = ep.n_nodes
    sc_train = [ScratchWrap(ep) for ep in splits["train"].episodes]
    collate_sc = lambda b: collate_bipartite(b, dot_id, s2p.CLS_ID, s2p.QUERY_ID, s2p.PAD_ID)
    ld_sc = DataLoader(sc_train, batch_size=64, shuffle=True, collate_fn=collate_sc)

    sc_model = CavityFactorGraphEnergy(
        vocab_size=s2p.PROSE_VOCAB_SIZE, mode="ising", k_states=1, d_model=192, n_heads=6, d_ff=512, n_enc_layers=3, default_steps=24, n_trajectories=8
    ).to(device)
    np_sc = count_params(sc_model)
    opt_s = torch.optim.AdamW(sc_model.parameters(), lr=1e-3, weight_decay=1e-2)
    t0 = time.perf_counter(); steps = 0; last_pl = 0.0
    print(f"[testA_scratch] params={np_sc:,} budget=120s (p1=110s + fast convex calib)")
    sc_model.train()
    while time.perf_counter() - t0 < 110.0:
        for b in ld_sc:
            if time.perf_counter() - t0 >= 110.0: break
            steps += 1
            el = time.perf_counter() - t0
            lr = 1e-3 * (steps / 150.0) if steps <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / 110.0))))
            for pg in opt_s.param_groups: pg["lr"] = lr
            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, plv = phase1_ising_cavity_loss(sc_model, b, device)
            loss.backward(); torch.nn.utils.clip_grad_norm_(sc_model.parameters(), 1.0); opt_s.step()
            last_pl = plv
            if steps % 500 == 0:
                print(f"  [scratch] step={steps} t={time.perf_counter()-t0:.1f}s pl={last_pl:.4f}")

    # Fast cached convex calibration (300 steps on 12 batches = 768 episodes in ~5s!)
    sc_model.eval()
    cached_sc = []
    with torch.no_grad():
        for idx_c, b in enumerate(ld_sc):
            if idx_c >= 12: break
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sf, nf, _ = sc_model.extract_readout_feats(b, device, n_steps=24)
            cached_sc.append((sf.float(), nf.float(), b["is_sat"].to(device), b["node_labels"].to(device)))
    fast_convex_calib(sc_model.sat_head, sc_model.node_head, cached_sc)

    @torch.no_grad()
    def pred_sc(eps_b, n_steps=32):
        b = collate_sc([ScratchWrap(e) for e in eps_b])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return sc_model(b, device, n_steps=n_steps)

    res_sc = {"params": np_sc, "steps": steps, "final_pl": round(last_pl, 4), "evals": {}}
    for k in ("val_id", "ood_depth_seen", "ood_unseen_lex", "multi_sol_unseen"):
        ev = eval_generic(lambda e: pred_sc(e, n_steps=32), splits[k], batch_size=64)
        res_sc["evals"][k] = ev
        print(f"  [testA_scratch T=32 {k}] sat={ev['sat_acc']:.3f} node={ev['node_acc']:.3f} det={ev['det_acc']:.3f} unk={ev['unk_acc']:.3f} ex={ev['ep_exact']:.3f}" + (f" ms={ev['multisol_exact']:.3f}" if "multisol_exact" in ev else ""))
    results["testA_scratch"] = res_sc
    del sc_model
    torch.cuda.empty_cache()

    # ---------------- 3. TestA-MB-Cavity: FROZEN ModernBERT per-sentence + 0-BPTT Cavity (120s) ----------------
    print("\n================ 3. TESTA-MB-CAVITY: FROZEN MODERNBERT + 0-BPTT CAVITY (120s) ================")
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    mb_frz = AutoModel.from_pretrained("answerdotai/ModernBERT-base", local_files_only=True, dtype=torch.bfloat16)
    mb_cav = PretrainedCavityFactorGraph(mb_frz, d_model=192, n_heads=6, d_ff=512, n_trajectories=8).to(device)
    np_mc = count_params(mb_cav)
    opt_m = torch.optim.AdamW([p for p in mb_cav.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    t0 = time.perf_counter(); steps = 0; last_pl = 0.0
    print(f"[testA_mb_cavity] trainable_params={np_mc:,} (ModernBERT 100% FROZEN!) budget=120s (p1=108s + fast calib)")
    mb_cav.train()
    while time.perf_counter() - t0 < 108.0:
        idxs = list(range(len(splits["train"])))
        random.Random(142 + steps).shuffle(idxs)
        for st in range(0, len(idxs), 32):
            if time.perf_counter() - t0 >= 108.0: break
            steps += 1
            el = time.perf_counter() - t0
            lr = 1e-3 * (steps / 120.0) if steps <= 120 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / 108.0))))
            for pg in opt_m.param_groups: pg["lr"] = lr
            eps_b = [splits["train"][i] for i in idxs[st:st + 32]]
            b = tokenize_clauses_word_aligned(eps_b, tokenizer, device)
            opt_m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, plv = mb_cavity_phase1_loss(mb_cav, b)
            loss.backward(); torch.nn.utils.clip_grad_norm_(mb_cav.parameters(), 1.0); opt_m.step()
            last_pl = plv
            if steps % 200 == 0:
                print(f"  [mb_cavity] step={steps} t={time.perf_counter()-t0:.1f}s pl={last_pl:.4f}")

    # Fast cached convex calibration (20 batches = 640 episodes)
    mb_cav.eval()
    cached_mc = []
    with torch.no_grad():
        for idx_c in range(20):
            eps_b = [splits["train"][idx_c * 32 + j] for j in range(32)]
            b = tokenize_clauses_word_aligned(eps_b, tokenizer, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sf, nf, _ = mb_cav.extract_readout_feats(b, n_steps=24)
            cached_mc.append((sf.float(), nf.float(), b["is_sat"], b["node_labels"]))
    fast_convex_calib(mb_cav.sat_head, mb_cav.node_head, cached_mc)

    @torch.no_grad()
    def pred_mc(eps_b, n_steps=32):
        b = tokenize_clauses_word_aligned(eps_b, tokenizer, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return mb_cav(b, n_steps=n_steps)

    res_mc = {"trainable_params": np_mc, "steps": steps, "final_pl": round(last_pl, 4), "evals": {}}
    for ns in [16, 32, 64]:
        res_mc["evals"][f"T={ns}"] = {}
        for k in ("val_id", "ood_depth_seen", "ood_unseen_lex", "multi_sol_unseen"):
            ev = eval_generic(lambda e, s=ns: pred_mc(e, n_steps=s), splits[k], batch_size=32)
            res_mc["evals"][f"T={ns}"][k] = ev
            if ns in (32, 64):
                print(f"  [testA_mb_cavity T={ns} {k}] sat={ev['sat_acc']:.3f} node={ev['node_acc']:.3f} det={ev['det_acc']:.3f} unk={ev['unk_acc']:.3f} ex={ev['ep_exact']:.3f}" + (f" ms={ev['multisol_exact']:.3f}" if "multisol_exact" in ev else ""))
    results["testA_mb_cavity"] = res_mc

    out_path = os.path.join(os.path.dirname(__file__), "results", "stage3_testA_pretrained_prose.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
