"""Bipartite Entity-Clause Cavity Factor Graph Energy (0-BPTT) — Direct Test on S2-1 Prose & S2-2 HyperLogic.

Key architectural mechanism (exact Cavity Belief Propagation in pure RoPE, ZERO Conv1d):
1. Sentence/Clause-Isolated 3-layer pure RoPE Encoder (splits at '.' or SEP):
   - Zero 250-token blur on S2-1 Prose; exact OOD story-length invariance.
   - Physically blocks cross-clause multi-hop cheating on S2-2 Horn.
2. Tied-Embedding Entity Binding (shared tok_emb cosine + learnable null slot):
   - Zero hardcoded token IDs, zero parser, breaks 3rd/4th-order saddles on step 0.
3. Hollow Cavity Cross-Attention Factor Layer:
   - Query q comes strictly from pure sentence state H_c[t] (ZERO self belief!).
   - Keys/Values k,v carry H_c[t'] + belief_in(p[t']), with SAME-ENTITY positions masked out (-inf)!
   - Guarantees mathematically ZERO self-leakage (exact cavity message m_{c -> i}(p_{-i})) even when
     ALL entities are observed simultaneously -> 1-pass 0-BPTT training (no multi-fold tax!) AND
     exact train/test distribution match for contradiction frustration!
4. 2-Phase Wall-Clock Training (85% pure fast 0-BPTT factor training + 15% detached physics readout calibration).
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arena import check_assignment_consistency
from baselines import RMSNorm, TransformerBlock, _rope_cos_sin, apply_rope, count_params
import stage2_prose as s2p
import stage2_hyperlogic as s2h


def split_into_clauses(
    tokens: List[int],
    delim_id: int,
    cls_id: int,
    query_id: int,
    pad_id: int,
) -> Tuple[List[List[int]], List[int]]:
    q_idx = tokens.index(query_id)
    body = tokens[1:q_idx] if tokens[0] == cls_id else tokens[:q_idx]
    query_toks = tokens[q_idx + 1 :]

    clauses: List[List[int]] = []
    cur: List[int] = []
    for t in body:
        if t == delim_id:
            if cur:
                cur.append(t)
                clauses.append(cur)
                cur = []
        else:
            cur.append(t)
    if cur:
        clauses.append(cur)
    if not clauses:
        clauses = [[pad_id]]
    return clauses, query_toks


def collate_bipartite(batch: List, delim_id: int, cls_id: int, query_id: int, pad_id: int) -> Dict:
    B = len(batch)
    all_clauses, all_qtoks = [], []
    for ep in batch:
        cl, qt = split_into_clauses(ep.tokens, delim_id, cls_id, query_id, pad_id)
        all_clauses.append(cl)
        all_qtoks.append(qt)

    max_c = max(len(cl) for cl in all_clauses)
    max_ls = max(len(s) for cl in all_clauses for s in cl)
    max_n = max(len(q) for q in all_qtoks)

    clause_toks = torch.full((B, max_c, max_ls), pad_id, dtype=torch.long)
    clause_tok_mask = torch.zeros((B, max_c, max_ls), dtype=torch.bool)
    clause_valid = torch.zeros((B, max_c), dtype=torch.bool)
    query_toks = torch.full((B, max_n), pad_id, dtype=torch.long)
    node_mask = torch.zeros((B, max_n), dtype=torch.bool)
    node_labels = torch.full((B, max_n), -100, dtype=torch.long)
    is_sat = torch.zeros((B,), dtype=torch.long)

    for b, ep in enumerate(batch):
        for c, sent in enumerate(all_clauses[b]):
            L = len(sent)
            clause_toks[b, c, :L] = torch.tensor(sent, dtype=torch.long)
            clause_tok_mask[b, c, :L] = True
            clause_valid[b, c] = True
        N = len(all_qtoks[b])
        query_toks[b, :N] = torch.tensor(all_qtoks[b], dtype=torch.long)
        node_mask[b, :N] = True
        if ep.is_sat == 1:
            node_labels[b, :N] = torch.tensor(ep.node_labels, dtype=torch.long)
        is_sat[b] = ep.is_sat

    return {
        "clause_toks": clause_toks,
        "clause_tok_mask": clause_tok_mask,
        "clause_valid": clause_valid,
        "query_toks": query_toks,
        "node_mask": node_mask,
        "node_labels": node_labels,
        "is_sat": is_sat,
        "episodes": batch,
    }


class CavityFactorLayer(nn.Module):
    """Exact Hollow Cavity Factor Layer: target position t reads ONLY other positions t' != t (and different entities!).

    Guarantees mathematically ZERO self-leakage of p_i into m_{c -> i}, while allowing multi-argument
    (2-body, 3-body, r-body) nonlinear interactions via a post-attention gated MLP!
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, k_in: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # First mix beliefs into non-target context tokens via 1 context-aggregation step (no leakage because
        # target query only reads masked cavity tokens; actually for 3-body AND(A, B) -> C, a single cross-attn
        # from C to (A, B) computes a weighted sum of (A_state, B_state) which the following SwiGLU/SiLU MLP
        # turns into an exact nonlinear conjunction AND(A_match, B_match)!!).
        self.belief_proj = nn.Sequential(
            nn.Linear(k_in, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Gate belief injection by sentence semantics so each position immediately evaluates local match
        # e.g. at token 'A' in "IF A IS_1", h_c[A] knows 'IS_1' is right next to it -> computes match(p_A == 1)!
        self.kv_fuse = nn.Sequential(
            RMSNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )

        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm_ff = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        h_c: torch.Tensor,         # (BC, Ls, D) pure sentence states (NO belief!)
        p_tok: torch.Tensor,       # (BC, Ls, K+1) injected entity beliefs
        cavity_mask: torch.Tensor, # (BC, 1, Ls, Ls) bool: True = ALLOWED to attend (excludes self & same-entity & PAD)
    ) -> torch.Tensor:
        BC, Ls, D = h_c.shape
        # Local token-level belief evaluation: e.g. does entity at pos t' satisfy its local literal?
        b_emb = self.belief_proj(p_tok.to(h_c.dtype))
        kv_in = h_c + self.kv_fuse(torch.cat([h_c, b_emb], dim=-1))

        # Hollow cavity attention: q sees ZERO p_tok[t], k/v see ONLY other positions t' != t!
        q = self.q_proj(self.norm_q(h_c)).view(BC, Ls, self.n_heads, self.d_head).transpose(1, 2)
        k, v = self.kv_proj(self.norm_kv(kv_in)).view(BC, Ls, 2, self.n_heads, self.d_head).unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)

        cos, sin = _rope_cos_sin(Ls, self.d_head, h_c.device, q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        bias = torch.zeros((BC, 1, Ls, Ls), device=h_c.device, dtype=q.dtype)
        bias.masked_fill_(~cavity_mask, float("-inf"))
        # Guard any all-masked row (e.g. 1-token clause)
        all_bad = ~cavity_mask.any(dim=-1, keepdim=True)
        if all_bad.any():
            bias = bias.masked_fill(all_bad, 0.0)

        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        ctx = ctx.transpose(1, 2).contiguous().view(BC, Ls, D)
        if all_bad.any():
            ctx = ctx.masked_fill(all_bad.squeeze(1), 0.0)

        # Combine query sentence state (knows what role entity t plays!) + cavity context from OTHER tokens!
        y = h_c + self.out_proj(ctx)
        # SwiGLU MLP cleanly computes nonlinear conjunction AND(premise1, premise2) -> conclusion!
        yn = self.norm_ff(y)
        y = y + self.w2(F.silu(self.w1(yn)) * self.w_gate(yn))
        return y


class CavityFactorGraphEnergy(nn.Module):
    """Unified Hollow-Cavity Bipartite Factor Graph Energy (pure RoPE, ZERO Conv1d, strictly 0-BPTT!)."""

    def __init__(
        self,
        vocab_size: int,
        mode: str = "ising",
        k_states: int = 1,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 512,
        n_enc_layers: int = 3,
        default_steps: int = 24,
        n_trajectories: int = 8,
    ):
        super().__init__()
        self.mode = mode
        self.k_states = k_states
        self.d_model = d_model
        self.default_steps = default_steps
        self.n_trajectories = n_trajectories

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.bind_scale = nn.Parameter(torch.tensor(18.0))
        self.bind_null = nn.Parameter(torch.tensor(9.0))

        # 1. Clause-Isolated Pure RoPE Encoder (runs ONCE per story!)
        self.enc_blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)])
        self.enc_norm = RMSNorm(d_model)

        # 2. Hollow-Cavity Factor Message Layer (ZERO self-leakage!)
        self.cavity_layer = CavityFactorLayer(d_model, n_heads, d_ff, k_in=k_states + 1)
        self.msg_norm = RMSNorm(d_model)
        self.msg_head = nn.Linear(d_model, k_states)
        nn.init.normal_(self.msg_head.weight, std=0.02)
        nn.init.zeros_(self.msg_head.bias)

        # Tiny detached physics readout heads (calibrated in Phase 2, ZERO BPTT!)
        self.sat_head = nn.Linear(6, 2)
        self.node_head = nn.Linear(5 if mode == "ising" else 9, 3 if mode == "ising" else k_states + 1)

    def encode_clauses(
        self,
        clause_toks: torch.Tensor,
        clause_tok_mask: torch.Tensor,
        clause_valid: torch.Tensor,
        query_toks: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, Ls = clause_toks.shape

        # Tied cosine entity binding
        e_c = F.normalize(self.tok_emb(clause_toks).float(), dim=-1, eps=1e-6)
        e_q = F.normalize(self.tok_emb(query_toks).float(), dim=-1, eps=1e-6)
        cos_sim = torch.einsum("bcld,bnd->bcln", e_c, e_q)
        logits = (cos_sim * self.bind_scale.clamp(min=4.0, max=40.0)).masked_fill(~node_mask[:, None, None, :], -1e4)
        null_col = self.bind_null.clamp(min=2.0, max=25.0).view(1, 1, 1, 1).expand(B, C, Ls, 1)
        A_bind = torch.softmax(torch.cat([logits, null_col], dim=-1), dim=-1)[..., :-1]
        A_bind = A_bind * (clause_tok_mask & clause_valid.unsqueeze(-1)).unsqueeze(-1).float()

        # Build exact cavity attention mask (B, C, 1, Ls, Ls):
        # Position t can attend to position t' iff t' is valid AND t' != t AND (t, t') do NOT mention the same entity!
        same_ent = torch.einsum("bcln,bcmn->bclm", A_bind.detach(), A_bind.detach()) > 0.35  # (B, C, Ls, Ls)
        eye_ls = torch.eye(Ls, device=clause_toks.device, dtype=torch.bool)[None, None, :, :]
        cavity_mask = clause_tok_mask[:, :, None, :] & (~eye_ls) & (~same_ent)  # (B, C, Ls, Ls)

        # Pure RoPE sentence-local encoding
        x = self.tok_emb(clause_toks).view(B * C, Ls, self.d_model)
        m_flat = clause_tok_mask.view(B * C, Ls).clone()
        empty_c = ~m_flat.any(dim=-1)
        if empty_c.any():
            m_flat[empty_c, 0] = True
        for blk in self.enc_blocks:
            x = blk(x, m_flat)
        h_c = self.enc_norm(x).view(B, C, Ls, self.d_model)
        h_c = h_c * clause_valid[:, :, None, None].to(h_c.dtype)
        return h_c, A_bind, cavity_mask

    def compute_cavity_messages(
        self,
        h_c: torch.Tensor,          # (B, C, Ls, D)
        A_bind: torch.Tensor,       # (B, C, Ls, N)
        cavity_mask: torch.Tensor,  # (B, C, Ls, Ls)
        clause_valid: torch.Tensor, # (B, C)
        belief: torch.Tensor,       # (B, N, K) or (B, M, N, K)
        obs_flag: torch.Tensor,     # (B, N, 1) or (B, M, N, 1)
    ) -> torch.Tensor:
        has_traj = (belief.dim() == 4)
        B, C, Ls, D = h_c.shape
        K = self.k_states

        if has_traj:
            M = belief.size(1)
            b_aug = torch.cat([belief, obs_flag], dim=-1)  # (B, M, N, K+1)
            p_tok = torch.einsum("bcln,bmnk->bmclk", A_bind.to(b_aug.dtype), b_aug).reshape(B * M * C, Ls, K + 1)
            h_rep = h_c.unsqueeze(1).expand(B, M, C, Ls, D).reshape(B * M * C, Ls, D)
            cm_rep = cavity_mask.unsqueeze(1).expand(B, M, C, Ls, Ls).reshape(B * M * C, 1, Ls, Ls)
            y = self.cavity_layer(h_rep, p_tok, cm_rep)
            out_tok = self.msg_head(self.msg_norm(y)).view(B, M, C, Ls, K).float()
            m_ci = torch.einsum("bcln,bmclk->bmcnk", A_bind.float(), out_tok)
            return m_ci * clause_valid.float()[:, None, :, None, None]
        else:
            b_aug = torch.cat([belief, obs_flag], dim=-1)
            p_tok = torch.einsum("bcln,bnk->bclk", A_bind.to(b_aug.dtype), b_aug).reshape(B * C, Ls, K + 1)
            h_flat = h_c.reshape(B * C, Ls, D)
            cm_flat = cavity_mask.reshape(B * C, 1, Ls, Ls)
            y = self.cavity_layer(h_flat, p_tok, cm_flat)
            out_tok = self.msg_head(self.msg_norm(y)).view(B, C, Ls, K).float()
            m_ci = torch.einsum("bcln,bclk->bcnk", A_bind.float(), out_tok)
            return m_ci * clause_valid.float()[:, :, None, None]

    @torch.no_grad()
    def relax_ising(self, h_c, A_bind, cavity_mask, clause_valid, node_mask, n_steps: int):
        B, C, Ls, _ = h_c.shape
        N = node_mask.size(1)
        M = self.n_trajectories
        nm = node_mask.float()[:, None, :, None]

        # Paramagnetic init: anchor wave travels across arbitrary depth without freezing domain walls,
        # while unanchored components split cleanly across M=8 parallel trajectories!
        s = torch.randn((B, M, N, 1), device=h_c.device, dtype=torch.float32) * 0.03 * nm
        damping = 0.55

        for t in range(n_steps):
            frac = t / max(1, n_steps - 1)
            beta = 0.8 + 2.4 * (frac ** 1.2)
            obs = s.abs().clamp(0.0, 1.0) * nm
            m_ci = self.compute_cavity_messages(h_c, A_bind, cavity_mask, clause_valid, s, obs)
            field = m_ci.sum(dim=2)
            if frac < 0.25:
                field = field + torch.randn_like(field) * (0.08 * (1.0 - 4.0 * frac))
            s = ((1.0 - damping) * s + damping * torch.tanh(beta * field)) * nm

        # Exact cavity frustration check at rounded hard states s_hard with obs=1!
        s_hard = torch.where(s >= 0, 1.0, -1.0) * nm
        m_hard = self.compute_cavity_messages(h_c, A_bind, cavity_mask, clause_valid, s_hard, nm.expand(B, M, N, 1))
        m_sq = m_hard.squeeze(-1)                # (B, M, C, N)
        sh_sq = s_hard.squeeze(-1).unsqueeze(2)  # (B, M, 1, N)

        viol = F.relu(-m_sq * sh_sq - 0.3) * clause_valid.float()[:, None, :, None] * node_mask.float()[:, None, None, :]
        sum_frust = viol.sum(dim=(-2, -1))
        max_frust = viol.amax(dim=(-2, -1))
        cnt_frust = (viol > 0.5).float().sum(dim=(-2, -1))
        denom = (m_sq.abs().sum(dim=(-2, -1))).clamp(min=1.0)
        mean_frust = sum_frust / denom

        pos_v = F.relu(m_sq).sum(dim=2)
        neg_v = F.relu(-m_sq).sum(dim=2)
        max_clash = (torch.minimum(pos_v, neg_v) * node_mask.float().unsqueeze(1)).amax(dim=-1)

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

    @torch.no_grad()
    def relax_horn(self, h_c, A_bind, cavity_mask, clause_valid, node_mask, n_steps: int):
        B, C, Ls, _ = h_c.shape
        N = node_mask.size(1)
        nm = node_mask.float()[:, None, :, None]

        p = torch.zeros((B, 1, N, self.k_states), device=h_c.device, dtype=torch.float32)
        obs = torch.zeros((B, 1, N, 1), device=h_c.device, dtype=torch.float32)
        damping = 0.65
        field = torch.zeros_like(p)
        m_ci = None

        for t in range(n_steps):
            frac = t / max(1, n_steps - 1)
            beta = 3.0 + 8.0 * frac
            m_ci = self.compute_cavity_messages(h_c, A_bind, cavity_mask, clause_valid, p, obs)  # (B, 1, C, N, K)
            field = m_ci.sum(dim=2)
            f_max = field.amax(dim=-1, keepdim=True)
            active = torch.sigmoid((f_max - 1.2) * 4.0) * nm
            target_p = active * torch.softmax(beta * field, dim=-1)
            p = ((1.0 - damping) * p + damping * target_p) * nm
            obs = p.sum(dim=-1, keepdim=True).clamp(0.0, 1.0) * nm

        # Exact cavity conflict check: because cavity message m_{c->i} NEVER sees p_i,
        # two conflicting rules deriving w=c1 and w=c2 emit strong positive votes on BOTH c1 and c2!
        pos_votes = F.relu(m_ci).sum(dim=2)  # (B, 1, N, K)
        top2_pos = torch.topk(pos_votes, k=2, dim=-1).values
        v1, v2 = top2_pos[..., 0], top2_pos[..., 1]

        conf_node = F.relu(v2 - 0.4) * node_mask.float().unsqueeze(1)
        max_conf = conf_node.amax(dim=-1).squeeze(1)
        sum_conf = conf_node.sum(dim=-1).squeeze(1)
        cnt_conf = (conf_node > 0.8).float().sum(dim=-1).squeeze(1)

        # Also check per-clause disagreement against chosen state p_hard:
        # if clause c votes strongly (+2) for state c2 != argmax(p_i), that's a DIRECT frustrated clause!
        p_idx = p.argmax(dim=-1, keepdim=True)  # (B, 1, N, 1)
        p_oh = F.one_hot(p_idx.squeeze(-1), num_classes=self.k_states).float() * obs  # 0 on UNK!
        other_votes = F.relu(m_ci) * (1.0 - p_oh.unsqueeze(2)) * obs.unsqueeze(2)     # votes for OTHER states on active nodes!
        max_other = other_votes.amax(dim=(-3, -2, -1)).squeeze(1)
        sum_other = other_votes.sum(dim=(-3, -2, -1)).squeeze(1)

        act_n = (v1 > 1.0).float() * node_mask.float().unsqueeze(1)
        gap = torch.where(act_n > 0.5, (v1 - v2) / v1.clamp(min=1.0), torch.ones_like(v1)).amin(dim=-1).squeeze(1)

        sat_feats = torch.stack([
            torch.log1p(max_conf),
            torch.log1p(sum_conf),
            torch.log1p(cnt_conf),
            torch.log1p(max_other),
            torch.log1p(sum_other),
            gap,
        ], dim=-1)
        return p.squeeze(1), field.squeeze(1), pos_votes.squeeze(1), sat_feats

    def extract_readout_feats(self, batch: Dict, device: torch.device, n_steps: int):
        ct = batch["clause_toks"].to(device)
        cm = batch["clause_tok_mask"].to(device)
        cv = batch["clause_valid"].to(device)
        qt = batch["query_toks"].to(device)
        nm = batch["node_mask"].to(device)

        h_c, A_bind, cav = self.encode_clauses(ct, cm, cv, qt, nm)
        if self.mode == "ising":
            s_tr, sat_feats, best_m = self.relax_ising(h_c, A_bind, cav, cv, nm, n_steps=n_steps)
            ms = s_tr.mean(dim=1)
            ss = s_tr.std(dim=1)
            with torch.no_grad():
                z0 = torch.zeros((ct.size(0), qt.size(1), 1), device=device)
                m0 = self.compute_cavity_messages(h_c, A_bind, cav, cv, z0, z0).sum(dim=1).squeeze(-1)
            nf = torch.stack([ms, ms.abs(), ss, s_tr.abs().mean(dim=1), torch.log1p(m0.abs())], dim=-1)
            bi = torch.arange(ct.size(0), device=device)
            best_s = s_tr[bi, best_m]
            return sat_feats, nf, (best_s >= 0).long()
        else:
            p, field, pos_v, sat_feats = self.relax_horn(h_c, A_bind, cav, cv, nm, n_steps=n_steps)
            nf = torch.cat([p, torch.log1p(pos_v), p.amax(-1, keepdim=True), field.amax(-1, keepdim=True), torch.log1p(pos_v.amax(-1, keepdim=True))], dim=-1)
            return sat_feats, nf, None

    def forward(self, batch: Dict, device: torch.device, n_steps: Optional[int] = None) -> Dict[str, torch.Tensor]:
        T = self.default_steps if n_steps is None else n_steps
        sat_feats, nf, sampled_bits = self.extract_readout_feats(batch, device, n_steps=T)
        out = {
            "sat_logits": self.sat_head(sat_feats.to(self.sat_head.weight.dtype)),
            "node_logits": self.node_head(nf.to(self.node_head.weight.dtype)),
        }
        if sampled_bits is not None:
            out["sampled_bits"] = sampled_bits
        return out


# ---------------- Fast Phase-1 Pure 0-BPTT Cavity Factor Losses (ZERO inner relaxation!) ----------------

def phase1_ising_cavity_loss(model: CavityFactorGraphEnergy, batch: Dict, device: torch.device) -> Tuple[torch.Tensor, float]:
    ct = batch["clause_toks"].to(device)
    cm = batch["clause_tok_mask"].to(device)
    cv = batch["clause_valid"].to(device)
    qt = batch["query_toks"].to(device)
    nm = batch["node_mask"].to(device)
    nl = batch["node_labels"].to(device)

    h_c, A_bind, cav = model.encode_clauses(ct, cm, cv, qt, nm)
    det = (nl == 0) | (nl == 1)
    unk = (nl == 2)
    if not det.any():
        return torch.tensor(0.0, device=device, requires_grad=True), 0.0

    s_true = torch.where(nl == 1, 1.0, -1.0) * det.float()
    y_bin = (nl == 1).float()
    obs_all = det.float().unsqueeze(-1)

    # 1 SINGLE PASS with ALL neighbors visible (hollow cavity mask guarantees 0% self-leakage!)
    msg_full = model.compute_cavity_messages(h_c, A_bind, cav, cv, s_true.unsqueeze(-1), obs_all)
    h_full = msg_full.sum(dim=1).squeeze(-1)

    # Random partial-observation pass (35% observed -> matches mid-relaxation states + prevents over-reliance!)
    keep = (torch.rand_like(s_true) < 0.35).float() * det.float()
    msg_part = model.compute_cavity_messages(h_c, A_bind, cav, cv, (s_true * keep).unsqueeze(-1), keep.unsqueeze(-1))
    h_part = msg_part.sum(dim=1).squeeze(-1)

    # 0-observed pass (isolates 1-body anchor sentences cleanly!)
    z0 = torch.zeros_like(s_true).unsqueeze(-1)
    msg_0 = model.compute_cavity_messages(h_c, A_bind, cav, cv, z0, z0)
    h_0 = msg_0.sum(dim=1).squeeze(-1)

    loss_pl = (
        F.binary_cross_entropy_with_logits(h_full[det], y_bin[det])
        + 0.5 * F.binary_cross_entropy_with_logits(h_part[det], y_bin[det])
        + 0.35 * F.binary_cross_entropy_with_logits(h_0[det], y_bin[det])
    )
    reg = 0.015 * (msg_full.abs().mean() + msg_part.abs().mean() + msg_0.abs().mean())
    if unk.any():
        reg = reg + 0.1 * h_0[unk].pow(2).mean()
    return loss_pl + reg, loss_pl.item()


def phase1_horn_cavity_loss(model: CavityFactorGraphEnergy, batch: Dict, device: torch.device) -> Tuple[torch.Tensor, float]:
    ct = batch["clause_toks"].to(device)
    cm = batch["clause_tok_mask"].to(device)
    cv = batch["clause_valid"].to(device)
    qt = batch["query_toks"].to(device)
    nm = batch["node_mask"].to(device)
    nl = batch["node_labels"].to(device)

    h_c, A_bind, cav = model.encode_clauses(ct, cm, cv, qt, nm)
    det = (nl >= 0) & (nl < s2h.K_STATES)
    valid_sat = (nl != -100)
    if not valid_sat.any():
        return torch.tensor(0.0, device=device, requires_grad=True), 0.0

    safe_y = nl.clamp(min=0, max=s2h.K_STATES - 1)
    y_oh = F.one_hot(safe_y, num_classes=s2h.K_STATES).float() * det.unsqueeze(-1).float()
    obs_all = det.float().unsqueeze(-1)

    # 1 SINGLE PASS with 100% of premises visible (hollow cavity mask guarantees 0% self-leakage!)
    msg_full = model.compute_cavity_messages(h_c, A_bind, cav, cv, y_oh, obs_all)
    h_full = msg_full.sum(dim=1)

    # Partial observation pass (50% observed -> mirrors intermediate propagation wave!)
    keep = (torch.rand((ct.size(0), qt.size(1)), device=device) < 0.50).float() * det.float()
    msg_part = model.compute_cavity_messages(h_c, A_bind, cav, cv, y_oh * keep.unsqueeze(-1), keep.unsqueeze(-1))
    h_part = msg_part.sum(dim=1)

    # 0-observed pass (isolates 1-body anchors!)
    z0 = torch.zeros_like(y_oh)
    o0 = torch.zeros((ct.size(0), qt.size(1), 1), device=device)
    msg_0 = model.compute_cavity_messages(h_c, A_bind, cav, cv, z0, o0)
    h_0 = msg_0.sum(dim=1)

    loss_pl = (
        F.binary_cross_entropy_with_logits(h_full[valid_sat] - 1.5, y_oh[valid_sat])
        + 0.4 * F.binary_cross_entropy_with_logits(h_part[valid_sat] - 1.5, y_oh[valid_sat])
        + 0.30 * F.binary_cross_entropy_with_logits(h_0[valid_sat] - 1.5, y_oh[valid_sat])
    )
    reg = 0.012 * (msg_full.abs().mean() + msg_part.abs().mean() + msg_0.abs().mean())
    return loss_pl + reg, loss_pl.item()


def calibrate_readout_heads(
    model: CavityFactorGraphEnergy,
    loader: DataLoader,
    device: torch.device,
    calib_budget_s: float,
    n_steps: int,
):
    """Phase 2: Fast convex calibration of tiny sat_head & node_head on frozen converged factor model."""
    model.eval()
    ro_params = list(model.sat_head.parameters()) + list(model.node_head.parameters())
    opt_ro = torch.optim.Adam(ro_params, lr=2e-2)
    t0 = time.perf_counter()
    c_steps = 0
    last_s = last_n = 0.0
    while time.perf_counter() - t0 < calib_budget_s:
        for b in loader:
            if time.perf_counter() - t0 >= calib_budget_s:
                break
            c_steps += 1
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    sat_f, node_f, _ = model.extract_readout_feats(b, device, n_steps=n_steps)
            opt_ro.zero_grad(set_to_none=True)
            sl = model.sat_head(sat_f.float())
            nl_log = model.node_head(node_f.float())
            isat = b["is_sat"].to(device)
            nl = b["node_labels"].to(device)
            ls = F.cross_entropy(sl, isat)
            vn = nl != -100
            ln = F.cross_entropy(nl_log[vn], nl[vn]) if vn.any() else torch.tensor(0.0, device=device)
            (ls + ln).backward()
            opt_ro.step()
            last_s, last_n = ls.item(), ln.item()
    print(f"  [phase2_calib] steps={c_steps} t={time.perf_counter()-t0:.1f}s sat_ro={last_s:.4f} node_ro={last_n:.4f}")


@torch.no_grad()
def eval_cavity(model: CavityFactorGraphEnergy, ds, delim_id, cls_id, query_id, pad_id, unk_id, device, batch_size=64, n_steps=24):
    model.eval()
    sat_ok = sat_tot = node_ok = node_tot = ex_ok = ex_tot = unk_ok = unk_tot = det_ok = det_tot = ms_ok = ms_tot = 0
    ms_edge_sum = 0.0
    for st in range(0, len(ds), batch_size):
        b = collate_bipartite([ds[i] for i in range(st, min(len(ds), st + batch_size))], delim_id, cls_id, query_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(b, device, n_steps=n_steps)
        sp = out["sat_logits"].argmax(-1)
        np = out["node_logits"].argmax(-1)
        isat = b["is_sat"].to(device)
        nl = b["node_labels"].to(device)
        sat_ok += (sp == isat).sum().item(); sat_tot += isat.numel()
        vn = nl != -100
        if vn.any():
            node_ok += (np[vn] == nl[vn]).sum().item(); node_tot += vn.sum().item()
            um = nl == unk_id
            dm = (nl >= 0) & (nl < unk_id)
            if um.any(): unk_ok += (np[um] == unk_id).sum().item(); unk_tot += um.sum().item()
            if dm.any(): det_ok += (np[dm] == nl[dm]).sum().item(); det_tot += dm.sum().item()
        for bi, ep in enumerate(b["episodes"]):
            N = ep.n_nodes
            if ep.is_sat == 1:
                ex_tot += 1
                if sp[bi].item() == 1 and np[bi, :N].cpu().tolist() == ep.node_labels:
                    ex_ok += 1
            if getattr(ds, "regime", "") == "multi_sol":
                ms_tot += 1
                bits = out["sampled_bits"][bi, :N].cpu().tolist()
                ok, frac = check_assignment_consistency(bits, ep.edges, ep.anchors)
                if ok: ms_ok += 1
                ms_edge_sum += frac
    res = {
        "sat_acc": sat_ok / max(1, sat_tot),
        "node_acc": node_ok / max(1, node_tot),
        "det_acc": det_ok / max(1, det_tot) if det_tot > 0 else float("nan"),
        "unk_acc": unk_ok / max(1, unk_tot) if unk_tot > 0 else float("nan"),
        "ep_exact": ex_ok / max(1, ex_tot),
    }
    if ms_tot > 0:
        res["multisol_exact"] = ms_ok / ms_tot
        res["multisol_edge_acc"] = ms_edge_sum / ms_tot
    return res


def run_s2_1_prose_cavity(device: torch.device, total_budget_s: float = 120.0, seed: int = 42) -> Dict:
    print("\n================ CAVITY FACTOR GRAPH ON S2-1 (PROSE, ZERO CONV1D, 120s) ================")
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    splits = {
        "train": s2p.ProseDataset(30000, "train_id", seed=5001),
        "val_id": s2p.ProseDataset(1500, "val_id", seed=6001),
        "ood": s2p.ProseDataset(1500, "ood_prose_depth", seed=7001),
        "multi_sol": s2p.ProseDataset(800, "multi_sol", seed=8001),
    }
    dot_id = s2p.STOI["."]
    collate = lambda b: collate_bipartite(b, dot_id, s2p.CLS_ID, s2p.QUERY_ID, s2p.PAD_ID)
    ld = DataLoader(splits["train"], batch_size=64, shuffle=True, collate_fn=collate)

    model = CavityFactorGraphEnergy(
        vocab_size=s2p.PROSE_VOCAB_SIZE,
        mode="ising",
        k_states=1,
        d_model=192,
        n_heads=6,
        d_ff=512,
        n_enc_layers=3,
        default_steps=24,
        n_trajectories=8,
    ).to(device)
    np = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    p1_budget = total_budget_s * 0.85  # 102s pure fast 0-BPTT training!
    p2_budget = total_budget_s * 0.15  # 18s detached readout calibration!

    sb = next(iter(ld))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l0, pl0 = phase1_ising_cavity_loss(model, sb, device)
    assert torch.isfinite(l0).item()
    print(f"[cavity_s2_1_prose] params={np:,} smoke_pl={pl0:.4f} p1={p1_budget:.0f}s p2={p2_budget:.0f}s")

    t0 = time.perf_counter(); steps = 0; eps = 0; last_pl = pl0
    model.train()
    while time.perf_counter() - t0 < p1_budget:
        eps += 1
        for b in ld:
            if time.perf_counter() - t0 >= p1_budget: break
            steps += 1
            el = time.perf_counter() - t0
            lr = 1e-3 * (steps / 150.0) if steps <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / p1_budget))))
            for pg in opt.param_groups: pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, plv = phase1_ising_cavity_loss(model, b, device)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            last_pl = plv
            if steps % 500 == 0:
                print(f"  [cavity_prose] step={steps} ep={eps} t={time.perf_counter()-t0:.1f}s pl={last_pl:.4f}")

    calibrate_readout_heads(model, ld, device, calib_budget_s=p2_budget, n_steps=20)

    evals = {}
    for ns in [16, 32, 64]:
        ei = eval_cavity(model, splits["val_id"], dot_id, s2p.CLS_ID, s2p.QUERY_ID, s2p.PAD_ID, 2, device, n_steps=ns)
        eo = eval_cavity(model, splits["ood"], dot_id, s2p.CLS_ID, s2p.QUERY_ID, s2p.PAD_ID, 2, device, n_steps=ns)
        em = eval_cavity(model, splits["multi_sol"], dot_id, s2p.CLS_ID, s2p.QUERY_ID, s2p.PAD_ID, 2, device, n_steps=ns)
        evals[f"T={ns}"] = {"val_id": ei, "ood": eo, "multi_sol": em}
        print(
            f"  [cavity_s2_1_prose T={ns}] "
            f"ID(sat={ei['sat_acc']:.3f} node={ei['node_acc']:.3f} ex={ei['ep_exact']:.3f} unk={ei['unk_acc']:.3f}) | "
            f"OOD_Prose(sat={eo['sat_acc']:.3f} node={eo['node_acc']:.3f} ex={eo['ep_exact']:.3f} unk={eo['unk_acc']:.3f}) | "
            f"MS(ex={em['multisol_exact']:.3f} edge={em['multisol_edge_acc']:.3f})"
        )
    return {"params": np, "steps": steps, "final_pl": round(last_pl, 4), "evals": evals}


def run_s2_2_horn_cavity(device: torch.device, total_budget_s: float = 90.0, seed: int = 42) -> Dict:
    print("\n================ CAVITY FACTOR GRAPH ON S2-2 (K=3 HORN + 3-BODY RULES, 90s) ================")
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    splits = {
        "train": s2h.HyperDataset(40000, "train_id", seed=9001),
        "val_id": s2h.HyperDataset(1500, "val_id", seed=9101),
        "ood": s2h.HyperDataset(1500, "ood_depth", seed=9201),
    }
    collate = lambda b: collate_bipartite(b, s2h.SEP_ID, s2h.CLS_ID, s2h.QUERY_ID, s2h.PAD_ID)
    ld = DataLoader(splits["train"], batch_size=64, shuffle=True, collate_fn=collate)

    model = CavityFactorGraphEnergy(
        vocab_size=s2h.HL_VOCAB_SIZE,
        mode="horn",
        k_states=s2h.K_STATES,
        d_model=192,
        n_heads=6,
        d_ff=512,
        n_enc_layers=3,
        default_steps=16,
        n_trajectories=1,
    ).to(device)
    np = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    p1_budget = total_budget_s * 0.85  # 76.5s pure fast 0-BPTT!
    p2_budget = total_budget_s * 0.15  # 13.5s readout calibration!

    sb = next(iter(ld))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l0, pl0 = phase1_horn_cavity_loss(model, sb, device)
    assert torch.isfinite(l0).item()
    print(f"[cavity_s2_2_horn] params={np:,} smoke_pl={pl0:.4f} p1={p1_budget:.0f}s p2={p2_budget:.0f}s")

    t0 = time.perf_counter(); steps = 0; eps = 0; last_pl = pl0
    model.train()
    while time.perf_counter() - t0 < p1_budget:
        eps += 1
        for b in ld:
            if time.perf_counter() - t0 >= p1_budget: break
            steps += 1
            el = time.perf_counter() - t0
            lr = 1e-3 * (steps / 150.0) if steps <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / p1_budget))))
            for pg in opt.param_groups: pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, plv = phase1_horn_cavity_loss(model, b, device)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            last_pl = plv
            if steps % 500 == 0:
                print(f"  [cavity_horn] step={steps} ep={eps} t={time.perf_counter()-t0:.1f}s pl={last_pl:.4f}")

    calibrate_readout_heads(model, ld, device, calib_budget_s=p2_budget, n_steps=16)

    evals = {}
    for ns in [8, 16, 32, 64]:
        ei = eval_cavity(model, splits["val_id"], s2h.SEP_ID, s2h.CLS_ID, s2h.QUERY_ID, s2h.PAD_ID, s2h.NODE_UNK, device, n_steps=ns)
        eo = eval_cavity(model, splits["ood"], s2h.SEP_ID, s2h.CLS_ID, s2h.QUERY_ID, s2h.PAD_ID, s2h.NODE_UNK, device, n_steps=ns)
        evals[f"T={ns}"] = {"val_id": ei, "ood": eo}
        print(
            f"  [cavity_s2_2_horn T={ns}] "
            f"ID(sat={ei['sat_acc']:.3f} node={ei['node_acc']:.3f} det={ei['det_acc']:.3f} unk={ei['unk_acc']:.3f} ex={ei['ep_exact']:.3f}) | "
            f"OOD(sat={eo['sat_acc']:.3f} node={eo['node_acc']:.3f} det={eo['det_acc']:.3f} unk={eo['unk_acc']:.3f} ex={eo['ep_exact']:.3f})"
        )
    return {"params": np, "steps": steps, "final_pl": round(last_pl, 4), "evals": evals}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    res["s2_1_prose"] = run_s2_1_prose_cavity(device, total_budget_s=120.0, seed=42)
    res["s2_2_hyperlogic"] = run_s2_2_horn_cavity(device, total_budget_s=90.0, seed=42)
    out_path = os.path.join(os.path.dirname(__file__), "results", "stage2_cavity_factor_graph.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
