"""Stage-2 Brutal Kill-Test S2-2: HyperLogic-OOD (K=3 Asymmetric Potts + 3-Body Horn Hyperedges).

Breaks ALL three simplifying assumptions of binary Ising (Cand #1):
1. Non-binary K=3 discrete states {0, 1, 2} (+ UNKNOWN = 3).
2. Asymmetric directed rules ("IF A=a THEN B=b") + 3-coloring inequalities ("A != B").
3. True 3-body nonlinear conjunction rules ("IF A=a AND B=b THEN C=c") WITH half-triggered decoy
   3-body rules (where A=a holds but B!=b, so additive pairwise models hallucinate false conclusions!).

Exact 3-way race (90s each on RTX 5060, identical labels & Conv1d(k=5)+RoPE backbone):
- Ctrl-0: StandardTransformer (4L, Backprop)
- S2-2A:  Pairwise-Only KxK Asymmetric Potts Dyson Energy (0-BPTT) — tests pairwise ceiling on 3-body logic!
- S2-2B:  Hypergraph Dyson Energy (KxK Asymmetric Potts + O(L*N*K) 3-Body CP Hyperedges, strictly 0-BPTT!)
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

from baselines import RMSNorm, TransformerBlock, count_params

# Vocabulary
PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
QUERY_ID = 3
IF_ID = 4
AND_ID = 5
THEN_ID = 6
NEQ_ID = 7
IS_0_ID = 8
IS_1_ID = 9
IS_2_ID = 10
ENT_OFFSET = 11
NUM_ENT_VOCAB = 24
HL_VOCAB_SIZE = ENT_OFFSET + NUM_ENT_VOCAB  # 35

K_STATES = 3
NODE_UNK = 3
NUM_NODE_CLASSES = 4  # {0, 1, 2, UNK}


@dataclass
class HyperEpisode:
    tokens: List[int]
    query_positions: List[int]
    node_labels: List[int]  # 0, 1, 2, or 3 (UNK)
    is_sat: int             # 1 = SAT, 0 = UNSAT
    n_nodes: int
    depth: int
    n_rules3: int


def solve_hyper_horn(
    n: int,
    anchors: List[Tuple[int, int]],
    rules2: List[Tuple[int, int, int, int]],          # (u, val_u, v, val_v): if u==val_u -> v==val_v
    rules3: List[Tuple[int, int, int, int, int, int]], # (u, vu, v, vv, w, vw): if u==vu and v==vv -> w==vw
) -> Tuple[int, List[int], int]:
    """Exact forward-chaining fixed-point solver for K=3 Horn rules.

    Returns (is_sat, node_labels in {0,1,2,3=UNK}, max_derivation_depth).
    """
    val = [-1] * n
    dep = [-1] * n
    for u, c in anchors:
        if val[u] != -1 and val[u] != c:
            return 0, [NODE_UNK] * n, 0
        val[u] = c
        dep[u] = 0

    changed = True
    while changed:
        changed = False
        for u, vu, v, vv in rules2:
            if val[u] == vu:
                if val[v] == -1:
                    val[v] = vv
                    dep[v] = dep[u] + 1
                    changed = True
                elif val[v] != vv:
                    return 0, [NODE_UNK] * n, 0
        for u, vu, v, vv, w, vw in rules3:
            if val[u] == vu and val[v] == vv:
                if val[w] == -1:
                    val[w] = vw
                    dep[w] = max(dep[u], dep[v]) + 1
                    changed = True
                elif val[w] != vw:
                    return 0, [NODE_UNK] * n, 0

    labels = [val[i] if val[i] != -1 else NODE_UNK for i in range(n)]
    max_d = max((d for d in dep if d >= 0), default=0)
    return 1, labels, max_d


def generate_hyper_episode(rng: random.Random, regime: str) -> HyperEpisode:
    if regime == "train_id":
        n_det = rng.randint(4, 8)
        n_unk = rng.randint(1, 3)
        want_unsat = rng.random() < 0.50
    elif regime == "val_id":
        n_det = rng.randint(6, 8)
        n_unk = rng.randint(1, 3)
        want_unsat = rng.random() < 0.50
    elif regime == "ood_depth":
        # Deeper 3-body deduction chains (N=14..18, depth 6..11!)
        n_det = rng.randint(11, 14)
        n_unk = rng.randint(2, 4)
        want_unsat = rng.random() < 0.50
    else:
        raise ValueError(regime)

    n = n_det + n_unk
    s_true = [rng.randint(0, K_STATES - 1) for _ in range(n)]
    perm = list(range(n))
    rng.shuffle(perm)
    det_nodes = perm[:n_det]
    unk_nodes = perm[n_det:]

    # Seed anchors: first 2 det nodes
    anchors: List[Tuple[int, int]] = [(det_nodes[0], s_true[det_nodes[0]]), (det_nodes[1], s_true[det_nodes[1]])]
    rules2: List[Tuple[int, int, int, int]] = []
    rules3: List[Tuple[int, int, int, int, int, int]] = []

    # Build chained derivations: 70% true 3-body Horn rules, 30% 2-body asymmetric rules!
    # To force deep chains on OOD, each new node uses the IMMEDIATELY preceding node as one premise!
    for idx in range(2, n_det):
        w = det_nodes[idx]
        if rng.random() < 0.72:
            # 3-body Horn rule: (prev1, earlier) -> w
            u = det_nodes[idx - 1]
            v = det_nodes[rng.randrange(0, idx - 1)]
            rules3.append((u, s_true[u], v, s_true[v], w, s_true[w]))
        else:
            u = det_nodes[idx - 1]
            rules2.append((u, s_true[u], w, s_true[w]))

    # CRITICAL ANTI-PAIRWISE TRAP: half-triggered decoy 3-body rules!
    # Premise 1 is TRUE (u == s_true[u]), Premise 2 is FALSE (v == wrong_val), conclusion points to WRONG value!
    # A pairwise additive model will half-fire these and corrupt predictions; a true 3-body hyperedge stays silent!
    n_decoys = max(2, n_det // 2)
    for _ in range(n_decoys):
        u = rng.choice(det_nodes)
        v = rng.choice(det_nodes)
        if u == v:
            continue
        w = rng.choice(det_nodes + unk_nodes)
        if w in (u, v):
            continue
        wrong_v = (s_true[v] + rng.choice([1, 2])) % K_STATES
        wrong_w = (s_true[w] + rng.choice([1, 2])) % K_STATES
        if rng.random() < 0.5:
            rules3.append((u, s_true[u], v, wrong_v, w, wrong_w))
        else:
            rules3.append((v, wrong_v, u, s_true[u], w, wrong_w))

    # Also add decoy rules involving UNK nodes (so UNK nodes appear in rules just like determined nodes!)
    for unk_u in unk_nodes:
        partner = rng.choice(det_nodes)
        target = rng.choice(unk_nodes)
        if target != unk_u:
            rules3.append((partner, s_true[partner], unk_u, rng.randint(0, 2), target, rng.randint(0, 2)))
        else:
            rules2.append((unk_u, rng.randint(0, 2), partner, (s_true[partner] + 1) % K_STATES))

    # For SAT vs UNSAT parity: add ONE extra closing rule at the end of the chain!
    # If SAT: consistent conclusion s_true[last]; if UNSAT: conflicting conclusion (s_true[last] + 1) % 3!
    # -> Exact SAME rule count, exact SAME token count, exact SAME syntax -> 0% bag-of-tokens leakage!
    u_last = det_nodes[-2]
    v_prev = det_nodes[max(0, len(det_nodes) - 3)]
    w_last = det_nodes[-1]
    extra_val = (s_true[w_last] + rng.choice([1, 2])) % K_STATES if want_unsat else s_true[w_last]
    if u_last != v_prev:
        rules3.append((u_last, s_true[u_last], v_prev, s_true[v_prev], w_last, extra_val))
    else:
        rules2.append((u_last, s_true[u_last], w_last, extra_val))

    is_sat, labels, max_d = solve_hyper_horn(n, anchors, rules2, rules3)

    # Randomize entity names and query order
    eids = [ENT_OFFSET + k for k in rng.sample(range(NUM_ENT_VOCAB), n)]
    val_tok = [IS_0_ID, IS_1_ID, IS_2_ID]
    clauses: List[List[int]] = []
    for u, c in anchors:
        clauses.append([eids[u], val_tok[c]])
    for u, vu, v, vv in rules2:
        clauses.append([IF_ID, eids[u], val_tok[vu], THEN_ID, eids[v], val_tok[vv]])
    for u, vu, v, vv, w, vw in rules3:
        if rng.random() < 0.5:
            u, vu, v, vv = v, vv, u, vu
        clauses.append([IF_ID, eids[u], val_tok[vu], AND_ID, eids[v], val_tok[vv], THEN_ID, eids[w], val_tok[vw]])
    rng.shuffle(clauses)

    toks = [CLS_ID]
    for cl in clauses:
        toks.extend(cl)
        toks.append(SEP_ID)
    toks.append(QUERY_ID)

    qo = list(range(n))
    rng.shuffle(qo)
    qpos = []
    for oi in qo:
        qpos.append(len(toks))
        toks.append(eids[oi])

    return HyperEpisode(
        tokens=toks,
        query_positions=qpos,
        node_labels=[labels[o] for o in qo],
        is_sat=is_sat,
        n_nodes=n,
        depth=max_d,
        n_rules3=len(rules3),
    )


class HyperDataset(Dataset):
    def __init__(self, n_samples: int, regime: str, seed: int):
        self.regime = regime
        rng = random.Random(seed)
        self.episodes = [generate_hyper_episode(rng, regime) for _ in range(n_samples)]

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        return self.episodes[idx]


def collate_hyper(batch: List[HyperEpisode]) -> Dict:
    B = len(batch)
    max_l = max(len(ep.tokens) for ep in batch)
    max_n = max(ep.n_nodes for ep in batch)
    tokens = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    attn_mask = torch.zeros((B, max_l), dtype=torch.bool)
    query_pos = torch.zeros((B, max_n), dtype=torch.long)
    node_mask = torch.zeros((B, max_n), dtype=torch.bool)
    node_labels = torch.full((B, max_n), -100, dtype=torch.long)
    is_sat = torch.zeros((B,), dtype=torch.long)
    for b, ep in enumerate(batch):
        L, N = len(ep.tokens), ep.n_nodes
        tokens[b, :L] = torch.tensor(ep.tokens, dtype=torch.long)
        attn_mask[b, :L] = True
        query_pos[b, :N] = torch.tensor(ep.query_positions, dtype=torch.long)
        node_mask[b, :N] = True
        if ep.is_sat == 1:
            node_labels[b, :N] = torch.tensor(ep.node_labels, dtype=torch.long)
        is_sat[b] = ep.is_sat
    return {
        "tokens": tokens,
        "attn_mask": attn_mask,
        "query_pos": query_pos,
        "node_mask": node_mask,
        "node_labels": node_labels,
        "is_sat": is_sat,
        "episodes": batch,
    }


def hyper_leakage_audit(ds_id: HyperDataset, ds_ood: HyperDataset) -> Dict[str, float]:
    out = {}
    for name, ds in [("id", ds_id), ("ood", ds_ood)]:
        X = torch.zeros((len(ds), HL_VOCAB_SIZE), dtype=torch.float32)
        y = torch.zeros((len(ds),), dtype=torch.float32)
        deps = []
        for i, ep in enumerate(ds.episodes):
            for t in ep.tokens:
                X[i, t] += 1.0
            y[i] = ep.is_sat
            if ep.is_sat == 1:
                deps.append(ep.depth)
        mid = len(ds) // 2
        Xtr = torch.cat([X[:mid], torch.ones(mid, 1)], dim=1)
        Xte = torch.cat([X[mid:], torch.ones(len(ds) - mid, 1)], dim=1)
        w = torch.linalg.solve(Xtr.t() @ Xtr + 10.0 * torch.eye(Xtr.size(1)), Xtr.t() @ (y[:mid] * 2 - 1))
        out[f"bow_sat_acc_{name}"] = ((Xte @ w > 0).float() == y[mid:]).float().mean().item()
        out[f"avg_depth_{name}"] = sum(deps) / max(1, len(deps))
    return out


# ---------------- Models for S2-2 ----------------

class HyperStdTF(nn.Module):
    """Ctrl-0 on S2-2: 4-layer Transformer (Conv1d(k=5) + RoPE, Backprop)."""

    def __init__(self, d_model=192, n_heads=6, n_layers=4, d_ff=512):
        super().__init__()
        self.tok_emb = nn.Embedding(HL_VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.cls_head = nn.Linear(d_model, 2)
        self.node_head = nn.Linear(d_model, NUM_NODE_CLASSES)

    def forward(self, tokens, attn_mask, query_pos, node_mask, n_steps=None):
        x = self.tok_emb(tokens)
        x = x + F.silu(self.local_conv(x.transpose(1, 2)).transpose(1, 2))
        for b in self.blocks:
            x = b(x, attn_mask)
        x = self.norm(x)
        B, N = query_pos.shape
        q_h = torch.gather(x, dim=1, index=query_pos.unsqueeze(-1).expand(B, N, x.size(-1)))
        return {"sat_logits": self.cls_head(x[:, 0]), "node_logits": self.node_head(q_h)}


class HypergraphDysonEnergy(nn.Module):
    """Generalized K=3 Asymmetric Potts + 3-Body CP Hyperedge Energy (STRICT 0-BPTT!).

    Single ablation knob `use_hyperedges`:
      - False -> S2-2A: Pairwise-Only KxK Asymmetric Potts J_ij in R^{3x3}
      - True  -> S2-2B: Pairwise KxK Potts + O(L*N*K) 3-Body CP Factor-Graph Hyperedges!
    """

    def __init__(
        self,
        d_model=256,
        n_heads=8,
        n_enc_layers=2,
        d_ff=768,
        n_pair_heads=6,
        n_hyper_heads=6,
        d_factor=32,
        use_hyperedges: bool = True,
        default_steps: int = 32,
        n_trajectories: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_pair_heads = n_pair_heads
        self.n_hyper_heads = n_hyper_heads
        self.d_factor = d_factor
        self.use_hyperedges = use_hyperedges
        self.default_steps = default_steps
        self.n_trajectories = n_trajectories

        self.tok_emb = nn.Embedding(HL_VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)])
        self.norm = RMSNorm(d_model)

        # Unary field b_i in R^K
        pd = n_pair_heads * d_factor
        self.q_u = nn.Linear(d_model, pd, bias=False)
        self.k_u = nn.Linear(d_model, pd, bias=False)
        self.w_u = nn.Linear(d_model, n_pair_heads * K_STATES)

        # Asymmetric KxK Pairwise Potts coupling J_{ij, a, b} (directed: a on i -> b on j!)
        self.q_p = nn.Linear(d_model, pd, bias=False)
        self.k_p1 = nn.Linear(d_model, pd, bias=False)
        self.k_p2 = nn.Linear(d_model, pd, bias=False)
        self.w_p = nn.Linear(d_model, n_pair_heads * K_STATES * K_STATES)

        nn.init.normal_(self.w_u.weight, std=0.01); nn.init.zeros_(self.w_u.bias)
        nn.init.normal_(self.w_p.weight, std=0.01); nn.init.zeros_(self.w_p.bias)

        # 3-Body CP Factor-Graph Hyperedges: O(H * L * N * K) directed Horn potentials!
        # Premise 1 (A1, u1 in [0,1]^K), Premise 2 (A2, u2 in [0,1]^K) -> Conclusion (A3, u3 in [-1,1]^K)
        if use_hyperedges:
            hd = n_hyper_heads * d_factor
            self.q_h = nn.Linear(d_model, hd, bias=False)
            self.k_h1 = nn.Linear(d_model, hd, bias=False)
            self.k_h2 = nn.Linear(d_model, hd, bias=False)
            self.k_h3 = nn.Linear(d_model, hd, bias=False)
            self.u_h1 = nn.Linear(d_model, n_hyper_heads * K_STATES)
            self.u_h2 = nn.Linear(d_model, n_hyper_heads * K_STATES)
            self.u_h3 = nn.Linear(d_model, n_hyper_heads * K_STATES)
            self.alpha_h = nn.Linear(d_model, n_hyper_heads)
            nn.init.normal_(self.alpha_h.weight, std=0.01); nn.init.zeros_(self.alpha_h.bias)

        # Tiny detached physics readout heads (ZERO BPTT!)
        # sat_head sees: [max_field_conflict, sum_field_conflict, mean_entropy, min_margin, max_p_conflict]
        self.sat_head = nn.Linear(6, 2)
        # node_head sees: [mean_p (3), std_p (3), max_mean_p (1), mean_field_mag (1), b_mag (1)] -> {0,1,2,UNK}
        self.node_head = nn.Linear(9, NUM_NODE_CLASSES)

    def build_factors(self, tokens, attn_mask, query_pos, node_mask) -> Dict[str, torch.Tensor]:
        B, L = tokens.shape
        N = query_pos.size(1)
        scale = 1.0 / math.sqrt(self.d_factor)

        h = self.tok_emb(tokens)
        h = h + F.silu(self.local_conv(h.transpose(1, 2)).transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, attn_mask)
        h = self.norm(h)

        q_st = torch.gather(h, dim=1, index=query_pos.unsqueeze(-1).expand(B, N, self.d_model))
        nmask = node_mask[:, None, :, None]
        tmask = attn_mask[:, None, :].to(h.dtype)

        # 1. Unary b in R^{B x N x K}
        Hp, Df = self.n_pair_heads, self.d_factor
        qu = self.q_u(q_st).view(B, N, Hp, Df).permute(0, 2, 1, 3)
        ku = self.k_u(h).view(B, L, Hp, Df).permute(0, 2, 1, 3)
        Au = torch.softmax((torch.matmul(qu, ku.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
        wu = self.w_u(h).view(B, L, Hp, K_STATES).permute(0, 2, 1, 3) * tmask.unsqueeze(-1)  # (B, Hp, L, K)
        b = torch.einsum("bhnl,bhlk->bnk", Au, wu) * node_mask.unsqueeze(-1).to(h.dtype)

        # 2. Directed KxK Pairwise Potts J[b, i, j, a, c]: influence from node j state c onto node i state a!
        qp = self.q_p(q_st).view(B, N, Hp, Df).permute(0, 2, 1, 3)
        kp1 = self.k_p1(h).view(B, L, Hp, Df).permute(0, 2, 1, 3)  # premise j
        kp2 = self.k_p2(h).view(B, L, Hp, Df).permute(0, 2, 1, 3)  # target i
        A1 = torch.softmax((torch.matmul(qp, kp1.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
        A2 = torch.softmax((torch.matmul(qp, kp2.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
        wp = self.w_p(h).view(B, L, Hp, K_STATES, K_STATES).permute(0, 2, 1, 3, 4) * tmask[:, :, :, None, None]  # (B, Hp, L, K_out, K_in)
        # J[b, i, j, a, c] = sum_{h, l} A2[b,h,i,l] * A1[b,h,j,l] * wp[b,h,l,a,c]
        J = torch.einsum("bhil,bhjl,bhlac->bijac", A2, A1, wp)
        eye = torch.eye(N, device=tokens.device, dtype=torch.bool).view(1, N, N, 1, 1)
        valid_p = node_mask[:, :, None, None, None] & node_mask[:, None, :, None, None] & (~eye)
        J = J.masked_fill(~valid_p, 0.0)

        out = {"b": b, "J": J}
        if self.use_hyperedges:
            Hh = self.n_hyper_heads
            qh = self.q_h(q_st).view(B, N, Hh, Df).permute(0, 2, 1, 3)
            kh1 = self.k_h1(h).view(B, L, Hh, Df).permute(0, 2, 1, 3)
            kh2 = self.k_h2(h).view(B, L, Hh, Df).permute(0, 2, 1, 3)
            kh3 = self.k_h3(h).view(B, L, Hh, Df).permute(0, 2, 1, 3)
            Ah1 = torch.softmax((torch.matmul(qh, kh1.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
            Ah2 = torch.softmax((torch.matmul(qh, kh2.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
            Ah3 = torch.softmax((torch.matmul(qh, kh3.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
            # Bounded premise selectors in [0, 1]^K (simplex/sigmoid) and conclusion vector in [-1, 1]^K!
            uh1 = torch.softmax(self.u_h1(h).view(B, L, Hh, K_STATES), dim=-1).permute(0, 2, 1, 3)  # (B, Hh, L, K)
            uh2 = torch.softmax(self.u_h2(h).view(B, L, Hh, K_STATES), dim=-1).permute(0, 2, 1, 3)
            uh3 = torch.tanh(self.u_h3(h).view(B, L, Hh, K_STATES)).permute(0, 2, 1, 3)
            alph = self.alpha_h(h).transpose(1, 2) * tmask  # (B, Hh, L)
            out.update({"Ah1": Ah1, "Ah2": Ah2, "Ah3": Ah3, "uh1": uh1, "uh2": uh2, "uh3": uh3, "alph": alph})
        return out

    def compute_local_field(self, factors: Dict[str, torch.Tensor], p: torch.Tensor, exclude_self: bool = False) -> torch.Tensor:
        """Compute local field h(p) in R^{..., N, K} from unary + directed KxK Potts + 3-body CP hyperedges.

        p shape: (B, N, K) or (B, M, N, K).
        """
        is_traj = (p.dim() == 4)
        b = factors["b"].float()
        J = factors["J"].float()
        pf = p.float()

        if is_traj:
            field = b.unsqueeze(1) + torch.einsum("bijac,bmjc->bmia", J, pf)
        else:
            field = b + torch.einsum("bijac,bjc->bia", J, pf)

        if self.use_hyperedges:
            Ah1, Ah2, Ah3 = factors["Ah1"].float(), factors["Ah2"].float(), factors["Ah3"].float()
            uh1, uh2, uh3 = factors["uh1"].float(), factors["uh2"].float(), factors["uh3"].float()
            alph = factors["alph"].float()  # (B, H, L)

            if is_traj:
                # m1[b, m, h, l] = sum_{i, k} Ah1[b,h,i,l] * uh1[b,h,l,k] * p[b,m,i,k]
                p1 = torch.einsum("bhil,bmik->bmhlk", Ah1, pf)
                p2 = torch.einsum("bhil,bmik->bmhlk", Ah2, pf)
                m1 = (p1 * uh1.unsqueeze(1)).sum(dim=-1)  # (B, M, H, L)
                m2 = (p2 * uh2.unsqueeze(1)).sum(dim=-1)  # (B, M, H, L)
                # Conjunction firing strength = alph * m1 * m2 -> drives conclusion (Ah3, uh3)!
                fire = alph.unsqueeze(1) * m1 * m2        # (B, M, H, L)
                h3 = torch.einsum("bmhl,bhlk,bhil->bmik", fire, uh3, Ah3)
                field = field + h3
            else:
                p1 = torch.einsum("bhil,bik->bhlk", Ah1, pf)
                p2 = torch.einsum("bhil,bik->bhlk", Ah2, pf)
                m1 = (p1 * uh1).sum(dim=-1)               # (B, H, L)
                m2 = (p2 * uh2).sum(dim=-1)               # (B, H, L)
                if exclude_self:
                    # Strictly exclude node i's own state from premises m1, m2 (zero self-leakage in PL!)
                    s1_i = torch.einsum("bik,bhlk->bhil", pf, uh1) * Ah1  # (B, H, N, L)
                    s2_i = torch.einsum("bik,bhlk->bhil", pf, uh2) * Ah2  # (B, H, N, L)
                    m1_no_i = m1.unsqueeze(2) - s1_i
                    m2_no_i = m2.unsqueeze(2) - s2_i
                    fire_no_i = alph.unsqueeze(2) * m1_no_i * m2_no_i     # (B, H, N, L)
                    h3 = torch.einsum("bhil,bhlk,bhil->bik", fire_no_i, uh3, Ah3)
                else:
                    fire = alph * m1 * m2
                    h3 = torch.einsum("bhl,bhlk,bhil->bik", fire, uh3, Ah3)
                field = field + h3
        return field

    @torch.no_grad()
    def relax_beliefs(self, factors: Dict[str, torch.Tensor], node_mask: torch.Tensor, n_steps: int):
        """Annealed Horn/Potts belief propagation in K=3 simplex with ZERO BPTT.

        Crucial physics for K=3 Horn chains with UNK nodes:
        - Each node starts at zero belief mass p^{(0)} = 0 (unproven/undetermined) + tiny symmetry noise!
        - A node activates ONLY when strong unary anchor b_i or firing rule field h_i exceeds threshold,
          so UNK nodes naturally stay near zero/uniform while proven chains cascade to sharp one-hot states!
        - A contradiction (UNSAT) happens when a node simultaneously receives strong POSITIVE pressure
          toward TWO DIFFERENT states c1 != c2 -> exact physical conflict energy!
        """
        B, N, _ = factors["b"].shape
        M = self.n_trajectories
        nm = node_mask.float()[:, None, :, None]  # (B, 1, N, 1)

        # Normalize field scale mildly per episode using max(|b|, |J|)
        b_f = factors["b"].float()
        J_f = factors["J"].float()
        scale_val = torch.maximum(b_f.abs().amax(dim=(-2, -1)), J_f.abs().amax(dim=(-4, -3, -2, -1))).clamp(min=1.0)
        if self.use_hyperedges:
            scale_val = torch.maximum(scale_val, factors["alph"].float().abs().amax(dim=(-2, -1))).clamp(min=1.0)

        # Build scaled/denoised copy of factors (suppress tiny attention noise floor < 15% of peak)
        sf = {}
        sv1 = scale_val.view(B, 1, 1)
        bn = b_f / sv1
        sf["b"] = bn * torch.sigmoid((bn.abs() - 0.15) * 18.0)
        sv2 = scale_val.view(B, 1, 1, 1, 1)
        Jn = J_f / sv2
        sf["J"] = Jn * torch.sigmoid((Jn.abs() - 0.15) * 18.0)
        if self.use_hyperedges:
            an = factors["alph"].float() / scale_val.view(B, 1, 1)
            sf["alph"] = an * torch.sigmoid((an.abs() - 0.15) * 18.0)
            for key in ("Ah1", "Ah2", "Ah3", "uh1", "uh2", "uh3"):
                sf[key] = factors[key].float()

        # Start from near-zero proven-belief vector p in [0, 1]^K (total mass <= 1, 0 = unproven/UNK!)
        # Note: p_i = sigmoid_gate(||field||) * softmax(beta * field) cleanly distinguishes UNK (zero field -> p=0)
        # from proven state (strong field -> one-hot p = e_c)!
        p = torch.zeros((B, M, N, K_STATES), device=b_f.device, dtype=torch.float32)
        p = p + torch.rand_like(p) * 0.01 * nm
        field = torch.zeros_like(p)
        damping = 0.55

        for t in range(n_steps):
            frac = t / max(1, n_steps - 1)
            beta = 3.0 + 9.0 * frac  # 3.0 -> 12.0 crisp simplex sharpening
            field = self.compute_local_field(sf, p)
            # Positive activation: only states receiving net positive support activate;
            # confidence gate activates node once strongest field gap exceeds small threshold!
            top2 = torch.topk(field, k=2, dim=-1).values
            f_max = top2[..., 0:1]
            # Soft presence gate: if max positive evidence < 0.25, node stays unproven (p -> 0 -> UNK!)
            active = torch.sigmoid((f_max - 0.28) * 12.0)
            target_p = active * torch.softmax(beta * field, dim=-1)
            p = ((1.0 - damping) * p + damping * target_p) * nm

        # Physical conflict / contradiction features (UNSAT occurs when TWO states get strong positive field
        # OR when a strong positive field contradicts the chosen state!)
        top2 = torch.topk(field, k=2, dim=-1).values      # (B, M, N, 2)
        f1 = top2[..., 0]                                 # strongest state field
        f2 = top2[..., 1]                                 # second strongest state field!
        # On a SAT Horn derivation, ONLY 1 state gets positive support (f1 > 0.5, f2 <= 0)!
        # On an UNSAT conflict (w derived as BOTH c1 and c2!), BOTH f1 > 0.4 AND f2 > 0.4 -> huge min/second-max!
        conflict_node = F.relu(f2 - 0.15) * node_mask.float().unsqueeze(1)  # (B, M, N)
        # Also check field margin ratio when f1 is active
        active_n = (f1 > 0.3).float() * node_mask.float().unsqueeze(1)
        gap_ratio = ((f1 - f2) / f1.clamp(min=0.3)) * active_n
        min_gap = torch.where(active_n > 0.5, gap_ratio, torch.ones_like(gap_ratio)).amin(dim=-1)  # (B, M)

        max_conf = conflict_node.amax(dim=-1).mean(dim=1)                  # (B,)
        sum_conf = conflict_node.sum(dim=-1).mean(dim=1)                   # (B,)
        cnt_conf = (conflict_node > 0.25).float().sum(dim=-1).mean(dim=1)  # (B,)
        mean_min_gap = min_gap.mean(dim=1)                                 # (B,)
        mean_f2_pos = F.relu(f2).amax(dim=-1).mean(dim=1)                  # (B,)
        mean_act = active_n.sum(dim=-1).mean(dim=1) / node_mask.float().sum(dim=-1).clamp(min=1.0)

        sat_feats = torch.stack([
            torch.log1p(max_conf),
            torch.log1p(sum_conf),
            torch.log1p(cnt_conf),
            mean_min_gap,
            mean_f2_pos,
            mean_act,
        ], dim=-1)  # (B, 6)
        return p, field, sat_feats

    def forward(self, tokens, attn_mask, query_pos, node_mask, n_steps=None):
        T = self.default_steps if n_steps is None else n_steps
        factors = self.build_factors(tokens, attn_mask, query_pos, node_mask)
        p, field, sat_feats = self.relax_beliefs(factors, node_mask, n_steps=T)

        mean_p = p.mean(dim=1)                                 # (B, N, 3)
        std_p = p.std(dim=1)                                   # (B, N, 3)
        max_mp = mean_p.amax(dim=-1, keepdim=True)             # (B, N, 1) ~1 for det, ~0 for UNK!
        mean_fmax = field.amax(dim=-1).mean(dim=1, keepdim=False).unsqueeze(-1)
        b_mag = torch.log1p(factors["b"].detach().float().abs().amax(dim=-1, keepdim=True))
        node_feats = torch.cat([mean_p, std_p, max_mp, mean_fmax, b_mag], dim=-1)  # (B, N, 9)

        return {
            "sat_logits": self.sat_head(sat_feats.to(self.sat_head.weight.dtype)),
            "node_logits": self.node_head(node_feats.to(self.node_head.weight.dtype)),
        }


def hyper_zero_bptt_loss(model: HypergraphDysonEnergy, batch: Dict, device: torch.device, n_steps_ro: int = 20):
    tok = batch["tokens"].to(device)
    mask = batch["attn_mask"].to(device)
    qpos = batch["query_pos"].to(device)
    nmask = batch["node_mask"].to(device)
    nl = batch["node_labels"].to(device)
    isat = batch["is_sat"].to(device)

    factors = model.build_factors(tok, mask, qpos, nmask)
    det = (nl >= 0) & (nl < K_STATES)  # (B, N)
    unk = (nl == NODE_UNK)             # (B, N)

    loss_pl = torch.tensor(0.0, device=device)
    if det.any() or unk.any():
        # Ground-truth one-hot on determined nodes, ZERO on UNK nodes!
        safe_y = nl.clamp(min=0, max=K_STATES - 1)
        y_oh = F.one_hot(safe_y, num_classes=K_STATES).float() * det.unsqueeze(-1).float()

        # 1. Exact 0-BPTT Masked Pseudolikelihood (with self-exclusion!)
        # For a node i:
        #   - If det (label c): target vector is y_oh[i] = e_c (push h[i, c] > +3, h[i, other] < -2!)
        #   - If UNK: NO rule should fire on i -> target vector is ALL ZEROS [0, 0, 0] (push h[i, :] < -2!)
        # Using independent BCEWithLogits per state (multi-label Horn evidence!) naturally teaches:
        #   * exact 0 field on UNK / non-derived states,
        #   * sharp positive field ONLY on derived state c,
        #   * AND simultaneous positive fields on c1 AND c2 when a contradiction happens!!
        h_full = model.compute_local_field(factors, y_oh, exclude_self=True)
        keep = (torch.rand_like(det.float()) < 0.50).unsqueeze(-1).float()
        h_mask = model.compute_local_field(factors, y_oh * keep, exclude_self=True)

        valid_sat = (nl != -100)  # all nodes in SAT episodes (both det and UNK!)
        if valid_sat.any():
            # Shift logits by -1.5 so zero field defaults to sigmoid(-1.5) -> unproven unless pushed positive!
            loss_full = F.binary_cross_entropy_with_logits(h_full[valid_sat] - 1.5, y_oh[valid_sat])
            loss_mask = F.binary_cross_entropy_with_logits(h_mask[valid_sat] - 1.5, y_oh[valid_sat])
            loss_u = F.binary_cross_entropy_with_logits(factors["b"].float()[valid_sat] - 1.5, y_oh[valid_sat])
            loss_pl = loss_full + 0.4 * loss_mask + 0.25 * loss_u

    # Label-free L1 sparsity on couplings & hyperedges
    reg = 0.02 * factors["J"].float().abs().mean() + 0.015 * factors["b"].float().abs().mean()
    if model.use_hyperedges:
        reg = reg + 0.02 * factors["alph"].float().abs().mean()

    # Detached relaxation -> tiny physics readout calibration (ZERO BPTT!)
    det_factors = {k: v.detach() for k, v in factors.items()}
    p, field, sat_feats = model.relax_beliefs(det_factors, nmask, n_steps=n_steps_ro)
    mean_p = p.mean(dim=1)
    std_p = p.std(dim=1)
    max_mp = mean_p.amax(dim=-1, keepdim=True)
    mean_fmax = field.amax(dim=-1).mean(dim=1).unsqueeze(-1)
    b_mag = torch.log1p(det_factors["b"].float().abs().amax(dim=-1, keepdim=True))
    node_feats = torch.cat([mean_p, std_p, max_mp, mean_fmax, b_mag], dim=-1)

    sl = model.sat_head(sat_feats.to(model.sat_head.weight.dtype))
    nl_log = model.node_head(node_feats.to(model.node_head.weight.dtype))
    ls = F.cross_entropy(sl, isat)
    vn = nl != -100
    ln = F.cross_entropy(nl_log[vn], nl[vn]) if vn.any() else torch.tensor(0.0, device=device)

    return loss_pl + reg + 0.5 * ls + 0.5 * ln, {"pl": loss_pl.item(), "sat_ro": ls.item(), "node_ro": ln.item()}


@torch.no_grad()
def eval_hyper(model, ds: HyperDataset, device: torch.device, batch_size: int = 128, n_steps: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    sat_ok = sat_tot = node_ok = node_tot = ex_ok = ex_tot = unk_ok = unk_tot = det_ok = det_tot = 0
    for st in range(0, len(ds), batch_size):
        b = collate_hyper([ds[i] for i in range(st, min(len(ds), st + batch_size))])
        kw = {"n_steps": n_steps} if n_steps is not None else {}
        out = model(b["tokens"].to(device), b["attn_mask"].to(device), b["query_pos"].to(device), b["node_mask"].to(device), **kw)
        sp = out["sat_logits"].argmax(-1)
        np = out["node_logits"].argmax(-1)
        isat = b["is_sat"].to(device)
        nl = b["node_labels"].to(device)
        sat_ok += (sp == isat).sum().item(); sat_tot += isat.numel()
        vn = nl != -100
        if vn.any():
            node_ok += (np[vn] == nl[vn]).sum().item(); node_tot += vn.sum().item()
            um = nl == NODE_UNK
            dm = (nl >= 0) & (nl < K_STATES)
            if um.any(): unk_ok += (np[um] == NODE_UNK).sum().item(); unk_tot += um.sum().item()
            if dm.any(): det_ok += (np[dm] == nl[dm]).sum().item(); det_tot += dm.sum().item()
        for bi, ep in enumerate(b["episodes"]):
            if ep.is_sat == 1:
                ex_tot += 1
                if sp[bi].item() == 1 and np[bi, :ep.n_nodes].cpu().tolist() == ep.node_labels:
                    ex_ok += 1
    return {
        "sat_acc": sat_ok / max(1, sat_tot),
        "node_acc": node_ok / max(1, node_tot),
        "det_acc": det_ok / max(1, det_tot),
        "unk_acc": unk_ok / max(1, unk_tot),
        "ep_exact": ex_ok / max(1, ex_tot),
    }


def train_s2_2_ctrl0(splits, device, budget_s=90.0, seed=42):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = HyperStdTF(d_model=192, n_heads=6, n_layers=4, d_ff=512).to(device)
    np = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    ld = DataLoader(splits["train"], batch_size=128, shuffle=True, collate_fn=collate_hyper)
    t0 = time.perf_counter(); steps = 0; eps = 0; last_l = 0.0
    print(f"[s2_2_ctrl0_std_tf4] params={np:,} budget={budget_s:.0f}s")
    model.train()
    while time.perf_counter() - t0 < budget_s:
        eps += 1
        for b in ld:
            if time.perf_counter() - t0 >= budget_s: break
            steps += 1
            el = time.perf_counter() - t0
            lr = 1e-3 * (steps / 150.0) if steps <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / budget_s))))
            for pg in opt.param_groups: pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(b["tokens"].to(device), b["attn_mask"].to(device), b["query_pos"].to(device), b["node_mask"].to(device))
                isat = b["is_sat"].to(device); nl = b["node_labels"].to(device); vn = nl != -100
                loss = F.cross_entropy(out["sat_logits"], isat) + (F.cross_entropy(out["node_logits"][vn], nl[vn]) if vn.any() else 0.0)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            last_l = loss.item()
            if steps % 400 == 0:
                print(f"  [ctrl0] step={steps} ep={eps} t={time.perf_counter()-t0:.1f}s loss={last_l:.4f}")
    ei = eval_hyper(model, splits["val_id"], device)
    eo = eval_hyper(model, splits["ood"], device)
    print(f"  [s2_2_ctrl0] ID(sat={ei['sat_acc']:.3f} node={ei['node_acc']:.3f} det={ei['det_acc']:.3f} unk={ei['unk_acc']:.3f} ex={ei['ep_exact']:.3f}) | OOD(sat={eo['sat_acc']:.3f} node={eo['node_acc']:.3f} det={eo['det_acc']:.3f} unk={eo['unk_acc']:.3f} ex={eo['ep_exact']:.3f})")
    return {"params": np, "steps": steps, "final_loss": round(last_l, 4), "evals": {"default": {"val_id": ei, "ood": eo}}}


def train_s2_2_dyson(splits, device, use_hyperedges: bool, budget_s=90.0, seed=42):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = HypergraphDysonEnergy(d_model=256, n_heads=8, n_enc_layers=2, d_ff=768, use_hyperedges=use_hyperedges).to(device)
    np = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    ld = DataLoader(splits["train"], batch_size=128, shuffle=True, collate_fn=collate_hyper)
    name = "s2_2b_hypergraph_dyson" if use_hyperedges else "s2_2a_pairwise_potts_only"

    sb = next(iter(ld))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l0, st0 = hyper_zero_bptt_loss(model, sb, device, n_steps_ro=20)
    assert torch.isfinite(l0).item(), f"{name}: non-finite smoke loss"
    print(f"[{name}] params={np:,} smoke_loss={l0.item():.4f} pl={st0['pl']:.4f} budget={budget_s:.0f}s")

    t0 = time.perf_counter(); steps = 0; eps = 0; last_l = l0.item()
    model.train()
    while time.perf_counter() - t0 < budget_s:
        eps += 1
        for b in ld:
            if time.perf_counter() - t0 >= budget_s: break
            steps += 1
            el = time.perf_counter() - t0
            lr = 1e-3 * (steps / 150.0) if steps <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / budget_s))))
            for pg in opt.param_groups: pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, st = hyper_zero_bptt_loss(model, b, device, n_steps_ro=20)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            last_l = loss.item()
            if steps % 300 == 0:
                print(f"  [{name}] step={steps} ep={eps} t={time.perf_counter()-t0:.1f}s tot={last_l:.4f} pl={st['pl']:.4f} sat={st['sat_ro']:.3f}")

    evals = {}
    for ns in [16, 32, 64]:
        ei = eval_hyper(model, splits["val_id"], device, n_steps=ns)
        eo = eval_hyper(model, splits["ood"], device, n_steps=ns)
        evals[f"T={ns}"] = {"val_id": ei, "ood": eo}
        print(f"  [{name} T={ns}] ID(sat={ei['sat_acc']:.3f} node={ei['node_acc']:.3f} det={ei['det_acc']:.3f} unk={ei['unk_acc']:.3f} ex={ei['ep_exact']:.3f}) | OOD(sat={eo['sat_acc']:.3f} node={eo['node_acc']:.3f} det={eo['det_acc']:.3f} unk={eo['unk_acc']:.3f} ex={eo['ep_exact']:.3f})")
    return {"params": np, "steps": steps, "final_loss": round(last_l, 4), "evals": evals}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = {
        "train": HyperDataset(40000, "train_id", seed=9001),
        "val_id": HyperDataset(1500, "val_id", seed=9101),
        "ood": HyperDataset(1500, "ood_depth", seed=9201),
    }
    audit = hyper_leakage_audit(splits["val_id"], splits["ood"])
    print("HyperLogic-OOD leakage audit:", {k: round(v, 4) for k, v in audit.items()})

    res = {"audit": audit}
    res["ctrl0"] = train_s2_2_ctrl0(splits, device, budget_s=90.0, seed=42)
    res["s2_2a_pairwise_potts"] = train_s2_2_dyson(splits, device, use_hyperedges=False, budget_s=90.0, seed=42)
    res["s2_2b_hypergraph_dyson"] = train_s2_2_dyson(splits, device, use_hyperedges=True, budget_s=90.0, seed=42)

    out_path = os.path.join(os.path.dirname(__file__), "results", "stage2_s2_2_hyperlogic.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
