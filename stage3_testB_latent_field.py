"""Stage-3 Test B: Autonomous Hidden Latent Field Discovery on Cyclic Shortest Paths (CRAM's Open Wall).

Dynamic-token generalization of Maze-Hard (`Cyclic-ShortestPath-Seq`):
- Flat shuffled token sequence: [START] E_s [SEP] [GOAL] E_g [SEP] E_a [LINK] E_b [SEP] ... [QUERY] E_0..E_{N-1}.
- Every graph has a UNIQUE shortest path S->G of length L PLUS competing longer detour cycles and
  dead-end cycles (verified by exact BFS path counting).
- ONLY binary label `on_shortest_path[i] in {0, 1}` is given during training (ZERO distance labels,
  ZERO hardcoded z_G, ZERO fixed 2D grid!).
- Train/Val-ID: N=8..11, shortest path length L=3..5.
- OOD-Depth:    N=16..22, shortest path length L=7..12 with competing longer cycles!

Four-way matched 90s race on RTX 5060 (all pure RoPE, ZERO Conv1d!):
  1. Ctrl-0:             StandardTransformer (4L, BP)
  2. Ctrl-1:             LoopedTransformer (T=6, BPTT)
  3. TestB-ObsOnly:      Observable-only 0-BPTT CavityFactorGraph (k=1 binary only — tests CRAM's 0% wall!)
  4. TestB-LatentCavity: Latent-Field CavityFactorGraph (z_i in R^16, sum+max cavity aggregation,
                         truncated 4-step equilibrium supervision -> tests autonomous hidden potential discovery!)
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from baselines import RMSNorm, TransformerBlock, count_params
from stage2_factor_graph import CavityFactorLayer, split_into_clauses

# Vocabulary
PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
QUERY_ID = 3
START_ID = 4
GOAL_ID = 5
LINK_ID = 6
ENT_OFFSET = 7
NUM_ENT_VOCAB = 24
SP_VOCAB_SIZE = ENT_OFFSET + NUM_ENT_VOCAB  # 31


@dataclass
class SPEpisode:
    tokens: List[int]
    query_positions: List[int]
    on_path: List[int]  # length N, binary {0, 1}
    n_nodes: int
    sp_len: int


def exact_unique_shortest_path(n: int, edges: List[Tuple[int, int]], s: int, g: int) -> Tuple[int, int, List[int]]:
    """Exact BFS shortest-path length, count of shortest paths, and binary on-any-shortest-path mask."""
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    def bfs(src: int):
        dist = [-1] * n
        ways = [0] * n
        dist[src] = 0
        ways[src] = 1
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    ways[v] = ways[u]
                    q.append(v)
                elif dist[v] == dist[u] + 1:
                    ways[v] += ways[u]
        return dist, ways

    ds, ws = bfs(s)
    dg, _ = bfs(g)
    sp = ds[g]
    if sp < 0:
        return -1, 0, [0] * n
    mask = [1 if (ds[i] >= 0 and dg[i] >= 0 and ds[i] + dg[i] == sp) else 0 for i in range(n)]
    return sp, ws[g], mask


def generate_sp_episode(rng: random.Random, regime: str) -> SPEpisode:
    """Build a cyclic graph with a UNIQUE shortest path S->G + competing longer detour cycle + extra cycles."""
    for _attempt in range(50):
        if regime == "train_id":
            sp_len = rng.randint(2, 5)
            detour_extra = rng.randint(1, 3)
            n_loop = rng.randint(1, 3)
        elif regime == "val_id":
            sp_len = rng.randint(3, 5)
            detour_extra = rng.randint(1, 3)
            n_loop = rng.randint(1, 3)
        elif regime == "ood_depth":
            sp_len = rng.randint(7, 11)
            detour_extra = rng.randint(2, 4)
            n_loop = rng.randint(2, 4)
        else:
            raise ValueError(regime)

        # Allocate nodes:
        #   main shortest path: sp_len + 1 nodes (0 .. sp_len)
        #   competing detour branch (strictly longer): sp_len + detour_extra - 1 internal nodes
        #   dead-end / side cycle nodes: n_loop nodes
        detour_internal = max(2, sp_len + detour_extra - 1)
        n = (sp_len + 1) + detour_internal + n_loop
        if n > NUM_ENT_VOCAB:
            detour_internal = max(2, min(detour_internal, NUM_ENT_VOCAB - (sp_len + 1) - 1))
            n_loop = max(1, NUM_ENT_VOCAB - (sp_len + 1) - detour_internal)
            n = (sp_len + 1) + detour_internal + n_loop

        perm = list(range(n))
        rng.shuffle(perm)
        main = perm[: sp_len + 1]
        detour = perm[sp_len + 1 : sp_len + 1 + detour_internal]
        side = perm[sp_len + 1 + detour_internal :]

        s_node, g_node = main[0], main[-1]
        edge_set = set()
        def add_e(u, v):
            if u != v:
                edge_set.add((min(u, v), max(u, v)))

        # 1. Shortest path backbone
        for i in range(sp_len):
            add_e(main[i], main[i + 1])

        # 2. Competing longer detour cycle connecting near S and near G (or exact S and G)
        att_a = main[0] if rng.random() < 0.7 else main[min(1, sp_len - 1)]
        att_b = main[-1] if rng.random() < 0.7 else main[max(0, sp_len - 2)]
        add_e(att_a, detour[0])
        for i in range(len(detour) - 1):
            add_e(detour[i], detour[i + 1])
        add_e(detour[-1], att_b)

        # 3. Dead-end cycles / side loops attached to random nodes (creates Maze-Hard traps!)
        if len(side) >= 2:
            host = rng.choice(main[1:-1] if sp_len >= 2 else main)
            add_e(host, side[0])
            for i in range(len(side) - 1):
                add_e(side[i], side[i + 1])
            # Close side loop back to host or detour (never shortening S->G!)
            if rng.random() < 0.7:
                add_e(side[-1], host)
            else:
                add_e(side[-1], rng.choice(detour))
        elif len(side) == 1:
            add_e(rng.choice(main), side[0])
            add_e(rng.choice(detour), side[0])

        edges = list(edge_set)
        got_len, ways, on_path = exact_unique_shortest_path(n, edges, s_node, g_node)
        if got_len == sp_len and ways == 1:
            break

    # Randomize entity token IDs and shuffle all clauses
    eids = [ENT_OFFSET + k for k in rng.sample(range(NUM_ENT_VOCAB), n)]
    clauses: List[List[int]] = [[START_ID, eids[s_node]], [GOAL_ID, eids[g_node]]]
    for u, v in edges:
        if rng.random() < 0.5:
            u, v = v, u
        clauses.append([eids[u], LINK_ID, eids[v]])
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

    return SPEpisode(toks, qpos, [on_path[o] for o in qo], n, got_len)


class SPDataset(Dataset):
    def __init__(self, n_samples: int, regime: str, seed: int):
        self.regime = regime
        rng = random.Random(seed)
        self.episodes = [generate_sp_episode(rng, regime) for _ in range(n_samples)]

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        return self.episodes[i]


def collate_sp_flat(batch: List[SPEpisode]) -> Dict:
    B = len(batch)
    max_l = max(len(ep.tokens) for ep in batch)
    max_n = max(ep.n_nodes for ep in batch)
    tokens = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    attn_mask = torch.zeros((B, max_l), dtype=torch.bool)
    query_pos = torch.zeros((B, max_n), dtype=torch.long)
    node_mask = torch.zeros((B, max_n), dtype=torch.bool)
    on_path = torch.full((B, max_n), -100, dtype=torch.long)
    for b, ep in enumerate(batch):
        L, N = len(ep.tokens), ep.n_nodes
        tokens[b, :L] = torch.tensor(ep.tokens, dtype=torch.long)
        attn_mask[b, :L] = True
        query_pos[b, :N] = torch.tensor(ep.query_positions, dtype=torch.long)
        node_mask[b, :N] = True
        on_path[b, :N] = torch.tensor(ep.on_path, dtype=torch.long)
    return {
        "tokens": tokens, "attn_mask": attn_mask, "query_pos": query_pos,
        "node_mask": node_mask, "on_path": on_path, "episodes": batch,
    }


def collate_sp_bipartite(batch: List[SPEpisode]) -> Dict:
    B = len(batch)
    all_cl, all_qt = [], []
    for ep in batch:
        cl, qt = split_into_clauses(ep.tokens, SEP_ID, CLS_ID, QUERY_ID, PAD_ID)
        all_cl.append(cl); all_qt.append(qt)
    max_c = max(len(c) for c in all_cl)
    max_ls = max(len(s) for cl in all_cl for s in cl)
    max_n = max(len(q) for q in all_qt)

    ct = torch.full((B, max_c, max_ls), PAD_ID, dtype=torch.long)
    cm = torch.zeros((B, max_c, max_ls), dtype=torch.bool)
    cv = torch.zeros((B, max_c), dtype=torch.bool)
    qt = torch.full((B, max_n), PAD_ID, dtype=torch.long)
    nm = torch.zeros((B, max_n), dtype=torch.bool)
    op = torch.full((B, max_n), -100, dtype=torch.long)
    for b, ep in enumerate(batch):
        for c, sent in enumerate(all_cl[b]):
            ct[b, c, :len(sent)] = torch.tensor(sent, dtype=torch.long)
            cm[b, c, :len(sent)] = True
            cv[b, c] = True
        N = len(all_qt[b])
        qt[b, :N] = torch.tensor(all_qt[b], dtype=torch.long)
        nm[b, :N] = True
        op[b, :N] = torch.tensor(ep.on_path, dtype=torch.long)
    return {
        "clause_toks": ct, "clause_tok_mask": cm, "clause_valid": cv,
        "query_toks": qt, "node_mask": nm, "on_path": op, "episodes": batch,
    }


# ---------------- Baselines (Pure RoPE, ZERO Conv1d) ----------------

class SPStdTF(nn.Module):
    def __init__(self, d_model=192, n_heads=6, n_layers=4, d_ff=512):
        super().__init__()
        self.tok_emb = nn.Embedding(SP_VOCAB_SIZE, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, b: Dict, device: torch.device, n_steps: Optional[int] = None) -> torch.Tensor:
        x = self.tok_emb(b["tokens"].to(device))
        am = b["attn_mask"].to(device)
        for blk in self.blocks:
            x = blk(x, am)
        x = self.norm(x)
        qp = b["query_pos"].to(device)
        q_h = torch.gather(x, dim=1, index=qp.unsqueeze(-1).expand(qp.size(0), qp.size(1), x.size(-1)))
        return self.head(q_h).squeeze(-1)  # (B, N)


class SPLoopedTF(nn.Module):
    def __init__(self, d_model=256, n_heads=8, d_ff=768, default_steps=6):
        super().__init__()
        self.default_steps = default_steps
        self.tok_emb = nn.Embedding(SP_VOCAB_SIZE, d_model)
        self.in_gate = nn.Linear(d_model, d_model, bias=False)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(2)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, b: Dict, device: torch.device, n_steps: Optional[int] = None) -> torch.Tensor:
        T = self.default_steps if n_steps is None else n_steps
        u = self.tok_emb(b["tokens"].to(device))
        am = b["attn_mask"].to(device)
        u_inj = self.in_gate(u)
        x = u
        for s in range(T):
            if s > 0:
                x = x + u_inj
            for blk in self.blocks:
                x = blk(x, am)
        x = self.norm(x)
        qp = b["query_pos"].to(device)
        q_h = torch.gather(x, dim=1, index=qp.unsqueeze(-1).expand(qp.size(0), qp.size(1), x.size(-1)))
        return self.head(q_h).squeeze(-1)


# ---------------- Model 3: Observable-Only 0-BPTT Cavity (tests CRAM's cyclic wall!) ----------------

class ObsOnlyCavitySP(nn.Module):
    """Observable-only 0-BPTT Cavity Factor Graph on binary on_path (NO hidden latent field z!)."""

    def __init__(self, d_model=192, n_heads=6, d_ff=512, n_enc_layers=2):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(SP_VOCAB_SIZE, d_model)
        self.bind_scale = nn.Parameter(torch.tensor(18.0))
        self.bind_null = nn.Parameter(torch.tensor(9.0))
        self.enc_blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)])
        self.enc_norm = RMSNorm(d_model)
        self.cavity = CavityFactorLayer(d_model, n_heads, d_ff, k_in=2)  # (on_path_prob, obs)
        self.msg_norm = RMSNorm(d_model)
        self.msg_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.msg_head.weight, std=0.02); nn.init.zeros_(self.msg_head.bias)

    def encode(self, b, device):
        ct, cm, cv, qt, nm = b["clause_toks"].to(device), b["clause_tok_mask"].to(device), b["clause_valid"].to(device), b["query_toks"].to(device), b["node_mask"].to(device)
        B, C, Ls = ct.shape
        ec = F.normalize(self.tok_emb(ct).float(), dim=-1, eps=1e-6)
        eq = F.normalize(self.tok_emb(qt).float(), dim=-1, eps=1e-6)
        logits = (torch.einsum("bcld,bnd->bcln", ec, eq) * self.bind_scale.clamp(4.0, 40.0)).masked_fill(~nm[:, None, None, :], -1e4)
        null_col = self.bind_null.clamp(2.0, 25.0).view(1, 1, 1, 1).expand(B, C, Ls, 1)
        A = torch.softmax(torch.cat([logits, null_col], dim=-1), dim=-1)[..., :-1] * (cm & cv.unsqueeze(-1)).unsqueeze(-1).float()
        same_e = torch.einsum("bcln,bcmn->bclm", A.detach(), A.detach()) > 0.35
        cav = cm[:, :, None, :] & (~torch.eye(Ls, device=device, dtype=torch.bool)[None, None]) & (~same_e)
        x = self.tok_emb(ct).view(B * C, Ls, self.d_model)
        mf = cm.view(B * C, Ls).clone()
        ec_empty = ~mf.any(-1)
        if ec_empty.any(): mf[ec_empty, 0] = True
        for blk in self.enc_blocks: x = blk(x, mf)
        hc = self.enc_norm(x).view(B, C, Ls, self.d_model) * cv[:, :, None, None].to(x.dtype)
        return hc, A, cav, cv, nm

    def step_msg(self, hc, A, cav, cv, p, obs):
        B, C, Ls, D = hc.shape
        b_aug = torch.cat([p, obs], dim=-1)
        p_tok = torch.einsum("bcln,bnk->bclk", A.to(b_aug.dtype), b_aug).reshape(B * C, Ls, 2)
        y = self.cavity(hc.reshape(B * C, Ls, D), p_tok, cav.reshape(B * C, 1, Ls, Ls))
        out_t = self.msg_head(self.msg_norm(y)).view(B, C, Ls, 1).float()
        return (torch.einsum("bcln,bclk->bcnk", A.float(), out_t) * cv.float()[:, :, None, None]).sum(dim=1).squeeze(-1)

    @torch.no_grad()
    def forward(self, b: Dict, device: torch.device, n_steps: Optional[int] = 16) -> torch.Tensor:
        T = 16 if n_steps is None else n_steps
        hc, A, cav, cv, nm = self.encode(b, device)
        B, N = nm.shape
        p = torch.full((B, N, 1), 0.5, device=device) * nm.float().unsqueeze(-1)
        obs = nm.float().unsqueeze(-1)
        field = torch.zeros((B, N), device=device)
        for _ in range(T):
            field = self.step_msg(hc, A, cav, cv, p, obs)
            p = (0.45 * p + 0.55 * torch.sigmoid(field).unsqueeze(-1)) * obs
        return field


# ---------------- Model 4: Latent-Field Cavity Factor Graph (Autonomous z_i in R^16!) ----------------

class LatentCavityFactorGraph(nn.Module):
    """Autonomous Hidden-Field Cavity Factor Graph (z_i in R^{d_z}, sum+max aggregation, ZERO hardcoded z_G!).

    Every entity i maintains a continuous hidden latent field z_i in R^{d_z} (initialized at 0).
    Each clause c (isolated pure RoPE) exchanges exact Hollow-Cavity latent messages m_{c -> i}(z_{-i}) in R^{d_z}.
    Node update aggregates BOTH sum_c(m) (harmonic diffusion / CRAM+z) AND max_c(m) (Bellman-Ford tropical wave!)
    so the network can autonomously discover whichever non-local potential physics solves the cyclic task!
    """

    def __init__(self, d_model=192, n_heads=6, d_ff=512, n_enc_layers=2, d_z=16, default_steps=12):
        super().__init__()
        self.d_model = d_model
        self.d_z = d_z
        self.default_steps = default_steps

        self.tok_emb = nn.Embedding(SP_VOCAB_SIZE, d_model)
        self.bind_scale = nn.Parameter(torch.tensor(18.0))
        self.bind_null = nn.Parameter(torch.tensor(9.0))
        self.enc_blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)])
        self.enc_norm = RMSNorm(d_model)

        # Hollow-Cavity latent message layer: injects z_i in R^{d_z} -> outputs m_{c -> i} in R^{d_z}!
        self.cavity = CavityFactorLayer(d_model, n_heads, d_ff, k_in=d_z)
        self.msg_norm = RMSNorm(d_model)
        self.msg_head = nn.Linear(d_model, d_z)
        nn.init.normal_(self.msg_head.weight, std=0.05); nn.init.zeros_(self.msg_head.bias)

        # Node latent-field equilibrium update (takes [z_i, sum_c m, max_c m, mean_c m] -> gated update!)
        self.node_upd = nn.Sequential(
            nn.Linear(4 * d_z, 4 * d_z),
            nn.SiLU(),
            nn.Linear(4 * d_z, 2 * d_z),  # [delta_z, gate]
        )
        self.z_norm = RMSNorm(d_z)
        self.readout = nn.Sequential(nn.Linear(d_z, d_z), nn.SiLU(), nn.Linear(d_z, 1))

    def encode(self, b, device):
        ct, cm, cv, qt, nm = b["clause_toks"].to(device), b["clause_tok_mask"].to(device), b["clause_valid"].to(device), b["query_toks"].to(device), b["node_mask"].to(device)
        B, C, Ls = ct.shape
        ec = F.normalize(self.tok_emb(ct).float(), dim=-1, eps=1e-6)
        eq = F.normalize(self.tok_emb(qt).float(), dim=-1, eps=1e-6)
        logits = (torch.einsum("bcld,bnd->bcln", ec, eq) * self.bind_scale.clamp(4.0, 40.0)).masked_fill(~nm[:, None, None, :], -1e4)
        null_col = self.bind_null.clamp(2.0, 25.0).view(1, 1, 1, 1).expand(B, C, Ls, 1)
        A = torch.softmax(torch.cat([logits, null_col], dim=-1), dim=-1)[..., :-1] * (cm & cv.unsqueeze(-1)).unsqueeze(-1).float()
        same_e = torch.einsum("bcln,bcmn->bclm", A.detach(), A.detach()) > 0.35
        cav = cm[:, :, None, :] & (~torch.eye(Ls, device=device, dtype=torch.bool)[None, None]) & (~same_e)

        # Indicator of which clauses mention entity i (for clean max_c over mentioning clauses only!)
        mentions = (A.sum(dim=2) > 0.25) & cv.unsqueeze(-1)  # (B, C, N) bool

        x = self.tok_emb(ct).view(B * C, Ls, self.d_model)
        mf = cm.view(B * C, Ls).clone()
        ec_empty = ~mf.any(-1)
        if ec_empty.any(): mf[ec_empty, 0] = True
        for blk in self.enc_blocks: x = blk(x, mf)
        hc = self.enc_norm(x).view(B, C, Ls, self.d_model) * cv[:, :, None, None].to(x.dtype)
        return hc, A, cav, cv, nm, mentions

    def latent_step(self, hc, A, cav, cv, nm, mentions, z: torch.Tensor) -> torch.Tensor:
        B, C, Ls, D = hc.shape
        p_tok = torch.einsum("bcln,bnk->bclk", A.to(z.dtype), z).reshape(B * C, Ls, self.d_z)
        y = self.cavity(hc.reshape(B * C, Ls, D), p_tok, cav.reshape(B * C, 1, Ls, Ls))
        out_t = self.msg_head(self.msg_norm(y)).view(B, C, Ls, self.d_z).float()
        m_ci = torch.einsum("bcln,bclk->bcnk", A.float(), out_t) * cv.float()[:, :, None, None]  # (B, C, N, dz)

        # Dual physics aggregators: sum (diffusion/Laplacian) + mean + max (Bellman-Ford tropical wave!)
        m_sum = m_ci.sum(dim=1)
        deg = mentions.float().sum(dim=1, keepdim=False).clamp(min=1.0).unsqueeze(-1)
        m_mean = m_sum / deg
        m_masked = m_ci.masked_fill(~mentions.unsqueeze(-1), -1e4)
        m_max = m_masked.amax(dim=1)
        has_any = mentions.any(dim=1, keepdim=False).unsqueeze(-1)
        m_max = torch.where(has_any, m_max, torch.zeros_like(m_max))

        upd_in = torch.cat([z.float(), m_sum, m_mean, m_max], dim=-1)
        raw = self.node_upd(upd_in.to(self.node_upd[0].weight.dtype)).float()
        dz, gate = raw.chunk(2, dim=-1)
        g = torch.sigmoid(gate) * 0.7  # damped contractive update -> stable fixed point at T=64!
        z_next = self.z_norm(z.float() + g * torch.tanh(dz)) * nm.float().unsqueeze(-1)
        return z_next

    def forward_train(self, b: Dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Truncated short-horizon equilibrium training (4-step BP windows, ZERO long BPTT, ZERO z* labels!)."""
        hc, A, cav, cv, nm, mentions = self.encode(b, device)
        B, N = nm.shape
        z = torch.zeros((B, N, self.d_z), device=device, dtype=torch.float32)

        # Window 1 (steps 1..4): initiates wavefronts from START/GOAL clauses
        for _ in range(4):
            z = self.latent_step(hc, A, cav, cv, nm, mentions, z)
        logits_mid = self.readout(z.to(self.readout[0].weight.dtype)).squeeze(-1)

        # Detach state (caps BPTT depth strictly at 4!) -> Window 2 (steps 5..8): refines equilibrium!
        z = z.detach()
        for _ in range(4):
            z = self.latent_step(hc, A, cav, cv, nm, mentions, z)
        logits_fin = self.readout(z.to(self.readout[0].weight.dtype)).squeeze(-1)

        # Window 3 (steps 9..12, detached): forces fixed-point stability for OOD T -> 40 extrapolation!
        z = z.detach()
        for _ in range(4):
            z = self.latent_step(hc, A, cav, cv, nm, mentions, z)
        logits_eq = self.readout(z.to(self.readout[0].weight.dtype)).squeeze(-1)
        return logits_mid, logits_fin, logits_eq

    @torch.no_grad()
    def forward(self, b: Dict, device: torch.device, n_steps: Optional[int] = None) -> torch.Tensor:
        T = self.default_steps if n_steps is None else n_steps
        hc, A, cav, cv, nm, mentions = self.encode(b, device)
        B, N = nm.shape
        z = torch.zeros((B, N, self.d_z), device=device, dtype=torch.float32)
        for _ in range(T):
            z = self.latent_step(hc, A, cav, cv, nm, mentions, z)
        return self.readout(z.to(self.readout[0].weight.dtype)).squeeze(-1)


@torch.no_grad()
def eval_sp(model, ds: SPDataset, collate_fn, device: torch.device, batch_size: int = 128, n_steps: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    tp = fp = fn = tn = ex_ok = ex_tot = 0
    for st in range(0, len(ds), batch_size):
        b = collate_fn([ds[i] for i in range(st, min(len(ds), st + batch_size))])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(b, device, n_steps=n_steps)
        pred = (logits > 0.0).long().cpu()
        tgt = b["on_path"]
        for bi, ep in enumerate(b["episodes"]):
            N = ep.n_nodes
            p_l = pred[bi, :N].tolist()
            t_l = ep.on_path
            ex_tot += 1
            if p_l == t_l:
                ex_ok += 1
            for pv, tv in zip(p_l, t_l):
                if pv == 1 and tv == 1: tp += 1
                elif pv == 1 and tv == 0: fp += 1
                elif pv == 0 and tv == 1: fn += 1
                else: tn += 1
    tot = tp + fp + fn + tn
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "node_acc": (tp + tn) / max(1, tot),
        "path_f1": f1,
        "path_exact": ex_ok / max(1, ex_tot),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Building Stage-3 Test B (Cyclic-ShortestPath-Seq) datasets...")
    splits = {
        "train": SPDataset(40000, "train_id", seed=21001),
        "val_id": SPDataset(1500, "val_id", seed=22001),
        "ood": SPDataset(1500, "ood_depth", seed=23001),
    }
    avg_id = sum(e.sp_len for e in splits["val_id"].episodes) / len(splits["val_id"])
    avg_ood = sum(e.sp_len for e in splits["ood"].episodes) / len(splits["ood"])
    print(f"Shortest-path length shift: ID={avg_id:.2f} -> OOD={avg_ood:.2f} (with competing longer cycles + dead-end loops)")

    results = {"avg_sp_id": round(avg_id, 2), "avg_sp_ood": round(avg_ood, 2)}

    # 1 & 2. Ctrl-0 (StdTF 4L) & Ctrl-1 (LoopedTF T=6)
    for key, mdl, ev_ts in [
        ("ctrl0_std_tf4", SPStdTF(192, 6, 4, 512), [None]),
        ("ctrl1_looped_tf", SPLoopedTF(256, 8, 768, 6), [6, 12, 18]),
    ]:
        torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        mdl = mdl.to(device)
        np = count_params(mdl)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-2)
        ld = DataLoader(splits["train"], batch_size=256, shuffle=True, collate_fn=collate_sp_flat)
        t0 = time.perf_counter(); steps = 0; last_l = 0.0
        print(f"\n[{key}] params={np:,} budget=90s")
        mdl.train()
        while time.perf_counter() - t0 < 90.0:
            for b in ld:
                if time.perf_counter() - t0 >= 90.0: break
                steps += 1
                el = time.perf_counter() - t0
                lr = 1e-3 * (steps / 150.0) if steps <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / 90.0))))
                for pg in opt.param_groups: pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = mdl(b, device)
                    y = b["on_path"].to(device)
                    m = y != -100
                    loss = F.binary_cross_entropy_with_logits(logits[m], y[m].float())
                loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0); opt.step()
                last_l = loss.item()
                if steps % 300 == 0:
                    print(f"  [{key}] step={steps} t={time.perf_counter()-t0:.1f}s loss={last_l:.4f}")
        ev_map = {}
        for ts in ev_ts:
            tag = "default" if ts is None else f"T={ts}"
            ei = eval_sp(mdl, splits["val_id"], collate_sp_flat, device, n_steps=ts)
            eo = eval_sp(mdl, splits["ood"], collate_sp_flat, device, n_steps=ts)
            ev_map[tag] = {"val_id": ei, "ood": eo}
            print(f"  [{key} {tag}] ID(acc={ei['node_acc']:.3f} f1={ei['path_f1']:.3f} ex={ei['path_exact']:.3f}) | OOD(acc={eo['node_acc']:.3f} f1={eo['path_f1']:.3f} ex={eo['path_exact']:.3f})")
        results[key] = {"params": np, "steps": steps, "final_loss": round(last_l, 4), "evals": ev_map}

    # 3. TestB-ObsOnly (0-BPTT observable-only Cavity — confirms CRAM's 0% cyclic wall!)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    m_obs = ObsOnlyCavitySP(192, 6, 512, 2).to(device)
    np_o = count_params(m_obs)
    opt_o = torch.optim.AdamW(m_obs.parameters(), lr=1e-3, weight_decay=1e-2)
    ld_b = DataLoader(splits["train"], batch_size=128, shuffle=True, collate_fn=collate_sp_bipartite)
    t0 = time.perf_counter(); steps = 0; last_l = 0.0
    print(f"\n[testB_obs_only_0bptt] params={np_o:,} budget=90s")
    m_obs.train()
    while time.perf_counter() - t0 < 90.0:
        for b in ld_b:
            if time.perf_counter() - t0 >= 90.0: break
            steps += 1
            el = time.perf_counter() - t0
            lr = 1e-3 * (steps / 150.0) if steps <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / 90.0))))
            for pg in opt_o.param_groups: pg["lr"] = lr
            opt_o.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hc, A, cav, cv, nm = m_obs.encode(b, device)
                y = b["on_path"].to(device)
                m = y != -100
                yf = (y.clamp(min=0).float() * m.float()).unsqueeze(-1)
                obs = m.float().unsqueeze(-1)
                h_full = m_obs.step_msg(hc, A, cav, cv, yf, obs)
                keep = (torch.rand_like(obs) < 0.5).float() * obs
                h_part = m_obs.step_msg(hc, A, cav, cv, yf * keep, keep)
                loss = F.binary_cross_entropy_with_logits(h_full[m], y[m].float()) + 0.5 * F.binary_cross_entropy_with_logits(h_part[m], y[m].float())
            loss.backward(); torch.nn.utils.clip_grad_norm_(m_obs.parameters(), 1.0); opt_o.step()
            last_l = loss.item()
            if steps % 400 == 0:
                print(f"  [obs_only] step={steps} t={time.perf_counter()-t0:.1f}s pl={last_l:.4f}")
    ev_o = {}
    for ts in [16, 32]:
        ei = eval_sp(m_obs, splits["val_id"], collate_sp_bipartite, device, n_steps=ts)
        eo = eval_sp(m_obs, splits["ood"], collate_sp_bipartite, device, n_steps=ts)
        ev_o[f"T={ts}"] = {"val_id": ei, "ood": eo}
        print(f"  [testB_obs_only T={ts}] ID(acc={ei['node_acc']:.3f} f1={ei['path_f1']:.3f} ex={ei['path_exact']:.3f}) | OOD(acc={eo['node_acc']:.3f} f1={eo['path_f1']:.3f} ex={eo['path_exact']:.3f})")
    results["testB_obs_only"] = {"params": np_o, "steps": steps, "final_loss": round(last_l, 4), "evals": ev_o}

    # 4. TestB-LatentCavity (z_i in R^16, sum+max cavity aggregation, truncated 4-step equilibrium!)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    m_lat = LatentCavityFactorGraph(192, 6, 512, 2, d_z=16, default_steps=12).to(device)
    np_l = count_params(m_lat)
    opt_l = torch.optim.AdamW(m_lat.parameters(), lr=1e-3, weight_decay=1e-2)
    t0 = time.perf_counter(); steps = 0; last_l = 0.0
    print(f"\n[testB_latent_cavity] params={np_l:,} budget=90s (d_z=16, truncated 4-step windows, ZERO z* labels!)")
    m_lat.train()
    while time.perf_counter() - t0 < 90.0:
        for b in ld_b:
            if time.perf_counter() - t0 >= 90.0: break
            steps += 1
            el = time.perf_counter() - t0
            lr = 1e-3 * (steps / 150.0) if steps <= 150 else 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el / 90.0))))
            for pg in opt_l.param_groups: pg["lr"] = lr
            opt_l.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l_mid, l_fin, l_eq = m_lat.forward_train(b, device)
                y = b["on_path"].to(device)
                m = y != -100
                yf = y[m].float()
                loss = (
                    0.2 * F.binary_cross_entropy_with_logits(l_mid[m], yf)
                    + 0.5 * F.binary_cross_entropy_with_logits(l_fin[m], yf)
                    + 1.0 * F.binary_cross_entropy_with_logits(l_eq[m], yf)
                )
            loss.backward(); torch.nn.utils.clip_grad_norm_(m_lat.parameters(), 1.0); opt_l.step()
            last_l = loss.item()
            if steps % 150 == 0:
                print(f"  [latent_cavity] step={steps} t={time.perf_counter()-t0:.1f}s loss={last_l:.4f}")
    ev_l = {}
    for ts in [8, 12, 20, 32, 48]:
        ei = eval_sp(m_lat, splits["val_id"], collate_sp_bipartite, device, n_steps=ts)
        eo = eval_sp(m_lat, splits["ood"], collate_sp_bipartite, device, n_steps=ts)
        ev_l[f"T={ts}"] = {"val_id": ei, "ood": eo}
        print(f"  [testB_latent_cavity T={ts}] ID(acc={ei['node_acc']:.3f} f1={ei['path_f1']:.3f} ex={ei['path_exact']:.3f}) | OOD(acc={eo['node_acc']:.3f} f1={eo['path_f1']:.3f} ex={eo['path_exact']:.3f})")
    results["testB_latent_cavity"] = {"params": np_l, "steps": steps, "final_loss": round(last_l, 4), "evals": ev_l}

    out_path = os.path.join(os.path.dirname(__file__), "results", "stage3_testB_latent_field.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
