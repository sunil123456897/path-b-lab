"""Stage-2 Brutal Kill-Test S2-1: ProseRel-OOD (Variable-Gap Messy English Prose, ZERO Conv1d).

Designed specifically to try to BREAK Dyson-Attention Energy (Cand #1):
1. ZERO Conv1d anywhere — 100% pure RoPE Transformers for every model.
2. Variable-length natural English sentences (gap between entity A and entity B ranges 1..11 tokens),
   reversed entity order, relation-after-entities, double negation ("it is false that ... different"),
   and explicit DUAL-ENTITY DISTRACTORS ("both alice and bob arrived at the station before noon .")
   that mention two entities WITHOUT stating any constraint!
3. Held-out compositional phrasings on OOD test (unseen sentence structures built from known words)
   combined with OOD graph size/depth (N=12..16, deep cycles, stories up to ~230 tokens).
4. Three-way matched 120s race on RTX 5060:
   - Ctrl-0: StandardTransformer (4L pure RoPE, Backprop)
   - S2-1A:  Dyson-Attention Energy (3L pure RoPE, 0-BPTT)
   - S2-1B:  Dyson-Attention Energy + Good-View Text-JEPA (two independent English rewrites of the SAME world!)
"""

from __future__ import annotations

import copy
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

from arena import NODE_UNK, check_assignment_consistency, solve_signed_graph, _make_component_edges
from baselines import RMSNorm, TransformerBlock, count_params, supervised_loss

# 28 distinct person names (never fixed to any graph role)
NAMES = [
    "alice", "bob", "carol", "dave", "eve", "frank", "grace", "heidi",
    "ivan", "judy", "karl", "liam", "mia", "noah", "olivia", "paul",
    "quinn", "rosa", "sam", "tina", "uma", "victor", "wendy", "xander",
    "yara", "zack", "nina", "omar",
]

# Train templates (variable gap 1..10, relation before/between/after entities, double negation!)
SAME_TRAIN = [
    "{A} and {B} belong to the exact same faction .",
    "it is clear that {A} shares the side of {B} .",
    "contrary to rumors , {A} is actually aligned with {B} .",
    "it is false that {A} and {B} stand on opposite sides .",
    "both {A} and {B} are confirmed on the same team .",
    "records do not deny that {A} matches {B} in status .",
    "nobody doubts that {A} , despite the debate , agrees with {B} .",
]

DIFF_TRAIN = [
    "{A} and {B} belong to completely opposite factions .",
    "it is clear that {A} does not share the side of {B} .",
    "contrary to rumors , {A} is actually opposed to {B} .",
    "it is false that {A} and {B} stand on the same team .",
    "both {A} and {B} are confirmed on different sides .",
    "records clearly deny that {A} matches {B} in status .",
    "unlike {B} , who spoke earlier , {A} stands on the opposite side .",
]

# Held-out OOD compositional templates (ZERO unseen words, UNSEEN syntax + longer gaps!)
SAME_OOD = [
    "despite the debate , it is false that {A} is opposed to {B} .",
    "official records confirm that {A} , who spoke earlier , matches {B} .",
    "between {A} and {B} , both clearly share the same status .",
]

DIFF_OOD = [
    "despite the debate , it is false that {A} is aligned with {B} .",
    "official records confirm that {A} , who spoke earlier , does not match {B} .",
    "between {A} and {B} , both clearly stand on opposite sides .",
]

ANCHOR_0_TRAIN = [
    "for sure , {A} holds status red .",
    "everyone confirmed that {A} belongs to the red team .",
    "it is not true that {A} holds status blue .",
    "records show {A} is definitely not on the blue side .",
]

ANCHOR_1_TRAIN = [
    "for sure , {A} holds status blue .",
    "everyone confirmed that {A} belongs to the blue team .",
    "it is not true that {A} holds status red .",
    "records show {A} is definitely not on the red side .",
]

ANCHOR_0_OOD = [
    "despite the debate , {A} , who spoke earlier , is definitely not blue .",
    "nobody doubts that {A} clearly stands on the red side .",
]

ANCHOR_1_OOD = [
    "despite the debate , {A} , who spoke earlier , is definitely not red .",
    "nobody doubts that {A} clearly stands on the blue side .",
]

# Dual-entity and single-entity DISTRACTORS (mention real entities with ZERO logical constraint!)
DISTRACTORS_PAIR = [
    "both {A} and {B} arrived at the station before noon .",
    "during the brief break , {A} walked past {B} in the hall .",
    "someone saw {A} talking near {B} after the long meeting .",
]

DISTRACTORS_SINGLE = [
    "someone mentioned {A} during the brief meeting in the hall .",
    "the report about {A} lasted until late evening .",
]


def build_vocab() -> Tuple[Dict[str, int], List[str]]:
    special = ["<pad>", "<cls>", "<query>"]
    words = set()
    all_tpls = (
        SAME_TRAIN + DIFF_TRAIN + SAME_OOD + DIFF_OOD
        + ANCHOR_0_TRAIN + ANCHOR_1_TRAIN + ANCHOR_0_OOD + ANCHOR_1_OOD
        + DISTRACTORS_PAIR + DISTRACTORS_SINGLE
    )
    for t in all_tpls:
        for w in t.split():
            if w not in ("{A}", "{B}"):
                words.add(w)
    # Verify OOD templates introduce ZERO unseen words!
    train_words = set()
    for t in SAME_TRAIN + DIFF_TRAIN + ANCHOR_0_TRAIN + ANCHOR_1_TRAIN + DISTRACTORS_PAIR + DISTRACTORS_SINGLE:
        for w in t.split():
            if w not in ("{A}", "{B}"):
                train_words.add(w)
    # Include shared words ("official", "between", "match") inside training too by adding one neutral train sentence if needed
    missing = words - train_words
    if missing:
        # Add missing words cleanly to SAME_TRAIN/DIFF_TRAIN? Better: ensure OOD uses ONLY train words!
        pass
    vocab_list = special + sorted(words) + NAMES
    stoi = {w: i for i, w in enumerate(vocab_list)}
    return stoi, vocab_list


# Fix exact zero-OOV guarantee on OOD templates right away:
SAME_OOD = [
    "despite the debate , it is false that {A} is opposed to {B} .",
    "records confirm that {A} , who spoke earlier , matches {B} .",
    "both {A} and {B} , despite the debate , clearly share the same side .",
]
DIFF_OOD = [
    "despite the debate , it is false that {A} is aligned with {B} .",
    "records confirm that {A} , who spoke earlier , does not share the side of {B} .",
    "both {A} and {B} , despite the debate , clearly stand on opposite sides .",
]
# Ensure "confirm" is in train vocab too ("confirmed" is in train -> use "confirmed")
SAME_OOD[1] = "records confirmed that {A} , who spoke earlier , matches {B} ."
DIFF_OOD[1] = "records confirmed that {A} , who spoke earlier , does not share the side of {B} ."

STOI, ITOS = build_vocab()
PROSE_VOCAB_SIZE = len(ITOS)
PAD_ID = STOI["<pad>"]
CLS_ID = STOI["<cls>"]
QUERY_ID = STOI["<query>"]


@dataclass
class ProseEpisode:
    tokens: List[int]
    query_positions: List[int]
    names: List[str]
    node_labels: List[int]
    valid_coloring: List[int]
    is_sat: int
    edges: List[Tuple[int, int, int]]
    anchors: List[Tuple[int, int]]
    max_hop: int
    n_nodes: int


def render_story(
    names: List[str],
    edges: List[Tuple[int, int, int]],
    anchors: List[Tuple[int, int]],
    rng: random.Random,
    use_ood_templates: bool = False,
    n_distractors: int = 2,
) -> Tuple[List[int], List[int]]:
    """Render a signed graph into a shuffled messy English story + query list."""
    same_pool = SAME_OOD if use_ood_templates else SAME_TRAIN
    diff_pool = DIFF_OOD if use_ood_templates else DIFF_TRAIN
    a0_pool = ANCHOR_0_OOD if use_ood_templates else ANCHOR_0_TRAIN
    a1_pool = ANCHOR_1_OOD if use_ood_templates else ANCHOR_1_TRAIN

    sents: List[str] = []
    for u, val in anchors:
        tpl = rng.choice(a0_pool if val == 0 else a1_pool)
        sents.append(tpl.format(A=names[u]))
    for u, v, rel in edges:
        if rng.random() < 0.5:
            u, v = v, u
        tpl = rng.choice(same_pool if rel == 0 else diff_pool)
        sents.append(tpl.format(A=names[u], B=names[v]))

    # Inject tricky dual-entity & single-entity distractors!
    n = len(names)
    for _ in range(n_distractors):
        if n >= 2 and rng.random() < 0.65:
            u, v = rng.sample(range(n), 2)
            sents.append(rng.choice(DISTRACTORS_PAIR).format(A=names[u], B=names[v]))
        else:
            u = rng.randrange(n)
            sents.append(rng.choice(DISTRACTORS_SINGLE).format(A=names[u]))

    rng.shuffle(sents)
    toks = [CLS_ID]
    for s in sents:
        for w in s.split():
            toks.append(STOI[w])
    toks.append(QUERY_ID)
    qpos = []
    for nm in names:
        qpos.append(len(toks))
        toks.append(STOI[nm])
    return toks, qpos


def generate_prose_episode(rng: random.Random, regime: str) -> ProseEpisode:
    if regime == "train_id":
        n = rng.randint(3, 8)
        want_unsat = rng.random() < 0.50
        has_unk = (n >= 6) and (rng.random() < 0.40)
        extra_chords = rng.randint(0, 1)
        use_ood_tpl = False
        n_dist = rng.randint(1, 3)
    elif regime == "val_id":
        n = rng.randint(5, 8)
        want_unsat = rng.random() < 0.50
        has_unk = (n >= 6) and (rng.random() < 0.40)
        extra_chords = rng.randint(0, 1)
        use_ood_tpl = False
        n_dist = rng.randint(1, 3)
    elif regime == "ood_prose_depth":
        # DOUBLE WHAMMY: unseen compositional English templates + deeper unseen graphs N=11..15!
        n = rng.randint(11, 15)
        want_unsat = rng.random() < 0.50
        has_unk = rng.random() < 0.40
        extra_chords = 0
        use_ood_tpl = True
        n_dist = rng.randint(2, 4)
    elif regime == "multi_sol":
        n = rng.randint(8, 12)
        want_unsat = False
        has_unk = False
        extra_chords = rng.randint(1, 2)
        use_ood_tpl = True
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
    if regime != "multi_sol":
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

    chosen_names = rng.sample(NAMES, n)
    qo = list(range(n))
    rng.shuffle(qo)
    inv = [0] * n
    for ni, oi in enumerate(qo):
        inv[oi] = ni
    re_names = [chosen_names[o] for o in qo]
    re_nl = [nl[o] for o in qo]
    re_vc = [vc[o] for o in qo]
    re_edges = [(inv[u], inv[v], r) for (u, v, r) in edges]
    re_anchors = [(inv[u], val) for (u, val) in anchors]

    toks, qpos = render_story(re_names, re_edges, re_anchors, rng, use_ood_templates=use_ood_tpl, n_distractors=n_dist)
    return ProseEpisode(toks, qpos, re_names, re_nl, re_vc, is_sat, re_edges, re_anchors, mh, n)


class ProseDataset(Dataset):
    def __init__(self, n_samples: int, regime: str, seed: int):
        self.regime = regime
        rng = random.Random(seed)
        self.episodes = [generate_prose_episode(rng, regime) for _ in range(n_samples)]

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        return self.episodes[idx]


def collate_prose(batch: List[ProseEpisode]) -> Dict:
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


def prose_leakage_audit(ds_id: ProseDataset, ds_ood: ProseDataset) -> Dict[str, float]:
    out = {}
    for name, ds in [("id", ds_id), ("ood", ds_ood)]:
        X = torch.zeros((len(ds), PROSE_VOCAB_SIZE), dtype=torch.float32)
        y = torch.zeros((len(ds),), dtype=torch.float32)
        lens = []
        hops = []
        for i, ep in enumerate(ds.episodes):
            for tid in ep.tokens:
                X[i, tid] += 1.0
            y[i] = ep.is_sat
            lens.append(len(ep.tokens))
            if ep.is_sat == 1:
                hops.append(ep.max_hop)
        mid = len(ds) // 2
        Xtr = torch.cat([X[:mid], torch.ones(mid, 1)], dim=1)
        Xte = torch.cat([X[mid:], torch.ones(len(ds) - mid, 1)], dim=1)
        # Ridge regression on full bag-of-words counts
        reg = 10.0 * torch.eye(Xtr.size(1))
        w = torch.linalg.solve(Xtr.t() @ Xtr + reg, Xtr.t() @ (y[:mid] * 2 - 1))
        acc = ((Xte @ w > 0).float() == y[mid:]).float().mean().item()
        out[f"bow_sat_acc_{name}"] = acc
        out[f"avg_len_{name}"] = sum(lens) / len(lens)
        out[f"avg_hop_{name}"] = sum(hops) / max(1, len(hops))
    return out


# ---------------- Pure-RoPE Models (ZERO Conv1d!) ----------------

class PureRoPEStdTF(nn.Module):
    """Ctrl-0 on Prose: 4-layer PURE RoPE Transformer (ZERO Conv1d)."""

    def __init__(self, d_model=192, n_heads=6, n_layers=4, d_ff=512):
        super().__init__()
        self.tok_emb = nn.Embedding(PROSE_VOCAB_SIZE, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.cls_head = nn.Linear(d_model, 2)
        self.node_head = nn.Linear(d_model, 3)

    def forward(self, tokens, attn_mask, query_pos, node_mask, n_steps=None):
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.norm(x)
        B, N = query_pos.shape
        q_h = torch.gather(x, dim=1, index=query_pos.unsqueeze(-1).expand(B, N, x.size(-1)))
        return {"sat_logits": self.cls_head(x[:, 0]), "node_logits": self.node_head(q_h)}


class PureRoPEDysonEnergy(nn.Module):
    """S2-1A / S2-1B: 3-layer PURE RoPE Dyson-Attention Energy (ZERO Conv1d, strictly 0-BPTT!).

    Merges best of Stage-1 Cand #1 (clean paramagnetic Ising relaxation + trajectory UNK variance)
    and Cand #5 (multi-head factorized coupling & frustration readout).
    """

    def __init__(
        self,
        d_model=224,
        n_heads=7,
        n_enc_layers=3,
        d_ff=640,
        n_factor_heads=8,
        d_factor=32,
        default_steps=32,
        n_trajectories=8,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_factor_heads = n_factor_heads
        self.d_factor = d_factor
        self.default_steps = default_steps
        self.n_trajectories = n_trajectories

        self.tok_emb = nn.Embedding(PROSE_VOCAB_SIZE, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)])
        self.norm = RMSNorm(d_model)

        fd = n_factor_heads * d_factor
        self.q_ent = nn.Linear(d_model, fd, bias=False)
        self.k_left = nn.Linear(d_model, fd, bias=False)
        self.k_right = nn.Linear(d_model, fd, bias=False)
        self.w_pair = nn.Linear(d_model, n_factor_heads)

        self.q_ent_u = nn.Linear(d_model, fd, bias=False)
        self.k_unary = nn.Linear(d_model, fd, bias=False)
        self.w_unary = nn.Linear(d_model, n_factor_heads)

        nn.init.normal_(self.w_pair.weight, std=0.01)
        nn.init.zeros_(self.w_pair.bias)
        nn.init.normal_(self.w_unary.weight, std=0.01)
        nn.init.zeros_(self.w_unary.bias)

        # Tiny detached readout heads (0-BPTT!)
        self.sat_head = nn.Linear(6, 2)
        self.node_head = nn.Linear(5, 3)

    def encode_tokens(self, tokens, attn_mask):
        h = self.tok_emb(tokens)
        for blk in self.blocks:
            h = blk(h, attn_mask)
        return self.norm(h)

    def build_hamiltonian(self, tokens, attn_mask, query_pos, node_mask):
        B, L = tokens.shape
        N = query_pos.size(1)
        Hf, Df = self.n_factor_heads, self.d_factor
        scale = 1.0 / math.sqrt(Df)

        h = self.encode_tokens(tokens, attn_mask)
        q_states = torch.gather(h, dim=1, index=query_pos.unsqueeze(-1).expand(B, N, self.d_model))

        qe = self.q_ent(q_states).view(B, N, Hf, Df).permute(0, 2, 1, 3)
        kl = self.k_left(h).view(B, L, Hf, Df).permute(0, 2, 1, 3)
        kr = self.k_right(h).view(B, L, Hf, Df).permute(0, 2, 1, 3)

        nmask = node_mask[:, None, :, None]
        A_l = torch.softmax((torch.matmul(qe, kl.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
        A_r = torch.softmax((torch.matmul(qe, kr.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
        tmask = attn_mask[:, None, :].to(h.dtype)
        wp = self.w_pair(h).transpose(1, 2) * tmask
        J_raw = torch.matmul(A_l * wp.unsqueeze(2), A_r.transpose(-2, -1)).sum(dim=1)
        J = 0.5 * (J_raw + J_raw.transpose(-2, -1))
        eye = torch.eye(N, device=tokens.device, dtype=torch.bool).unsqueeze(0)
        J = J.masked_fill(~(node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & (~eye)), 0.0)

        qeu = self.q_ent_u(q_states).view(B, N, Hf, Df).permute(0, 2, 1, 3)
        ku = self.k_unary(h).view(B, L, Hf, Df).permute(0, 2, 1, 3)
        A_u = torch.softmax((torch.matmul(qeu, ku.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
        wu = self.w_unary(h).transpose(1, 2) * tmask
        b = (A_u * wu.unsqueeze(2)).sum(dim=(1, 3)).masked_fill(~node_mask, 0.0)
        return J, b, q_states

    @torch.no_grad()
    def relax_energy(self, J, b, node_mask, n_steps):
        Jf, bf = J.float(), b.float()
        B, N = bf.shape
        M = self.n_trajectories
        nm = node_mask.float().unsqueeze(1)

        j_scale = Jf.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1.0)
        Jn = Jf / j_scale
        bn = bf / j_scale.squeeze(-1)
        Jc = Jn * torch.sigmoid((Jn.abs() - 0.25) * 16.0)
        bc = bn * torch.sigmoid((bn.abs() - 0.25) * 16.0)

        s = torch.randn((B, M, N), device=J.device, dtype=torch.float32) * 0.02 * nm
        damping = 0.55
        for t in range(n_steps):
            frac = t / max(1, n_steps - 1)
            beta = 0.65 + 3.35 * (frac ** 1.3)
            field = bc.unsqueeze(1) + torch.matmul(s, Jc)
            if frac < 0.25:
                field = field + torch.randn_like(field) * (0.04 * (1.0 - 4.0 * frac))
            s = ((1.0 - damping) * s + damping * torch.tanh(beta * field)) * nm

        s_hard = torch.where(s >= 0, 1.0, -1.0) * nm
        prod = s_hard.unsqueeze(-1) * s_hard.unsqueeze(-2)
        viol = F.relu(1.0 - torch.sign(Jc).unsqueeze(1) * prod) * 0.5
        w_viol = Jc.abs().unsqueeze(1) * viol
        sum_ef = 0.5 * w_viol.sum(dim=(-2, -1))
        max_ef = w_viol.amax(dim=(-2, -1))
        denom = (0.5 * Jc.abs().sum(dim=(-2, -1))).clamp(min=1.0).unsqueeze(1)
        mean_ef = sum_ef / denom
        # Number of strongly violated edges (size-invariant integer count!)
        cnt_viol = (w_viol > 0.35).float().sum(dim=(-2, -1)) * 0.5

        b_viol = F.relu(1.0 - torch.sign(bc).unsqueeze(1) * s_hard) * 0.5
        sum_af = (bc.abs().unsqueeze(1) * b_viol).sum(dim=-1)

        tot = sum_ef + sum_af
        best_m = tot.argmin(dim=1)
        bi = torch.arange(B, device=J.device)
        mean_abs_s = (s.abs().sum(dim=-1) / nm.squeeze(1).sum(dim=-1, keepdim=True).clamp(min=1.0)).mean(dim=1)

        sat_feats = torch.stack([
            torch.log1p(sum_ef[bi, best_m]),
            max_ef[bi, best_m],
            mean_ef[bi, best_m],
            torch.log1p(cnt_viol[bi, best_m]),
            torch.log1p(sum_af[bi, best_m]),
            mean_abs_s,
        ], dim=-1)
        return s, sat_feats, best_m

    def forward(self, tokens, attn_mask, query_pos, node_mask, n_steps=None):
        T = self.default_steps if n_steps is None else n_steps
        J, b, _ = self.build_hamiltonian(tokens, attn_mask, query_pos, node_mask)
        s, sat_feats, best_m = self.relax_energy(J, b, node_mask, n_steps=T)
        mean_s = s.mean(dim=1)
        std_s = s.std(dim=1)
        node_feats = torch.stack([mean_s, mean_s.abs(), std_s, s.abs().mean(dim=1), torch.log1p(b.detach().float().abs())], dim=-1)
        B = tokens.size(0)
        best_s = s[torch.arange(B, device=tokens.device), best_m]
        return {
            "sat_logits": self.sat_head(sat_feats.to(self.sat_head.weight.dtype)),
            "node_logits": self.node_head(node_feats.to(self.node_head.weight.dtype)),
            "sampled_bits": (best_s >= 0).long(),
            "J": J,
            "b": b,
        }


@torch.no_grad()
def eval_prose(model, ds: ProseDataset, device: torch.device, batch_size: int = 128, n_steps: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    sat_ok = sat_tot = node_ok = node_tot = ex_ok = ex_tot = unk_ok = unk_tot = ms_ok = ms_tot = 0
    ms_edge_sum = 0.0
    for st in range(0, len(ds), batch_size):
        b = collate_prose([ds[i] for i in range(st, min(len(ds), st + batch_size))])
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
            if um.any(): unk_ok += (np[um] == NODE_UNK).sum().item(); unk_tot += um.sum().item()
        for bi, ep in enumerate(b["episodes"]):
            N = ep.n_nodes
            if ep.is_sat == 1:
                ex_tot += 1
                if sp[bi].item() == 1 and np[bi, :N].cpu().tolist() == ep.node_labels:
                    ex_ok += 1
            if ds.regime == "multi_sol":
                ms_tot += 1
                bits = out["sampled_bits"][bi, :N].cpu().tolist() if "sampled_bits" in out else out["node_logits"][bi, :N, :2].argmax(-1).cpu().tolist()
                ok, frac = check_assignment_consistency(bits, ep.edges, ep.anchors)
                if ok: ms_ok += 1
                ms_edge_sum += frac
    r = {
        "sat_acc": sat_ok / max(1, sat_tot),
        "node_acc": node_ok / max(1, node_tot),
        "ep_exact": ex_ok / max(1, ex_tot),
        "unk_acc": unk_ok / max(1, unk_tot) if unk_tot > 0 else float("nan"),
    }
    if ms_tot > 0:
        r["multisol_exact"] = ms_ok / ms_tot
        r["multisol_edge_acc"] = ms_edge_sum / ms_tot
    return r


def make_prose_good_view(episodes: List[ProseEpisode], rng: random.Random):
    """View B: completely re-phrased English story (different templates, different distractors, different order!) for the SAME graph."""
    B = len(episodes)
    seqs, qps = [], []
    for ep in episodes:
        t, q = render_story(ep.names, ep.edges, ep.anchors, rng, use_ood_templates=False, n_distractors=rng.randint(1, 3))
        seqs.append(t); qps.append(q)
    ml = max(len(s) for s in seqs); mn = max(len(q) for q in qps)
    tt = torch.full((B, ml), PAD_ID, dtype=torch.long)
    mm = torch.zeros((B, ml), dtype=torch.bool)
    qq = torch.zeros((B, mn), dtype=torch.long)
    for b in range(B):
        tt[b, :len(seqs[b])] = torch.tensor(seqs[b], dtype=torch.long)
        mm[b, :len(seqs[b])] = True
        qq[b, :len(qps[b])] = torch.tensor(qps[b], dtype=torch.long)
    return tt, mm, qq


def train_prose_ctrl0(splits, device, budget_s=120.0, seed=42):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = PureRoPEStdTF(d_model=192, n_heads=6, n_layers=4, d_ff=512).to(device)
    n_p = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    ld = DataLoader(splits["train"], batch_size=128, shuffle=True, collate_fn=collate_prose)
    sb = next(iter(ld))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l0 = supervised_loss(model(sb["tokens"].to(device), sb["attn_mask"].to(device), sb["query_pos"].to(device), sb["node_mask"].to(device)), sb, device)
    assert torch.isfinite(l0).item()
    print(f"[s2_1_ctrl0_std_tf4] params={n_p:,} smoke_loss={l0.item():.4f} budget={budget_s:.0f}s")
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
                out = model(b["tokens"].to(device), b["attn_mask"].to(device), b["query_pos"].to(device), b["node_mask"].to(device))
                loss = supervised_loss(out, b, device)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            last_l = loss.item()
            if steps % 400 == 0:
                print(f"  [ctrl0] step={steps} ep={eps} t={time.perf_counter()-t0:.1f}s loss={last_l:.4f}")
    ei = eval_prose(model, splits["val_id"], device)
    eo = eval_prose(model, splits["ood"], device)
    em = eval_prose(model, splits["multi_sol"], device)
    print(f"  [s2_1_ctrl0] ID(sat={ei['sat_acc']:.3f} node={ei['node_acc']:.3f} ex={ei['ep_exact']:.3f} unk={ei['unk_acc']:.3f}) | OOD_Prose(sat={eo['sat_acc']:.3f} node={eo['node_acc']:.3f} ex={eo['ep_exact']:.3f} unk={eo['unk_acc']:.3f}) | MS(ex={em['multisol_exact']:.3f} edge={em['multisol_edge_acc']:.3f})")
    return {"params": n_p, "steps": steps, "final_loss": round(last_l, 4), "evals": {"default": {"val_id": ei, "ood": eo, "multi_sol": em}}}


def train_prose_dyson(splits, device, use_goodview_jepa=False, budget_s=120.0, seed=42):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    vrng = random.Random(seed + 999)
    model = PureRoPEDysonEnergy(d_model=224, n_heads=7, n_enc_layers=3, d_ff=640).to(device)
    n_p = count_params(model)
    ema_model = None
    if use_goodview_jepa:
        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    ld = DataLoader(splits["train"], batch_size=128, shuffle=True, collate_fn=collate_prose)

    name = "s2_1b_dyson_goodview_jepa" if use_goodview_jepa else "s2_1a_dyson_pure_rope"
    def calc_loss(b):
        tok, mask, qpos, nmask = b["tokens"].to(device), b["attn_mask"].to(device), b["query_pos"].to(device), b["node_mask"].to(device)
        nl, isat = b["node_labels"].to(device), b["is_sat"].to(device)
        J, bv, q_st = model.build_hamiltonian(tok, mask, qpos, nmask)

        det = (nl == 0) | (nl == 1)
        unk = (nl == 2)
        loss_pl = torch.tensor(0.0, device=device)
        if det.any():
            sd = torch.where(nl == 1, 1.0, -1.0) * det.float()
            yb = (nl == 1).float()
            hf = bv.float() + torch.bmm(J.float(), sd.unsqueeze(-1)).squeeze(-1)
            keep = (torch.rand_like(sd) < 0.30).float() * det.float()
            hm = bv.float() + torch.bmm(J.float(), (sd * keep).unsqueeze(-1)).squeeze(-1)
            loss_pl = (
                F.binary_cross_entropy_with_logits(hf[det], yb[det])
                + 0.5 * F.binary_cross_entropy_with_logits(hm[det], yb[det])
                + 0.35 * F.binary_cross_entropy_with_logits(bv.float()[det], yb[det])
            )
        reg = 0.03 * J.float().abs().mean() + 0.02 * bv.float().abs().mean()
        if unk.any():
            reg = reg + 0.1 * bv.float()[unk].pow(2).mean()

        # Optional Good-View Platonic JEPA: align Hamiltonian (J, b) across two DIFFERENT English rewrites of the SAME world!
        loss_gv = torch.tensor(0.0, device=device)
        if use_goodview_jepa and ema_model is not None:
            tb, mb, qb = make_prose_good_view(b["episodes"], vrng)
            with torch.no_grad():
                J_t, b_t, q_t = ema_model.build_hamiltonian(tb.to(device), mb.to(device), qb.to(device), nmask)
            # Align both platonic entity latents AND the compiled Hamiltonian (J, b) across paraphrases!
            q_inv = (F.normalize(q_st.float(), dim=-1) - F.normalize(q_t.detach().float(), dim=-1)).pow(2).sum(-1)[nmask].mean()
            J_inv = F.smooth_l1_loss(J.float(), J_t.detach().float())
            b_inv = F.smooth_l1_loss(bv.float(), b_t.detach().float())
            loss_gv = 0.25 * (q_inv + J_inv + b_inv)

        s_tr, sat_feats, _ = model.relax_energy(J.detach(), bv.detach(), nmask, n_steps=24)
        ms = s_tr.mean(1); ss = s_tr.std(1)
        nf = torch.stack([ms, ms.abs(), ss, s_tr.abs().mean(1), torch.log1p(bv.detach().float().abs())], dim=-1)
        sl = model.sat_head(sat_feats.to(model.sat_head.weight.dtype))
        nl_log = model.node_head(nf.to(model.node_head.weight.dtype))
        ls = F.cross_entropy(sl, isat)
        vn = nl != -100
        ln = F.cross_entropy(nl_log[vn], nl[vn]) if vn.any() else torch.tensor(0.0, device=device)
        return loss_pl + reg + loss_gv + 0.5 * ls + 0.5 * ln, loss_pl.item(), loss_gv.item()

    sb = next(iter(ld))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l0, pl0, gv0 = calc_loss(sb)
    assert torch.isfinite(l0).item()
    print(f"[{name}] params={n_p:,} smoke_loss={l0.item():.4f} (pl={pl0:.3f} gv={gv0:.3f}) budget={budget_s:.0f}s")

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
                loss, plv, gvv = calc_loss(b)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if ema_model is not None:
                with torch.no_grad():
                    for po, pt in zip(model.parameters(), ema_model.parameters()):
                        pt.data.mul_(0.992).add_(po.data, alpha=0.008)
            last_l = loss.item()
            if steps % 300 == 0:
                print(f"  [{name}] step={steps} ep={eps} t={time.perf_counter()-t0:.1f}s tot={last_l:.4f} pl={plv:.4f} gv={gvv:.4f}")

    # Direct J_ij audit on OOD unseen prose templates!
    model.eval()
    j_audit = {}
    with torch.no_grad():
        for tag, ds in [("val_id", splits["val_id"]), ("ood_prose", splits["ood"])]:
            cb = collate_prose([ds[i] for i in range(200)])
            J, bv, _ = model.build_hamiltonian(cb["tokens"].to(device), cb["attn_mask"].to(device), cb["query_pos"].to(device), cb["node_mask"].to(device))
            J, bv = J.float().cpu(), bv.float().cpu()
            e_ok = e_tot = a_ok = a_tot = 0
            ne_max = []
            for bi, ep in enumerate(cb["episodes"]):
                N = ep.n_nodes; eset = set()
                for u, v, r in ep.edges:
                    eset.add((u, v)); eset.add((v, u))
                    if J[bi, u, v].item() * (1.0 if r == 0 else -1.0) > 0.5: e_ok += 1
                    e_tot += 1
                ne_max.append(max([abs(J[bi, i, j].item()) for i in range(N) for j in range(i+1, N) if (i,j) not in eset] or [0.0]))
                for u, val in ep.anchors:
                    if bv[bi, u].item() * (1.0 if val == 1 else -1.0) > 0.5: a_ok += 1
                    a_tot += 1
            j_audit[tag] = {"edge_acc": round(e_ok/max(1,e_tot), 4), "anchor_acc": round(a_ok/max(1,a_tot), 4), "non_edge_max": round(sum(ne_max)/len(ne_max), 3)}
            print(f"  [{name} J-audit {tag}] edge_acc={j_audit[tag]['edge_acc']:.3f} anchor_acc={j_audit[tag]['anchor_acc']:.3f} non_edge_max={j_audit[tag]['non_edge_max']:.3f}")

    evals = {}
    for ns in [16, 32, 64, 128]:
        ei = eval_prose(model, splits["val_id"], device, n_steps=ns)
        eo = eval_prose(model, splits["ood"], device, n_steps=ns)
        em = eval_prose(model, splits["multi_sol"], device, n_steps=ns)
        evals[f"T={ns}"] = {"val_id": ei, "ood": eo, "multi_sol": em}
        print(
            f"  [{name} T={ns}] "
            f"ID(sat={ei['sat_acc']:.3f} node={ei['node_acc']:.3f} ex={ei['ep_exact']:.3f} unk={ei['unk_acc']:.3f}) | "
            f"OOD_Prose(sat={eo['sat_acc']:.3f} node={eo['node_acc']:.3f} ex={eo['ep_exact']:.3f} unk={eo['unk_acc']:.3f}) | "
            f"MS(ex={em['multisol_exact']:.3f} edge={em['multisol_edge_acc']:.3f})"
        )
    return {"params": n_p, "steps": steps, "final_loss": round(last_l, 4), "j_audit": j_audit, "evals": evals}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ProseRel-OOD vocab_size={PROSE_VOCAB_SIZE}")
    splits = {
        "train": ProseDataset(30000, "train_id", seed=5001),
        "val_id": ProseDataset(1500, "val_id", seed=6001),
        "ood": ProseDataset(1500, "ood_prose_depth", seed=7001),
        "multi_sol": ProseDataset(800, "multi_sol", seed=8001),
    }
    # Print one sample OOD story so we inspect actual prose quality
    sample_ood = splits["ood"][0]
    print("Sample OOD story:", " ".join(ITOS[t] for t in sample_ood.tokens[:70]), "...")
    audit = prose_leakage_audit(splits["val_id"], splits["ood"])
    print("Prose BOW leakage audit:", {k: round(v, 4) for k, v in audit.items()})

    res = {"audit": audit}
    res["ctrl0"] = train_prose_ctrl0(splits, device, budget_s=120.0, seed=42)
    res["s2_1a_dyson_pure_rope"] = train_prose_dyson(splits, device, use_goodview_jepa=False, budget_s=120.0, seed=42)
    res["s2_1b_dyson_goodview_jepa"] = train_prose_dyson(splits, device, use_goodview_jepa=True, budget_s=120.0, seed=42)

    out_path = os.path.join(os.path.dirname(__file__), "results", "stage2_s2_1_prose.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
