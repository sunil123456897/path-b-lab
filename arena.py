"""Stage-1 Kill-Arena: DynaRel-Seq (Dynamic Token-Sequence Cyclic Constraint Reasoning).

Tests two essential ingredients simultaneously on a flat, shuffled token sequence:
1. Dynamic context binding (randomized entity IDs E00..E63, shuffled clauses, variable graph topology).
2. Global multi-step / cyclic reasoning (long chains, even/odd cycles, OOD depth/size shifts,
   unanchored UNKNOWN components, SAT/UNSAT contradiction detection with matched token marginals,
   and Multi-Solution symmetry breaking on unanchored satisfiable graphs).

No fixed grid, no positional shortcuts, 100% exact symbolic oracle.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

# Vocabulary layout
PAD_ID = 0
CLS_ID = 1
SEP_ID = 2
QUERY_ID = 3
IS_0_ID = 4
IS_1_ID = 5
SAME_ID = 6
DIFF_ID = 7
ENT_OFFSET = 8
NUM_ENT_VOCAB = 24
VOCAB_SIZE = ENT_OFFSET + NUM_ENT_VOCAB  # 32

# Node labels: 0 -> val 0, 1 -> val 1, 2 -> UNKNOWN (unanchored component)
NODE_ZERO = 0
NODE_ONE = 1
NODE_UNK = 2
NUM_NODE_CLASSES = 3


@dataclass
class Episode:
    tokens: List[int]
    query_positions: List[int]  # positions of query entity tokens in `tokens`
    entity_ids: List[int]       # entity token IDs (ENT_OFFSET + k), length N
    node_labels: List[int]      # length N, values in {0, 1, 2 (UNK)} for SAT; valid coloring or -100 if UNSAT
    valid_coloring: List[int]   # length N, values in {0, 1}: a valid full coloring (for SAT / multi-sol), -1 for UNSAT
    is_sat: int                 # 1 = SAT, 0 = UNSAT
    edges: List[Tuple[int, int, int]]   # (u, v, rel) where rel=0 (SAME), rel=1 (DIFF), indices in 0..N-1
    anchors: List[Tuple[int, int]]      # (u, val) where val in {0, 1}
    max_hop: int
    n_nodes: int


def solve_signed_graph(
    n: int,
    edges: List[Tuple[int, int, int]],
    anchors: List[Tuple[int, int]],
) -> Tuple[int, List[int], List[int], int]:
    """Exact symbolic solver via BFS over signed graph.

    Returns:
        is_sat: 1 if satisfiable, 0 if contradiction (odd cycle or anchor clash)
        node_labels: per-node in {0, 1, 2=UNK} if SAT else [NODE_UNK]*n
        valid_coloring: one consistent 0/1 coloring for all nodes if SAT else [-1]*n
        max_hop: maximum BFS distance from anchors among determined nodes
    """
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, rel in edges:
        adj[u].append((v, rel))
        adj[v].append((u, rel))

    # 1. Propagate from anchors to find determined values & anchor contradictions
    det = [-1] * n
    dist = [-1] * n
    q: deque[int] = deque()
    for u, val in anchors:
        if det[u] != -1 and det[u] != val:
            return 0, [NODE_UNK] * n, [-1] * n, 0
        if det[u] == -1:
            det[u] = val
            dist[u] = 0
            q.append(u)

    while q:
        u = q.popleft()
        for v, rel in adj[u]:
            expect = det[u] ^ rel
            if det[v] == -1:
                det[v] = expect
                dist[v] = dist[u] + 1
                q.append(v)
            elif det[v] != expect:
                return 0, [NODE_UNK] * n, [-1] * n, 0

    max_hop = max((d for d in dist if d >= 0), default=0)

    # 2. Check unanchored components for odd cycles (can still be UNSAT!) and build a valid coloring
    col = list(det)
    for start in range(n):
        if col[start] != -1:
            continue
        col[start] = 0
        q2: deque[int] = deque([start])
        while q2:
            u = q2.popleft()
            for v, rel in adj[u]:
                expect = col[u] ^ rel
                if col[v] == -1:
                    col[v] = expect
                    q2.append(v)
                elif col[v] != expect:
                    return 0, [NODE_UNK] * n, [-1] * n, 0

    node_labels = [det[i] if det[i] != -1 else NODE_UNK for i in range(n)]
    return 1, node_labels, col, max_hop


def check_assignment_consistency(
    pred_bits: List[int],
    edges: List[Tuple[int, int, int]],
    anchors: List[Tuple[int, int]],
) -> Tuple[bool, float]:
    """Verify if a 0/1 assignment satisfies all edges and anchors.

    Returns (all_satisfied, fraction_constraints_satisfied).
    """
    total = len(edges) + len(anchors)
    if total == 0:
        return True, 1.0
    ok = 0
    for u, val in anchors:
        if pred_bits[u] == val:
            ok += 1
    for u, v, rel in edges:
        if (pred_bits[u] ^ pred_bits[v]) == rel:
            ok += 1
    return ok == total, ok / total


def _make_component_edges(
    nodes: List[int],
    rng: random.Random,
    target_cycle_len: Optional[int] = None,
    extra_edges: int = 1,
) -> List[Tuple[int, int]]:
    """Build a connected graph over `nodes` with controlled path/cycle depth."""
    k = len(nodes)
    if k <= 1:
        return []
    edges_set = set()
    # Start with a backbone chain (guarantees depth ~ k-1 if anchored at one end!)
    for i in range(k - 1):
        a, b = nodes[i], nodes[i + 1]
        edges_set.add((min(a, b), max(a, b)))

    # Optionally close a cycle of controlled length (key for deep odd cycles!)
    if target_cycle_len is not None and k >= target_cycle_len >= 3:
        a, b = nodes[0], nodes[target_cycle_len - 1]
        edges_set.add((min(a, b), max(a, b)))
    elif k >= 3:
        # Close outer cycle or chord
        a, b = nodes[0], nodes[k - 1]
        edges_set.add((min(a, b), max(a, b)))

    # Add a few extra short/medium chords without collapsing diameter too much
    attempts = 0
    added = 0
    while added < extra_edges and attempts < 20 and k >= 4:
        attempts += 1
        i = rng.randrange(0, k - 2)
        # Keep chords short (step 2 or 3) so chain depth stays deep on OOD!
        step = rng.choice([2, 3])
        j = min(k - 1, i + step)
        a, b = nodes[i], nodes[j]
        pair = (min(a, b), max(a, b))
        if pair not in edges_set:
            edges_set.add(pair)
            added += 1

    return list(edges_set)


def generate_episode(
    rng: random.Random,
    regime: str = "id",
) -> Episode:
    """Generate one leak-free episode under the requested regime.

    Regimes:
      - 'id':        N in [6, 10], 1-2 components (50% has unanchored comp), 50% SAT / 50% UNSAT
                     with matched edge count & SAME/DIFF marginal balance.
      - 'ood_depth': N in [14, 20], deep chains/cycles (hop distance 7..14), 50% has unanchored comp,
                     50% SAT / 50% UNSAT (contradiction on deep cycle of length 7..13).
      - 'multi_sol': N in [10, 16], 100% SAT, 0 anchors (2^k symmetric valid colorings).
    """
    if regime == "train_id":
        n = rng.randint(3, 10)
        want_unsat = rng.random() < 0.50
        has_unk_comp = (n >= 6) and (rng.random() < 0.42)
        extra_chords = rng.randint(0, 1)
    elif regime == "id":
        n = rng.randint(6, 10)
        want_unsat = rng.random() < 0.50
        has_unk_comp = rng.random() < 0.42
        extra_chords = rng.randint(0, 1)
    elif regime == "ood_depth":
        n = rng.randint(14, 20)
        want_unsat = rng.random() < 0.50
        has_unk_comp = rng.random() < 0.42
        extra_chords = 0  # pure deep rings/chains preserve long hop depth!
    elif regime == "multi_sol":
        n = rng.randint(10, 16)
        want_unsat = False
        has_unk_comp = False
        extra_chords = rng.randint(1, 3)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Partition nodes into 1 or 2 components
    perm = list(range(n))
    rng.shuffle(perm)
    if has_unk_comp and n >= 6:
        split = rng.randint(max(3, n // 2), n - 3)
        comps = [perm[:split], perm[split:]]
    elif regime == "multi_sol" and rng.random() < 0.4 and n >= 10:
        split = rng.randint(4, n - 4)
        comps = [perm[:split], perm[split:]]
    else:
        comps = [perm]

    # Build topology
    raw_edges: List[Tuple[int, int]] = []
    main_cycle_edge: Optional[Tuple[int, int]] = None
    for idx_c, comp in enumerate(comps):
        if regime == "ood_depth" and idx_c == 0:
            # Ensure a deep cycle (length 7..len(comp))
            cyc_len = len(comp)
            c_edges = _make_component_edges(comp, rng, target_cycle_len=cyc_len, extra_edges=extra_chords)
            main_cycle_edge = (min(comp[0], comp[cyc_len - 1]), max(comp[0], comp[cyc_len - 1]))
        else:
            cyc_len = len(comp) if len(comp) >= 3 else None
            c_edges = _make_component_edges(comp, rng, target_cycle_len=cyc_len, extra_edges=extra_chords)
            if idx_c == 0 and len(comp) >= 3:
                main_cycle_edge = (min(comp[0], comp[-1]), max(comp[0], comp[-1]))
        raw_edges.extend(c_edges)

    # Sample true underlying coloring s* so SAME/DIFF marginals are 50/50
    s_true = [rng.randint(0, 1) for _ in range(n)]
    edges: List[Tuple[int, int, int]] = []
    for u, v in raw_edges:
        rel = s_true[u] ^ s_true[v]
        edges.append((u, v, rel))

    # Anchors
    anchors: List[Tuple[int, int]] = []
    if regime != "multi_sol":
        # Anchor one end of component 0 (maximizes hop depth along the chain!)
        anchor_node = comps[0][0]
        anchors.append((anchor_node, s_true[anchor_node]))
        if regime == "train_id" and len(comps[0]) >= 4 and rng.random() < 0.35:
            mid_node = comps[0][len(comps[0]) // 2]
            anchors.append((mid_node, s_true[mid_node]))

    # If UNSAT requested, flip exactly ONE cycle edge (preserves exact degree/size distribution
    # and because s_true is uniform random, flips SAME->DIFF or DIFF->SAME with 50/50 probability!)
    if want_unsat and len(edges) > 0:
        flip_idx = None
        if main_cycle_edge is not None:
            for idx_e, (u, v, rel) in enumerate(edges):
                if (min(u, v), max(u, v)) == main_cycle_edge:
                    flip_idx = idx_e
                    break
        if flip_idx is None:
            flip_idx = rng.randrange(len(edges))
        u, v, rel = edges[flip_idx]
        edges[flip_idx] = (u, v, 1 - rel)

    # Verify with exact symbolic solver
    is_sat, node_labels, valid_col, max_hop = solve_signed_graph(n, edges, anchors)

    # Guard: if random chords accidentally didn't create a cycle on the flipped edge, retry cleanly
    if want_unsat and is_sat == 1:
        # Force a direct cycle contradiction by flipping any edge whose endpoints stay connected
        for idx_e, (u, v, rel) in enumerate(edges):
            test_edges = list(edges)
            test_edges[idx_e] = (u, v, 1 - rel)
            sat2, nl2, vc2, mh2 = solve_signed_graph(n, test_edges, anchors)
            if sat2 == 0:
                edges = test_edges
                is_sat, node_labels, valid_col, max_hop = sat2, nl2, vc2, mh2
                break

    # Randomize entity names (NO positional identity!)
    ent_ids = [ENT_OFFSET + k for k in rng.sample(range(NUM_ENT_VOCAB), n)]

    # Build shuffled clauses
    clauses: List[List[int]] = []
    for u, val in anchors:
        clauses.append([ent_ids[u], IS_0_ID if val == 0 else IS_1_ID])
    for u, v, rel in edges:
        if rng.random() < 0.5:
            u, v = v, u
        clauses.append([ent_ids[u], SAME_ID if rel == 0 else DIFF_ID, ent_ids[v]])
    rng.shuffle(clauses)

    # Assemble flat token sequence
    tokens: List[int] = [CLS_ID]
    for cl in clauses:
        tokens.extend(cl)
        tokens.append(SEP_ID)
    tokens.append(QUERY_ID)

    # Randomize query entity order too so index in query carries zero graph-order hint!
    query_order = list(range(n))
    rng.shuffle(query_order)
    # Re-index edges, anchors, labels, entity_ids into query_order so index i == query slot i
    inv = [0] * n
    for new_i, old_i in enumerate(query_order):
        inv[old_i] = new_i

    re_ent_ids = [ent_ids[old_i] for old_i in query_order]
    re_node_labels = [node_labels[old_i] for old_i in query_order]
    re_valid_col = [valid_col[old_i] for old_i in query_order]
    re_edges = [(inv[u], inv[v], rel) for (u, v, rel) in edges]
    re_anchors = [(inv[u], val) for (u, val) in anchors]

    query_positions: List[int] = []
    for eid in re_ent_ids:
        query_positions.append(len(tokens))
        tokens.append(eid)

    return Episode(
        tokens=tokens,
        query_positions=query_positions,
        entity_ids=re_ent_ids,
        node_labels=re_node_labels,
        valid_coloring=re_valid_col,
        is_sat=is_sat,
        edges=re_edges,
        anchors=re_anchors,
        max_hop=max_hop,
        n_nodes=n,
    )


class DynaRelDataset(Dataset):
    def __init__(self, n_samples: int, regime: str, seed: int):
        self.regime = regime
        rng = random.Random(seed)
        self.episodes: List[Episode] = [generate_episode(rng, regime) for _ in range(n_samples)]

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> Episode:
        return self.episodes[idx]


def collate_episodes(batch: List[Episode]) -> Dict[str, torch.Tensor]:
    B = len(batch)
    max_seq = max(len(ep.tokens) for ep in batch)
    max_n = max(ep.n_nodes for ep in batch)

    tokens = torch.full((B, max_seq), PAD_ID, dtype=torch.long)
    attn_mask = torch.zeros((B, max_seq), dtype=torch.bool)  # True = valid token
    query_pos = torch.zeros((B, max_n), dtype=torch.long)
    node_mask = torch.zeros((B, max_n), dtype=torch.bool)
    node_labels = torch.full((B, max_n), -100, dtype=torch.long)
    valid_col = torch.full((B, max_n), -1, dtype=torch.long)
    is_sat = torch.zeros((B,), dtype=torch.long)
    max_hops = torch.zeros((B,), dtype=torch.long)

    for b, ep in enumerate(batch):
        L = len(ep.tokens)
        N = ep.n_nodes
        tokens[b, :L] = torch.tensor(ep.tokens, dtype=torch.long)
        attn_mask[b, :L] = True
        query_pos[b, :N] = torch.tensor(ep.query_positions, dtype=torch.long)
        node_mask[b, :N] = True
        if ep.is_sat == 1:
            node_labels[b, :N] = torch.tensor(ep.node_labels, dtype=torch.long)
            valid_col[b, :N] = torch.tensor(ep.valid_coloring, dtype=torch.long)
        is_sat[b] = ep.is_sat
        max_hops[b] = ep.max_hop

    return {
        "tokens": tokens,
        "attn_mask": attn_mask,
        "query_pos": query_pos,
        "node_mask": node_mask,
        "node_labels": node_labels,
        "valid_col": valid_col,
        "is_sat": is_sat,
        "max_hops": max_hops,
        "episodes": batch,
    }


def run_leakage_audit(n_samples: int = 2000, seed: int = 12345) -> Dict[str, float]:
    """Verify that trivial bag-of-tokens features give ~50% chance on SAT vs UNSAT."""
    ds_id = DynaRelDataset(n_samples, "id", seed)
    ds_ood = DynaRelDataset(n_samples, "ood_depth", seed + 1)

    def _bag_probe(ds: DynaRelDataset) -> Tuple[float, float, float]:
        # Features: [seq_len, n_nodes, n_same, n_diff, n_is0, n_is1, diff_ratio]
        X_list, y_list = [], []
        hops = []
        for ep in ds.episodes:
            c_same = ep.tokens.count(SAME_ID)
            c_diff = ep.tokens.count(DIFF_ID)
            c_is0 = ep.tokens.count(IS_0_ID)
            c_is1 = ep.tokens.count(IS_1_ID)
            tot_e = max(1, c_same + c_diff)
            X_list.append([len(ep.tokens), ep.n_nodes, c_same, c_diff, c_is0, c_is1, c_diff / tot_e])
            y_list.append(ep.is_sat)
            if ep.is_sat == 1:
                hops.append(ep.max_hop)
        X = torch.tensor(X_list, dtype=torch.float32)
        y = torch.tensor(y_list, dtype=torch.float32)
        # Standardize and fit ridge linear classifier on first half, eval on second half
        mid = len(X) // 2
        mu = X[:mid].mean(0, keepdim=True)
        sd = X[:mid].std(0, keepdim=True).clamp(min=1e-6)
        Xtr = torch.cat([(X[:mid] - mu) / sd, torch.ones(mid, 1)], dim=1)
        Xte = torch.cat([(X[mid:] - mu) / sd, torch.ones(len(X) - mid, 1)], dim=1)
        ytr = y[:mid] * 2 - 1
        w = torch.linalg.lstsq(Xtr, ytr).solution
        pred = (Xte @ w > 0).float()
        acc = (pred == y[mid:]).float().mean().item()
        sat_rate = y.mean().item()
        avg_hop = sum(hops) / max(1, len(hops))
        return acc, sat_rate, avg_hop

    acc_id, sat_id, hop_id = _bag_probe(ds_id)
    acc_ood, sat_ood, hop_ood = _bag_probe(ds_ood)
    return {
        "bag_probe_sat_acc_id": acc_id,
        "sat_rate_id": sat_id,
        "avg_max_hop_id": hop_id,
        "bag_probe_sat_acc_ood": acc_ood,
        "sat_rate_ood": sat_ood,
        "avg_max_hop_ood": hop_ood,
    }


@torch.no_grad()
def evaluate_model(
    model,
    dataset: DynaRelDataset,
    device: torch.device,
    batch_size: int = 128,
    n_steps: Optional[int] = None,
) -> Dict[str, float]:
    """Unified evaluation across ID, OOD-Depth, and Multi-Solution regimes."""
    model.eval()
    sat_correct = 0
    sat_total = 0
    node_correct = 0
    node_total = 0
    ep_exact_correct = 0
    ep_sat_total = 0
    unk_correct = 0
    unk_total = 0
    multisol_exact = 0
    multisol_edge_acc_sum = 0.0
    multisol_total = 0

    for start in range(0, len(dataset), batch_size):
        batch = collate_episodes([dataset[i] for i in range(start, min(len(dataset), start + batch_size))])
        tokens = batch["tokens"].to(device)
        attn_mask = batch["attn_mask"].to(device)
        query_pos = batch["query_pos"].to(device)
        node_mask = batch["node_mask"].to(device)
        node_labels = batch["node_labels"].to(device)
        is_sat = batch["is_sat"].to(device)

        kwargs = {}
        if n_steps is not None:
            kwargs["n_steps"] = n_steps
        out = model(tokens, attn_mask, query_pos, node_mask, **kwargs)
        sat_logits = out["sat_logits"]     # (B, 2)
        node_logits = out["node_logits"]   # (B, N, 3)

        sat_pred = sat_logits.argmax(dim=-1)
        sat_correct += (sat_pred == is_sat).sum().item()
        sat_total += is_sat.numel()

        node_pred = node_logits.argmax(dim=-1)
        valid_n = node_labels != -100
        if valid_n.any():
            node_correct += (node_pred[valid_n] == node_labels[valid_n]).sum().item()
            node_total += valid_n.sum().item()
            unk_m = node_labels == NODE_UNK
            if unk_m.any():
                unk_correct += (node_pred[unk_m] == NODE_UNK).sum().item()
                unk_total += unk_m.sum().item()

        # Per-episode exact match (SAT episodes: both sat_pred==1 and ALL nodes exact)
        for b, ep in enumerate(batch["episodes"]):
            N = ep.n_nodes
            if ep.is_sat == 1:
                ep_sat_total += 1
                pred_slice = node_pred[b, :N].cpu().tolist()
                if sat_pred[b].item() == 1 and pred_slice == ep.node_labels:
                    ep_exact_correct += 1
            if dataset.regime == "multi_sol":
                multisol_total += 1
                if "sampled_bits" in out and out["sampled_bits"] is not None:
                    bits = out["sampled_bits"][b, :N].cpu().tolist()
                else:
                    bits = node_logits[b, :N, :2].argmax(dim=-1).cpu().tolist()
                ok, frac = check_assignment_consistency(bits, ep.edges, ep.anchors)
                if ok:
                    multisol_exact += 1
                multisol_edge_acc_sum += frac

    res = {
        "sat_acc": sat_correct / max(1, sat_total),
        "node_acc": node_correct / max(1, node_total),
        "ep_exact": ep_exact_correct / max(1, ep_sat_total),
        "unk_acc": unk_correct / max(1, unk_total) if unk_total > 0 else float("nan"),
    }
    if multisol_total > 0:
        res["multisol_exact"] = multisol_exact / multisol_total
        res["multisol_edge_acc"] = multisol_edge_acc_sum / multisol_total
    return res


if __name__ == "__main__":
    audit = run_leakage_audit()
    print("DynaRel-Seq leakage audit:")
    for k, v in audit.items():
        print(f"  {k}: {v:.4f}")
