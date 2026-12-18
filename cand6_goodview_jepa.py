"""Candidate #6: Platonic Good-View Text-JEPA + Iterative Latent Predictor (Balestriero & LeCun, 2026).

Faithful test of the Platonic Representation Theorem on Stage-1 DynaRel-Seq:
- Generates TWO independent "good views" (View A, View B) of the exact same underlying world graph:
  clauses shuffled into independent orders + flipped edge directions (A SAME B <-> B SAME A) ->
  completely different token strings describing the identical underlying world state!
- Online context encoder f_theta reads View A; EMA target encoder f_bar reads View B.
- JEPA latent predictor aligns each entity's and world's latent representation across View A -> View B
  with VICReg variance/covariance anti-collapse regularization (Platonic world representation).
- An iterative latent thought loop (T steps over entity slots) refines the JEPA latent state before
  reading out SAT/UNSAT and node labels (identical supervised labels as all baselines).
"""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arena import (
    CLS_ID,
    DIFF_ID,
    IS_0_ID,
    IS_1_ID,
    PAD_ID,
    QUERY_ID,
    SAME_ID,
    SEP_ID,
    DynaRelDataset,
    Episode,
    NUM_NODE_CLASSES,
    VOCAB_SIZE,
    collate_episodes,
    evaluate_model,
)
from baselines import RMSNorm, TransformerBlock, count_params, supervised_loss


def make_good_view_tokens(episodes: List[Episode], rng: random.Random) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create View B: independent shuffled clause order + swapped edge endpoints for the SAME world graph."""
    B = len(episodes)
    view_seqs: List[List[int]] = []
    view_qpos: List[List[int]] = []
    for ep in episodes:
        eids = ep.entity_ids  # already aligned to query slot index 0..N-1!
        clauses: List[List[int]] = []
        for u, val in ep.anchors:
            clauses.append([eids[u], IS_0_ID if val == 0 else IS_1_ID])
        for u, v, rel in ep.edges:
            if rng.random() < 0.5:
                u, v = v, u
            clauses.append([eids[u], SAME_ID if rel == 0 else DIFF_ID, eids[v]])
        rng.shuffle(clauses)
        toks = [CLS_ID]
        for cl in clauses:
            toks.extend(cl)
            toks.append(SEP_ID)
        toks.append(QUERY_ID)
        qpos = []
        for eid in eids:
            qpos.append(len(toks))
            toks.append(eid)
        view_seqs.append(toks)
        view_qpos.append(qpos)

    max_l = max(len(s) for s in view_seqs)
    max_n = max(len(q) for q in view_qpos)
    tok_t = torch.full((B, max_l), PAD_ID, dtype=torch.long)
    mask_t = torch.zeros((B, max_l), dtype=torch.bool)
    qp_t = torch.zeros((B, max_n), dtype=torch.long)
    for b in range(B):
        L = len(view_seqs[b])
        N = len(view_qpos[b])
        tok_t[b, :L] = torch.tensor(view_seqs[b], dtype=torch.long)
        mask_t[b, :L] = True
        qp_t[b, :N] = torch.tensor(view_qpos[b], dtype=torch.long)
    return tok_t, mask_t, qp_t


class ContextEncoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int = 2):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)

    def forward(self, tokens: torch.Tensor, attn_mask: torch.Tensor, query_pos: torch.Tensor) -> torch.Tensor:
        B, N = query_pos.shape
        x = self.tok_emb(tokens)
        x = x + F.silu(self.local_conv(x.transpose(1, 2)).transpose(1, 2))
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.norm(x)
        idx = query_pos.unsqueeze(-1).expand(B, N, self.d_model)
        q_h = torch.gather(x, dim=1, index=idx)
        return torch.cat([x[:, 0:1, :], q_h], dim=1)  # (B, N+1, D)


class GoodViewJEPAReasoner(nn.Module):
    """Good-View Text-JEPA Encoder + EMA Target + Iterative Latent Predictor (~1.50M trainable params)."""

    def __init__(
        self,
        d_model: int = 224,
        n_heads: int = 7,
        d_ff: int = 640,
        default_steps: int = 6,
    ):
        super().__init__()
        self.d_model = d_model
        self.default_steps = default_steps

        self.encoder = ContextEncoder(d_model, n_heads, d_ff, n_layers=2)
        # Non-trainable EMA target encoder (excluded from trainable parameter count)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # JEPA predictor mapping View A slots -> View B target latent slots
        self.jepa_pred = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Linear(d_ff, d_model),
        )

        # Iterative latent reasoning block over entity+world slots (weight-tied loop!)
        self.in_gate = nn.Linear(d_model, d_model, bias=False)
        self.reason_blk1 = TransformerBlock(d_model, n_heads, d_ff)
        self.reason_blk2 = TransformerBlock(d_model, n_heads, d_ff)
        self.out_norm = RMSNorm(d_model)
        self.cls_head = nn.Linear(d_model, 2)
        self.node_head = nn.Linear(d_model, NUM_NODE_CLASSES)

    @torch.no_grad()
    def update_ema(self, decay: float = 0.992) -> None:
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    def reason_latents(self, slots: torch.Tensor, node_mask: torch.Tensor, n_steps: int) -> torch.Tensor:
        B = slots.size(0)
        slot_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=slots.device), node_mask], dim=1)
        u_inj = self.in_gate(slots)
        z = slots
        for step in range(n_steps):
            if step > 0:
                z = z + u_inj
            z = self.reason_blk1(z, slot_mask)
            z = self.reason_blk2(z, slot_mask)
        return self.out_norm(z)

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        T = self.default_steps if n_steps is None else n_steps
        slots = self.encoder(tokens, attn_mask, query_pos)
        z = self.reason_latents(slots, node_mask, n_steps=T)
        sat_logits = self.cls_head(z[:, 0])
        node_logits = self.node_head(z[:, 1:])
        return {"sat_logits": sat_logits, "node_logits": node_logits, "slots": slots}


def vicreg_jepa_loss(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Good-view JEPA invariance + variance + covariance anti-collapse loss."""
    p = pred[valid_mask].float()
    t = target[valid_mask].detach().float()
    if p.size(0) < 4:
        return torch.tensor(0.0, device=pred.device)

    # Invariance: cosine + smooth L1 / MSE on normalized platonic latents
    p_n = F.normalize(p, dim=-1)
    t_n = F.normalize(t, dim=-1)
    inv_loss = (p_n - t_n).pow(2).sum(dim=-1).mean()

    # Variance anti-collapse on online predictions
    std_p = torch.sqrt(p.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std_p).mean()

    # Covariance decorrelation
    p_c = p - p.mean(dim=0, keepdim=True)
    cov = (p_c.t() @ p_c) / max(1, p.size(0) - 1)
    diag = torch.diagonal(cov)
    cov_loss = (cov.pow(2).sum() - diag.pow(2).sum()) / p.size(-1)
    return inv_loss + 0.5 * var_loss + 0.04 * cov_loss


def train_cand6_jepa(
    splits: Dict[str, DynaRelDataset],
    device: torch.device,
    budget_s: float = 90.0,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    view_rng = random.Random(seed + 777)

    model = GoodViewJEPAReasoner(d_model=224, n_heads=7, d_ff=640, default_steps=6).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_episodes)

    name = "cand6_goodview_jepa"
    def step_loss(batch):
        tokens_a = batch["tokens"].to(device)
        mask_a = batch["attn_mask"].to(device)
        qpos_a = batch["query_pos"].to(device)
        node_mask = batch["node_mask"].to(device)
        slot_mask = torch.cat([torch.ones((tokens_a.size(0), 1), dtype=torch.bool, device=device), node_mask], dim=1)

        tokens_b, mask_b, qpos_b = make_good_view_tokens(batch["episodes"], view_rng)
        tokens_b, mask_b, qpos_b = tokens_b.to(device), mask_b.to(device), qpos_b.to(device)

        out = model(tokens_a, mask_a, qpos_a, node_mask)
        loss_sup = supervised_loss(out, batch, device)

        # Good-View Platonic JEPA alignment: predict View B EMA world latents from View A!
        with torch.no_grad():
            tgt_b = model.target_encoder(tokens_b, mask_b, qpos_b)
        pred_b = model.jepa_pred(out["slots"])
        loss_jepa = vicreg_jepa_loss(pred_b, tgt_b, slot_mask)
        return loss_sup + 0.5 * loss_jepa, loss_sup.item(), loss_jepa.item()

    smoke_batch = next(iter(loader))
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss0, s0, j0 = step_loss(smoke_batch)
    assert torch.isfinite(loss0).item(), f"{name}: non-finite smoke loss"
    loss0.backward()
    gn0 = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    assert gn0 > 0 and math.isfinite(gn0), f"{name}: bad grad norm {gn0}"
    opt.zero_grad(set_to_none=True)

    print(f"[{name}] params={n_params:,} smoke_loss={loss0.item():.4f} (sup={s0:.3f} jepa={j0:.3f}) gnorm={gn0:.3f} budget={budget_s:.0f}s")

    t0 = time.perf_counter()
    steps = 0
    epochs = 0
    last_loss = loss0.item()
    model.train()

    while time.perf_counter() - t0 < budget_s:
        epochs += 1
        for batch in loader:
            if time.perf_counter() - t0 >= budget_s:
                break
            steps += 1
            el_now = time.perf_counter() - t0
            cur_lr = lr * (steps / 150.0) if steps <= 150 else lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el_now / max(1.0, budget_s)))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, sl, jl = step_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_ema(0.992)
            last_loss = loss.item()
            if steps % 200 == 0:
                print(f"  [{name}] step={steps} ep={epochs} t={time.perf_counter()-t0:.1f}s tot={last_loss:.4f} sup={sl:.3f} jepa={jl:.3f}")

    train_time = time.perf_counter() - t0
    results = {
        "name": name,
        "params": n_params,
        "train_steps": steps,
        "train_epochs": epochs,
        "train_time_s": round(train_time, 2),
        "final_loss": round(last_loss, 4),
        "evals": {},
    }
    for ns in [6, 12, 18]:
        tag = f"T={ns}"
        ev_id = evaluate_model(model, splits["val_id"], device, n_steps=ns)
        ev_ood = evaluate_model(model, splits["ood_depth"], device, n_steps=ns)
        ev_ms = evaluate_model(model, splits["multi_sol"], device, n_steps=ns)
        results["evals"][tag] = {"val_id": ev_id, "ood_depth": ev_ood, "multi_sol": ev_ms}
        print(
            f"  [{name} {tag}] "
            f"ID(sat={ev_id['sat_acc']:.3f} node={ev_id['node_acc']:.3f} ex={ev_id['ep_exact']:.3f} unk={ev_id['unk_acc']:.3f}) | "
            f"OOD(sat={ev_ood['sat_acc']:.3f} node={ev_ood['node_acc']:.3f} ex={ev_ood['ep_exact']:.3f} unk={ev_ood['unk_acc']:.3f}) | "
            f"MS(ex={ev_ms['multisol_exact']:.3f} edge={ev_ms['multisol_edge_acc']:.3f})"
        )
    return results
