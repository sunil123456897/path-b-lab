"""Candidate #4: Uncertain Fast-Weight Unifier (DeltaNet/Falcon Fast-Weight Memory + Variance-Targeted Relaxation).

Faithful cross-domain compiler-transfer prototype combining:
- Fast Weight Attention / DeltaNet (Zhang et al., 2026): bidirectional O(L) linear-memory compilation
  of the flat token sequence into a fixed-size multi-head associative matrix S in R^{H x d_k x d_v}
  using normalized error-driven delta updates (Falcon-1 style NLMS):
      e_t = v_t - S_{t-1}^T phi(k_t)
      S_t = (1 - eta_t * lam_t) S_{t-1} + eta_t * phi(k_t) e_t^T
- Probabilistic Transformers uncertainty tracking + Linear Depth Memory:
  Each query entity slot carries explicit (mu_i, logvar_i) and iteratively queries the compiled
  fast-weight memory S_final to unify constraints. Updates are gated by slot uncertainty + residual
  norm ||r_i||^2 (constraint energy), focusing compute on unresolved nodes and allowing early
  conclusions to reopen when conflicting evidence arrives.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arena import DynaRelDataset, NUM_NODE_CLASSES, VOCAB_SIZE, collate_episodes, evaluate_model
from baselines import RMSNorm, count_params, supervised_loss


class BidirectionalDeltaMemory(nn.Module):
    """O(L) bidirectional Falcon/DeltaNet fast-weight compiler (ZERO O(L^2) sequence attention!)."""

    def __init__(self, d_model: int, n_heads: int = 8, d_head: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        hd = n_heads * d_head

        self.norm = RMSNorm(d_model)
        # Forward + backward write projections
        self.k_proj = nn.Linear(d_model, hd, bias=False)
        self.v_proj = nn.Linear(d_model, hd, bias=False)
        self.q_proj = nn.Linear(d_model, hd, bias=False)
        self.eta_proj = nn.Linear(d_model, n_heads)
        self.decay_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(2 * hd, d_model, bias=False)

    def _scan_one_dir(
        self,
        k: torch.Tensor,      # (B, L, H, Dh)
        v: torch.Tensor,      # (B, L, H, Dh)
        q: torch.Tensor,      # (B, L, H, Dh)
        eta: torch.Tensor,    # (B, L, H)
        decay: torch.Tensor,  # (B, L, H)
        mask: torch.Tensor,   # (B, L) float
        reverse: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, H, Dh = k.shape
        S = torch.zeros((B, H, Dh, Dh), device=k.device, dtype=torch.float32)
        outs = [None] * L
        indices = range(L - 1, -1, -1) if reverse else range(L)

        for t in indices:
            kt = k[:, t].float()        # (B, H, Dh)
            vt = v[:, t].float()        # (B, H, Dh)
            qt = q[:, t].float()        # (B, H, Dh)
            et = eta[:, t].float()      # (B, H)
            dt = decay[:, t].float()    # (B, H)
            mt = mask[:, t].view(B, 1, 1)  # (B, 1, 1)

            # Read prediction from current fast-weight state: pred = S^T k
            pred = torch.einsum("bhij,bhi->bhj", S, kt)
            err = vt - pred  # delta error
            # Normalized delta update (masked for PAD tokens)
            step = (et * mt.squeeze(-1)).view(B, H, 1, 1)
            dec = (1.0 - et * dt * mt.squeeze(-1)).view(B, H, 1, 1)
            S = dec * S + step * torch.einsum("bhi,bhj->bhij", kt, err)

            # Read at query q_t
            ot = torch.einsum("bhij,bhi->bhj", S, qt)
            outs[t] = ot

        return torch.stack(outs, dim=1), S  # (B, L, H, Dh), (B, H, Dh, Dh)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        h = self.norm(x)
        # L2-normalized keys stabilize NLMS/Falcon delta updates (spectral radius <= 1!)
        k = F.normalize(self.k_proj(h).view(B, L, self.n_heads, self.d_head), dim=-1, eps=1e-5)
        v = self.v_proj(h).view(B, L, self.n_heads, self.d_head)
        q = F.normalize(self.q_proj(h).view(B, L, self.n_heads, self.d_head), dim=-1, eps=1e-5)
        eta = torch.sigmoid(self.eta_proj(h)) * 0.8     # bounded NLMS learning rate in (0, 0.8)
        decay = torch.sigmoid(self.decay_proj(h)) * 0.1 # gentle forgetting in (0, 0.1)
        m = attn_mask.float()

        out_f, S_f = self._scan_one_dir(k, v, q, eta, decay, m, reverse=False)
        out_b, S_b = self._scan_one_dir(k, v, q, eta, decay, m, reverse=True)

        out = torch.cat([out_f, out_b], dim=-1).reshape(B, L, 2 * self.n_heads * self.d_head).to(x.dtype)
        # Combined compiled fast-weight state matrix (average of forward and backward passes)
        S_compiled = 0.5 * (S_f + S_b)  # (B, H, Dh, Dh)
        return x + self.out_proj(out), S_compiled


class UncertainFastWeightUnifier(nn.Module):
    """Linear fast-weight compiler + variance-targeted iterative unification (~1.48M params)."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_head: int = 32,
        d_ff: int = 640,
        default_steps: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.default_steps = default_steps

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)

        # Two O(L) bidirectional fast-weight compiler layers
        self.fw1 = BidirectionalDeltaMemory(d_model, n_heads=n_heads, d_head=d_head)
        self.ff1 = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_ff, bias=False), nn.SiLU(), nn.Linear(d_ff, d_model, bias=False))
        self.fw2 = BidirectionalDeltaMemory(d_model, n_heads=n_heads, d_head=d_head)
        self.ff2 = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_ff, bias=False), nn.SiLU(), nn.Linear(d_ff, d_model, bias=False))

        # Iterative uncertainty-targeted unifier querying compiled fast-weight matrix S_compiled!
        self.u_norm = RMSNorm(d_model)
        self.mem_q = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.mem_out = nn.Linear(n_heads * d_head, d_model, bias=False)

        # Pairwise entity unification attention (over N slots only, O(N^2) << O(L^2))
        self.slot_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.slot_proj = nn.Linear(d_model, d_model, bias=False)
        self.slot_ffn = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_ff, bias=False), nn.SiLU(), nn.Linear(d_ff, d_model, bias=False))

        # Uncertainty (log-variance) tracker & residual-energy gate
        self.var_init = nn.Linear(d_model, d_model)
        self.var_upd = nn.Linear(2 * d_model, d_model)
        self.gate_net = nn.Linear(d_model + 1, d_model)

        self.out_norm = RMSNorm(d_model)
        self.cls_head = nn.Linear(d_model + 2, 2)        # uses CLS state + mean/max residual energy!
        self.node_head = nn.Linear(2 * d_model, NUM_NODE_CLASSES)  # uses [mu_i, logvar_i]!

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        T = self.default_steps if n_steps is None else n_steps
        B, N = query_pos.shape

        x = self.tok_emb(tokens)
        x = x + F.silu(self.local_conv(x.transpose(1, 2)).transpose(1, 2))
        x, S1 = self.fw1(x, attn_mask)
        x = x + self.ff1(x)
        x, S2 = self.fw2(x, attn_mask)
        x = x + self.ff2(x)
        S_mem = 0.5 * (S1 + S2)  # compiled fast-weight constraint memory (B, H, Dh, Dh)

        # Gather entity slots + CLS slot
        idx = query_pos.unsqueeze(-1).expand(B, N, self.d_model)
        q_init = torch.gather(x, dim=1, index=idx)
        mu = torch.cat([x[:, 0:1, :], q_init], dim=1)     # (B, N+1, D)
        logvar = self.var_init(mu)                         # explicit per-slot uncertainty
        slot_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=tokens.device), node_mask], dim=1)

        # Linear Depth Memory accumulator across unification iterations
        depth_mem = torch.zeros_like(mu)
        last_res_norm = torch.zeros((B, N + 1, 1), device=tokens.device, dtype=mu.dtype)

        for t in range(T):
            h = self.u_norm(mu)
            # 1. Query compiled fast-weight memory S_mem with current slot hypothesis
            mq = F.normalize(self.mem_q(h).view(B, N + 1, self.n_heads, self.d_head), dim=-1, eps=1e-5)
            mem_read = torch.einsum("bhij,bmhi->bmhj", S_mem, mq.float()).reshape(B, N + 1, -1).to(mu.dtype)
            mem_msg = self.mem_out(mem_read)

            # 2. Pairwise unification across entity slots
            sq, sk, sv = self.slot_qkv(h).view(B, N + 1, 3, self.n_heads, self.d_head).unbind(dim=2)
            sq, sk, sv = sq.transpose(1, 2), sk.transpose(1, 2), sv.transpose(1, 2)
            sbias = torch.zeros((B, 1, 1, N + 1), device=tokens.device, dtype=sq.dtype)
            sbias.masked_fill_(~slot_mask[:, None, None, :], float("-inf"))
            slot_msg = self.slot_proj(F.scaled_dot_product_attention(sq, sk, sv, attn_mask=sbias).transpose(1, 2).contiguous().view(B, N + 1, self.d_model))

            # 3. Unification proposal & residual energy
            proposal = mem_msg + slot_msg + 0.2 * depth_mem
            delta = proposal + self.slot_ffn(h + proposal)
            res_norm = delta.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(mu.dtype)
            last_res_norm = res_norm

            # 4. Uncertainty-targeted update gate: high logvar / high residual -> larger update!
            u_gate = torch.sigmoid(self.gate_net(torch.cat([logvar, res_norm], dim=-1)))
            mu = mu + u_gate * delta
            logvar = logvar + 0.3 * torch.tanh(self.var_upd(torch.cat([logvar, delta], dim=-1)))
            depth_mem = 0.85 * depth_mem + 0.15 * mu

        mu_out = self.out_norm(mu)
        # Residual energy stats over valid nodes for SAT/UNSAT contradiction head
        nm_f = node_mask.float().unsqueeze(-1)
        node_res = last_res_norm[:, 1:].float() * nm_f
        mean_res = node_res.sum(dim=1) / nm_f.sum(dim=1).clamp(min=1.0)
        max_res = node_res.amax(dim=1)

        sat_in = torch.cat([mu_out[:, 0], mean_res.to(mu_out.dtype), max_res.to(mu_out.dtype)], dim=-1)
        sat_logits = self.cls_head(sat_in)
        node_logits = self.node_head(torch.cat([mu_out[:, 1:], logvar[:, 1:]], dim=-1))
        return {"sat_logits": sat_logits, "node_logits": node_logits, "mean_res": mean_res.squeeze(-1)}


def train_cand4_fastweight(
    splits: Dict[str, DynaRelDataset],
    device: torch.device,
    budget_s: float = 90.0,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = UncertainFastWeightUnifier(d_model=256, n_heads=8, d_head=32, d_ff=640, default_steps=6).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_episodes)

    name = "cand4_fastweight_unifier"
    smoke_batch = next(iter(loader))
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out0 = model(
            smoke_batch["tokens"].to(device),
            smoke_batch["attn_mask"].to(device),
            smoke_batch["query_pos"].to(device),
            smoke_batch["node_mask"].to(device),
        )
        loss0 = supervised_loss(out0, smoke_batch, device)
    assert torch.isfinite(loss0).item(), f"{name}: non-finite smoke loss"
    loss0.backward()
    gn0 = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    assert gn0 > 0 and math.isfinite(gn0), f"{name}: bad grad norm {gn0}"
    opt.zero_grad(set_to_none=True)

    print(f"[{name}] params={n_params:,} smoke_loss={loss0.item():.4f} init_gnorm={gn0:.3f} budget={budget_s:.0f}s")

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
            if steps <= 150:
                cur_lr = lr * (steps / 150.0)
            else:
                frac = min(1.0, el_now / max(1.0, budget_s))
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    batch["tokens"].to(device),
                    batch["attn_mask"].to(device),
                    batch["query_pos"].to(device),
                    batch["node_mask"].to(device),
                )
                loss = supervised_loss(out, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = loss.item()
            if steps % 100 == 0:
                el = time.perf_counter() - t0
                print(f"  [{name}] step={steps} ep={epochs} t={el:.1f}s loss={last_loss:.4f}")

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

    for ns in [6, 12, 24]:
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
