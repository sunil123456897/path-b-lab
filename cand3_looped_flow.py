"""Candidate #3: Fixed-Point Looped Flow (Flow Reasoning Models + Thinking with Looped Flows).

Faithful combination of:
- Flow Reasoning Models (Helbling et al., 2026): linear probability path x_t = (1-t)*eps + t*x_1,
  clean-endpoint denoiser D_theta(x_t, carry | c), velocity v = (D_theta - x_t)/(1-t),
  and Fixed-Point Forcing (FPF) forming detached rollout carries from the model's own inference dynamics.
- Thinking with Looped Flows (Suleymanzade et al., 2026): stateful denoiser carrying recurrent latent
  state z_t alongside x_t with shared noise across progressively decreasing noise levels (1-step local
  denoising gradients -> zero long BPTT!).

Matched Conv1d(k=5) + RoPE context encoder, matched ~1.5M params, identical 90s wall-clock budget.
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
from baselines import RMSNorm, TransformerBlock, count_params


class CrossAttnDenoiserBlock(nn.Module):
    """Node-level denoiser block: cross-attends into encoded token context H_c + self-attends across query nodes."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Self-attention over query nodes (with CLS at index 0)
        self.n1 = RMSNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.sa_proj = nn.Linear(d_model, d_model, bias=False)

        # Cross-attention from query nodes into encoded flat token sequence H_c
        self.n2 = RMSNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model, bias=False)
        self.ca_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.ca_proj = nn.Linear(d_model, d_model, bias=False)

        # FFN
        self.n3 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        z: torch.Tensor,         # (B, N+1, D)  [slot 0 = SAT/CLS, slots 1..N = query entities]
        slot_mask: torch.Tensor, # (B, N+1) bool
        h_ctx: torch.Tensor,     # (B, L, D)
        ctx_mask: torch.Tensor,  # (B, L) bool
    ) -> torch.Tensor:
        B, M, D = z.shape
        L = h_ctx.size(1)

        # 1. Self-attention among slots
        h = self.n1(z)
        q, k, v = self.sa_qkv(h).view(B, M, 3, self.n_heads, self.d_head).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        sbias = torch.zeros((B, 1, 1, M), device=z.device, dtype=q.dtype)
        sbias.masked_fill_(~slot_mask[:, None, None, :], float("-inf"))
        out_sa = F.scaled_dot_product_attention(q, k, v, attn_mask=sbias)
        z = z + self.sa_proj(out_sa.transpose(1, 2).contiguous().view(B, M, D))

        # 2. Cross-attention into encoded token sequence H_c
        h2 = self.n2(z)
        cq = self.ca_q(h2).view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        ck, cv = self.ca_kv(h_ctx).view(B, L, 2, self.n_heads, self.d_head).unbind(dim=2)
        ck, cv = ck.transpose(1, 2), cv.transpose(1, 2)
        cbias = torch.zeros((B, 1, 1, L), device=z.device, dtype=cq.dtype)
        cbias.masked_fill_(~ctx_mask[:, None, None, :], float("-inf"))
        out_ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=cbias)
        z = z + self.ca_proj(out_ca.transpose(1, 2).contiguous().view(B, M, D))

        # 3. FFN
        h3 = self.n3(z)
        z = z + self.w2(F.silu(self.w1(h3)))
        return z


class FixedPointLoopedFlow(nn.Module):
    """Stateful Discrete-Simplex Flow Reasoner with Fixed-Point Forcing (~1.55M params)."""

    def __init__(
        self,
        d_model: int = 224,
        n_heads: int = 7,
        d_ff: int = 640,
        n_enc_layers: int = 2,
        n_den_layers: int = 2,
        default_steps: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.default_steps = default_steps

        # Context encoder (same Conv1d(k=5) + RoPE backbone as baselines!)
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.enc_blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)])
        self.enc_norm = RMSNorm(d_model)

        # Flow state projection: each slot carries (x_t in R^3, carry s in R^3, time embedding)
        self.x_proj = nn.Linear(6, d_model)
        self.t_mlp = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.z_gate = nn.Linear(2 * d_model, d_model)

        self.den_blocks = nn.ModuleList([CrossAttnDenoiserBlock(d_model, n_heads, d_ff) for _ in range(n_den_layers)])
        self.den_norm = RMSNorm(d_model)

        self.sat_head = nn.Linear(d_model, 2)
        self.node_head = nn.Linear(d_model, NUM_NODE_CLASSES)

    def encode_context(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N = query_pos.shape
        h = self.tok_emb(tokens)
        h = h + F.silu(self.local_conv(h.transpose(1, 2)).transpose(1, 2))
        for blk in self.enc_blocks:
            h = blk(h, attn_mask)
        h = self.enc_norm(h)

        # Slot embeddings: [CLS_state, query_entity_0, ..., query_entity_{N-1}]
        idx = query_pos.unsqueeze(-1).expand(B, N, self.d_model)
        q_ctx = torch.gather(h, dim=1, index=idx)  # (B, N, D)
        slot_ctx = torch.cat([h[:, 0:1, :], q_ctx], dim=1)  # (B, N+1, D)
        return h, slot_ctx

    def denoise_step(
        self,
        x_t: torch.Tensor,       # (B, N+1, 3) continuous flow state (slot 0 uses first 2 dims)
        carry: torch.Tensor,     # (B, N+1, 3) previous clean probability prediction
        z_prev: torch.Tensor,    # (B, N+1, D) recurrent latent thought state
        t_val: torch.Tensor,     # (B, 1, 1) in [0, 1]
        h_ctx: torch.Tensor,     # (B, L, D)
        slot_ctx: torch.Tensor,  # (B, N+1, D)
        attn_mask: torch.Tensor,
        slot_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t_emb = self.t_mlp(t_val)  # (B, 1, D)
        inp = slot_ctx + self.x_proj(torch.cat([x_t, carry], dim=-1)) + t_emb
        # Gated recurrent state fusion (Thinking with Looped Flows)
        z = z_prev + torch.tanh(self.z_gate(torch.cat([z_prev, inp], dim=-1)))
        for blk in self.den_blocks:
            z = blk(z, slot_mask, h_ctx, attn_mask)
        z_out = self.den_norm(z)

        sat_logits = self.sat_head(z_out[:, 0])          # (B, 2)
        node_logits = self.node_head(z_out[:, 1:])       # (B, N, 3)

        # Build clean probability endpoint tensor (B, N+1, 3)
        sat_prob = F.softmax(sat_logits.float(), dim=-1)
        sat_pad = F.pad(sat_prob, (0, 1))                # (B, 3)
        node_prob = F.softmax(node_logits.float(), dim=-1)
        clean_pred = torch.cat([sat_pad.unsqueeze(1), node_prob], dim=1)
        return sat_logits, node_logits, clean_pred, z_out

    @torch.no_grad()
    def sample_ode(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: int,
    ) -> Dict[str, torch.Tensor]:
        B, N = query_pos.shape
        device = tokens.device
        h_ctx, slot_ctx = self.encode_context(tokens, attn_mask, query_pos)
        slot_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=device), node_mask], dim=1)

        # Start from Gaussian noise x_0 ~ N(0, I) (enables multi-solution symmetry breaking!)
        x = torch.randn((B, N + 1, 3), device=device, dtype=torch.float32)
        carry = torch.zeros_like(x)
        z = torch.zeros_like(slot_ctx)
        dt = 1.0 / max(1, n_steps)

        sat_logits = None
        node_logits = None
        for k in range(n_steps):
            t_scalar = k * dt
            t_val = torch.full((B, 1, 1), t_scalar, device=device, dtype=slot_ctx.dtype)
            sat_logits, node_logits, clean_pred, z = self.denoise_step(
                x.to(slot_ctx.dtype), carry.to(slot_ctx.dtype), z, t_val, h_ctx, slot_ctx, attn_mask, slot_mask
            )
            # Euler velocity update: v = (D_theta - x_t) / (1 - t)
            denom = max(1e-2, 1.0 - t_scalar)
            v = (clean_pred - x) / denom
            x = x + dt * v
            carry = clean_pred

        sampled_bits = node_logits[:, :, :2].argmax(dim=-1)
        return {
            "sat_logits": sat_logits,
            "node_logits": node_logits,
            "sampled_bits": sampled_bits,
        }

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        T = self.default_steps if n_steps is None else n_steps
        return self.sample_ode(tokens, attn_mask, query_pos, node_mask, n_steps=T)


def looped_fpf_loss(
    model: FixedPointLoopedFlow,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    fpf_rollout_steps: int = 4,
) -> torch.Tensor:
    """Fixed-Point Forcing + Shared-Noise Looped Flow loss (only 1 grad step through denoiser!)."""
    tokens = batch["tokens"].to(device)
    attn_mask = batch["attn_mask"].to(device)
    query_pos = batch["query_pos"].to(device)
    node_mask = batch["node_mask"].to(device)
    node_labels = batch["node_labels"].to(device)
    is_sat = batch["is_sat"].to(device)

    B, N = query_pos.shape
    slot_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=device), node_mask], dim=1)

    # Encode context once (gradients flow cleanly into context encoder!)
    h_ctx, slot_ctx = model.encode_context(tokens, attn_mask, query_pos)

    # Build clean target x_1 for interpolant (on UNSAT nodes, mask target to uniform 1/3)
    sat_oh = F.one_hot(is_sat, num_classes=2).float()
    sat_oh_pad = F.pad(sat_oh, (0, 1))  # (B, 3)
    safe_nl = node_labels.clamp(min=0)
    node_oh = F.one_hot(safe_nl, num_classes=3).float()
    valid_n = (node_labels != -100)
    node_oh = torch.where(valid_n.unsqueeze(-1), node_oh, torch.full_like(node_oh, 1.0 / 3.0))
    x1 = torch.cat([sat_oh_pad.unsqueeze(1), node_oh], dim=1)  # (B, N+1, 3)

    # Sample shared noise eps and target evaluation time t_target in [0, 0.95]
    eps = torch.randn_like(x1)
    t_target = torch.rand((B, 1, 1), device=device) * 0.95

    # Phase A (no_grad FPF rollout!): advance (x, carry, z) from t=0 -> t_target in K detached ODE steps
    with torch.no_grad():
        h_det = h_ctx.detach()
        sc_det = slot_ctx.detach()
        x_roll = eps.clone()
        carry = torch.zeros_like(x1)
        z = torch.zeros_like(sc_det)

        # On 25% of batch items, skip rollout (t_start=0) so first step learns from zero state
        do_roll = (torch.rand((B, 1, 1), device=device) < 0.75)
        K = fpf_rollout_steps
        for k in range(K):
            t_k = t_target * (k / float(K))
            _, _, clean_p, z_next = model.denoise_step(
                x_roll.to(sc_det.dtype), carry.to(sc_det.dtype), z, t_k.to(sc_det.dtype),
                h_det, sc_det, attn_mask, slot_mask
            )
            dt_k = t_target / float(K)
            denom = (1.0 - t_k).clamp(min=0.05)
            x_next = x_roll + dt_k * (clean_p - x_roll) / denom
            # Mix rollout state with shared-noise interpolant (Looped Flows temporal association!)
            t_k_next = t_target * ((k + 1) / float(K))
            x_interp_next = (1.0 - t_k_next) * eps + t_k_next * x1
            # 50% pure FPF trajectory, 50% shared-noise interpolant with carried recurrent state z
            use_fpf = (torch.rand((B, 1, 1), device=device) < 0.5)
            x_roll = torch.where(do_roll, torch.where(use_fpf, x_next, x_interp_next), x_roll)
            carry = torch.where(do_roll, clean_p, carry)
            z = torch.where(do_roll, z_next, z)

        # For items that skipped rollout, use clean linear interpolant at t_target
        x_in = torch.where(do_roll, x_roll, (1.0 - t_target) * eps + t_target * x1)

    # Phase B (1 single grad-enabled denoiser step — local denoising + FPF attraction!)
    sat_logits, node_logits, _, _ = model.denoise_step(
        x_in.to(slot_ctx.dtype),
        carry.to(slot_ctx.dtype),
        z.detach(),
        t_target.to(slot_ctx.dtype),
        h_ctx,
        slot_ctx,
        attn_mask,
        slot_mask,
    )

    loss_sat = F.cross_entropy(sat_logits, is_sat)
    loss_node = F.cross_entropy(node_logits[valid_n], node_labels[valid_n]) if valid_n.any() else torch.tensor(0.0, device=device)
    return loss_sat + loss_node


def train_cand3_flow(
    splits: Dict[str, DynaRelDataset],
    device: torch.device,
    budget_s: float = 90.0,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = FixedPointLoopedFlow(
        d_model=224,
        n_heads=7,
        d_ff=640,
        n_enc_layers=2,
        n_den_layers=2,
        default_steps=16,
    ).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_episodes)

    name = "cand3_looped_flow"
    smoke_batch = next(iter(loader))
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss0 = looped_fpf_loss(model, smoke_batch, device, fpf_rollout_steps=3)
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
                loss = looped_fpf_loss(model, batch, device, fpf_rollout_steps=3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = loss.item()
            if steps % 200 == 0:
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

    for ns in [8, 16, 32]:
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
