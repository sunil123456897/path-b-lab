"""Candidate #2: Circular Predictive Coding (CPC) vs Ballistic Circular PC-ALM (ZERO Global Backprop).

Faithful single-axis ablation combining:
- Circular Predictive Coding (Salvatori & Forasassi, 2026): L=3 Transformer nodes in a closed loop
    x_hat_0 = g_2(x_2) + e(u),  x_hat_1 = g_0(x_0),  x_hat_2 = g_1(x_1)
  Effective depth comes from relaxing energy around the circle (DEQ fixed point).
- Augmented Lagrangian Predictive Coding (Seely & Gould / Sakana AI, 2026):
  Adds layer-local Lagrange multipliers lambda_i accumulating constraint residuals:
    L_rho = C_sup(x_read, y) + sum_i <lambda_i, x_i - x_hat_i> + (rho/2) sum_i ||x_i - x_hat_i||^2
    primal: x_i <- x_i - eta_x * dL_rho / dx_i   (strictly 1-hop local!)
    dual:   lambda_i <- lambda_i + alpha * rho * (x_i - x_hat_i)
    weight: dL_rho / dtheta_i with (x*, lambda*) detached (ZERO global backprop!)

Single ablation knob:
  - alpha == 0.0 -> standard Circular PC (diffusive nudged relaxation)
  - alpha >  0.0 -> Circular PC-ALM (ballistic Lagrange multiplier wave around the circle)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arena import DynaRelDataset, NUM_NODE_CLASSES, VOCAB_SIZE, collate_episodes, evaluate_model
from baselines import RMSNorm, TransformerBlock, _extract_heads, count_params, supervised_loss


class ContractiveLoopMap(nn.Module):
    """One edge g_i(x) in the circular PC graph (bounded/contractive residual map)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, scale: float = 0.5):
        super().__init__()
        self.block = TransformerBlock(d_model, n_heads, d_ff)
        self.norm_out = RMSNorm(d_model)
        self.scale = scale

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # Contractive bounded mapping keeps the closed loop stable without divergence
        return self.scale * torch.tanh(self.norm_out(self.block(x, attn_mask)))


class CircularPCTransformer(nn.Module):
    """3-node Circular Predictive Coding Transformer (~1.42M params)."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        d_ff: int = 512,
        n_nodes: int = 3,
        free_sweeps: int = 6,
        max_len: int = 256,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.free_sweeps = free_sweeps
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.emb_norm = RMSNorm(d_model)

        # Edge i predicts node (i+1) % L from node i
        # Edge L-1 predicts node 0 (+ input injection e(u))
        self.maps = nn.ModuleList([ContractiveLoopMap(d_model, n_heads, d_ff, scale=0.6) for _ in range(n_nodes)])
        self.out_norm = RMSNorm(d_model)
        self.cls_head = nn.Linear(d_model, 2)
        self.node_head = nn.Linear(d_model, NUM_NODE_CLASSES)

    def embed_input(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        x = x + F.silu(self.local_conv(x.transpose(1, 2)).transpose(1, 2))
        return self.emb_norm(x)

    def predict_node(
        self,
        i: int,
        x_prev: torch.Tensor,
        u_emb: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        pred = self.maps[(i - 1) % self.n_nodes](x_prev, attn_mask)
        if i == 0:
            pred = pred + u_emb
        return pred

    def readout(self, xs: List[torch.Tensor], query_pos: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Dual readout (Section 3 of Circular PC): average of node 0 and node L-1
        x_read = self.out_norm(0.5 * (xs[0] + xs[-1]))
        return _extract_heads(x_read, query_pos, self.cls_head, self.node_head)

    @torch.no_grad()
    def free_phase(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        n_sweeps: Optional[int] = None,
        damping: float = 0.7,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, float]:
        """Relax loop energy E_free -> 0 (Theorem 1 fixed-point sweep)."""
        K = self.free_sweeps if n_sweeps is None else n_sweeps
        u_emb = self.embed_input(tokens)
        # Initialize around the circle via 1 warm-start sweep
        xs: List[torch.Tensor] = [u_emb.clone()]
        for i in range(1, self.n_nodes):
            xs.append(self.maps[i - 1](xs[i - 1], attn_mask))

        # Gauss-Seidel circular sweeps until fixed point (effective depth = K * n_nodes)
        last_res = 0.0
        for _ in range(K):
            res_sq = 0.0
            for i in range(self.n_nodes):
                x_hat = self.predict_node(i, xs[(i - 1) % self.n_nodes], u_emb, attn_mask)
                diff = x_hat - xs[i]
                res_sq += diff.pow(2).mean().item()
                xs[i] = xs[i] + damping * diff
            last_res = math.sqrt(res_sq / self.n_nodes)
        return xs, u_emb, last_res

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        xs, _, _ = self.free_phase(tokens, attn_mask, n_sweeps=n_steps)
        return self.readout(xs, query_pos)


def circular_pc_or_alm_step(
    model: CircularPCTransformer,
    opt: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    mode: str = "pc_alm",   # "pc" or "pc_alm"
    free_sweeps: int = 6,
    nudge_steps: int = 8,
    eta_x: float = 0.25,
    rho: float = 1.0,
    alpha: float = 0.5,     # 0.0 -> plain Circular PC; >0 -> PC-ALM dual ascent
    beta: float = 0.5,      # nudge weight for plain PC (for PC-ALM, C_sup has weight 1.0)
) -> Dict[str, float]:
    """One strictly layer-local training step (ZERO global Backprop through the loop!)."""
    tokens = batch["tokens"].to(device)
    attn_mask = batch["attn_mask"].to(device)
    query_pos = batch["query_pos"].to(device)
    L = model.n_nodes
    valid_tok = attn_mask.unsqueeze(-1).float()
    denom_tok = valid_tok.sum().clamp(min=1.0)

    # Phase 1: Free relaxation to fixed point x* (no_grad)
    xs_free, u_emb_free, free_res = model.free_phase(tokens, attn_mask, n_sweeps=free_sweeps)

    # Freeze parameters during activation/multiplier inference so autograd only computes dL/dx_i locally
    for p in model.parameters():
        p.requires_grad_(False)

    xs = [x.detach().float().clone().requires_grad_(True) for x in xs_free]
    u_det = u_emb_free.detach().float()
    lams = [torch.zeros_like(x) for x in xs]  # Lagrange multipliers (stay 0 if mode == "pc")

    sup_weight = beta if mode == "pc" else 1.0
    eff_rho = 1.0 if mode == "pc" else rho
    eff_alpha = 0.0 if mode == "pc" else alpha

    # Phase 2: Local primal-dual credit propagation around the circle (NO cross-step graph!)
    sup_loss_val = 0.0
    max_lam_norm = 0.0
    for _ in range(nudge_steps):
        # Compute local prediction residuals r_i = x_i - g_{i-1}(x_{i-1}) [ - u if i==0 ]
        # Each edge g_{i-1} only connects x_{i-1} -> x_i (strictly 1-hop local Jacobian!)
        out = model.readout(xs, query_pos)
        c_sup = supervised_loss(out, batch, device)
        sup_loss_val = c_sup.item()

        # Total local energy / Augmented Lagrangian (sum over layer-local terms)
        energy = sup_weight * c_sup
        residuals: List[torch.Tensor] = []
        for i in range(L):
            x_hat = model.predict_node(i, xs[(i - 1) % L], u_det, attn_mask)
            r_i = (xs[i] - x_hat) * valid_tok
            residuals.append(r_i)
            # Scale quadratic penalty by 1 / B so it matches mean-reduced CE loss scale!
            B = tokens.size(0)
            term_quad = 0.5 * eff_rho * r_i.pow(2).sum() / B
            if eff_alpha > 0.0:
                term_dual = (lams[i] * r_i).sum() / B
                energy = energy + term_dual + term_quad
            else:
                energy = energy + term_quad

        grads_x = torch.autograd.grad(energy, xs, create_graph=False)
        with torch.no_grad():
            for i in range(L):
                # Clamp activation step for numerical stability on cyclic softmax attention
                g = grads_x[i].clamp(-5.0, 5.0)
                xs[i] = (xs[i] - eta_x * g).detach().requires_grad_(True)
            if eff_alpha > 0.0:
                for i in range(L):
                    # Re-evaluate residual at updated x or use current residual (Alg 1 PC-ALM)
                    lams[i] = (lams[i] + eff_alpha * eff_rho * residuals[i].detach()).clamp(-10.0, 10.0)
                    max_lam_norm = max(max_lam_norm, lams[i].norm(dim=-1).mean().item())

    # Phase 3: Strictly layer-local weight updates with (x*, lambda*) DETACHED!
    for p in model.parameters():
        p.requires_grad_(True)
    opt.zero_grad(set_to_none=True)

    xs_det = [x.detach() for x in xs]
    B = tokens.size(0)
    inv_scale = (1.0 / beta) if mode == "pc" else 1.0

    # 3a. Local readout head update from settled xs_det
    out_final = model.readout(xs_det, query_pos)
    loss_head = supervised_loss(out_final, batch, device)
    loss_head.backward()

    # 3b. Independent 1-layer local updates for each map g_i and input embedding e(u)
    u_emb_live = model.embed_input(tokens)
    for i in range(L):
        # Node i's local target is xs_det[i], input is xs_det[(i-1)%L] (detached!)
        if i == 0:
            x_hat_i = model.maps[L - 1](xs_det[L - 1], attn_mask) + u_emb_live
        else:
            x_hat_i = model.maps[i - 1](xs_det[i - 1], attn_mask)
        r_i = (xs_det[i] - x_hat_i) * valid_tok
        # Local augmented Lagrangian w.r.t. theta_{i-1} (and emb for i==0)
        if eff_alpha > 0.0:
            local_obj = ((lams[i].detach() * r_i).sum() + 0.5 * eff_rho * r_i.pow(2).sum()) / B
        else:
            local_obj = (0.5 * eff_rho * r_i.pow(2).sum() / B) * inv_scale
        local_obj.backward()

    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    opt.step()

    return {
        "sup_loss": sup_loss_val,
        "free_res": free_res,
        "lam_norm": max_lam_norm,
        "gnorm": gnorm,
    }


def train_cand2_circular(
    mode: str,  # "pc" or "pc_alm"
    splits: Dict[str, DynaRelDataset],
    device: torch.device,
    budget_s: float = 90.0,
    batch_size: int = 128,
    lr: float = 8e-4,
    alpha: float = 0.5,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Matched ~1.25M params: 3 circular blocks, d=192, d_ff=512
    model = CircularPCTransformer(d_model=192, n_heads=6, d_ff=512, n_nodes=3, free_sweeps=4).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_episodes)

    name = f"cand2_{mode}"
    # Smoke test on 1 batch
    smoke_batch = next(iter(loader))
    st0 = circular_pc_or_alm_step(
        model, opt, smoke_batch, device, mode=mode, free_sweeps=4, nudge_steps=6, eta_x=0.25, rho=1.0, alpha=alpha, beta=0.5
    )
    assert math.isfinite(st0["sup_loss"]) and math.isfinite(st0["gnorm"]) and st0["gnorm"] > 0, f"{name}: bad smoke {st0}"
    print(
        f"[{name}] params={n_params:,} smoke_loss={st0['sup_loss']:.4f} "
        f"free_res={st0['free_res']:.4f} lam={st0['lam_norm']:.4f} gnorm={st0['gnorm']:.3f} budget={budget_s:.0f}s"
    )

    t0 = time.perf_counter()
    steps = 1
    epochs = 0
    last_st = st0
    model.train()

    while time.perf_counter() - t0 < budget_s:
        epochs += 1
        for batch in loader:
            if time.perf_counter() - t0 >= budget_s:
                break
            steps += 1
            el_now = time.perf_counter() - t0
            if steps <= 100:
                cur_lr = lr * (steps / 100.0)
            else:
                frac = min(1.0, el_now / max(1.0, budget_s))
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            last_st = circular_pc_or_alm_step(
                model, opt, batch, device, mode=mode, free_sweeps=4, nudge_steps=6, eta_x=0.25, rho=1.0, alpha=alpha, beta=0.5
            )
            if not math.isfinite(last_st["sup_loss"]):
                print(f"  [{name}] DIVERGED (NaN/Inf) at step={steps}!")
                break
            if steps % 50 == 0:
                el = time.perf_counter() - t0
                print(
                    f"  [{name}] step={steps} ep={epochs} t={el:.1f}s "
                    f"loss={last_st['sup_loss']:.4f} free_res={last_st['free_res']:.4f} lam={last_st['lam_norm']:.3f}"
                )
        if not math.isfinite(last_st["sup_loss"]):
            break

    train_time = time.perf_counter() - t0
    results = {
        "name": name,
        "mode": mode,
        "alpha": alpha if mode == "pc_alm" else 0.0,
        "params": n_params,
        "train_steps": steps,
        "train_epochs": epochs,
        "train_time_s": round(train_time, 2),
        "final_loss": round(last_st["sup_loss"], 4) if math.isfinite(last_st["sup_loss"]) else None,
        "final_free_res": round(last_st["free_res"], 4),
        "final_lam_norm": round(last_st["lam_norm"], 4),
        "evals": {},
    }

    for ns in [4, 8, 16]:
        tag = f"sweeps={ns}"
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
