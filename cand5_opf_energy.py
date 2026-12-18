"""Candidate #5: OPF Multi-Energy Equilibrium (Orthogonal Predictive Factorization + Multi-Timescale Energy).

Combines:
- Orthogonal Predictive Factorization (JEPA-Anything, 2026): splits representations into K=4 orthogonal
  factor subspaces with explicit cross-factor orthogonality and factor-activity variance regularization.
- Multi-timescale 0-BPTT dynamic energy equilibrium: each factor f builds its own bilinear coupling
  matrix J^{(f)}_{ij}(x) and field b^{(f)}_i(x) over continuous multi-factor states, trained via
  0-BPTT Masked Pseudolikelihood + OPF orthogonality/variance losses, relaxed jointly at K different
  damping timescales (fast local factors + slow global consistency factors).

Tests whether splitting scalar Ising energy (Cand #1) into K=4 orthogonal energy factors improves
chordal ID sat (92% in Cand #1) and multi-aspect OOD generalization, or adds instability/limit cycles.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arena import DynaRelDataset, VOCAB_SIZE, collate_episodes, evaluate_model
from baselines import RMSNorm, TransformerBlock, count_params


class OPFMultiEnergy(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_enc_layers: int = 2,
        d_ff: int = 768,
        n_factors: int = 4,
        d_factor: int = 32,
        default_steps: int = 32,
        n_trajectories: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_factors = n_factors
        self.d_factor = d_factor
        self.default_steps = default_steps
        self.n_trajectories = n_trajectories

        # Identical Conv1d(k=5) + 2-layer RoPE backbone
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)])
        self.norm = RMSNorm(d_model)

        # Learned orthogonal basis matrices B_f in R^{d_model x d_factor} (OPF, JEPA-Anything)
        self.factor_bases = nn.Parameter(torch.empty(n_factors, d_model, d_factor))
        nn.init.orthogonal_(self.factor_bases.view(n_factors * d_factor, d_model))

        # Per-factor Hamiltonian builders (each factor f has 2 heads)
        self.k_left = nn.Linear(d_factor, d_factor, bias=False)
        self.k_right = nn.Linear(d_factor, d_factor, bias=False)
        self.q_ent = nn.Linear(d_factor, d_factor, bias=False)
        self.w_pair = nn.Linear(d_factor, 1)

        self.q_ent_u = nn.Linear(d_factor, d_factor, bias=False)
        self.k_unary = nn.Linear(d_factor, d_factor, bias=False)
        self.w_unary = nn.Linear(d_factor, 1)

        nn.init.normal_(self.w_pair.weight, std=0.01)
        nn.init.zeros_(self.w_pair.bias)
        nn.init.normal_(self.w_unary.weight, std=0.01)
        nn.init.zeros_(self.w_unary.bias)

        # Cross-factor coupling matrix C in R^{K x K} (lets fast/slow factors reach joint equilibrium)
        self.factor_mix = nn.Parameter(torch.eye(n_factors) + 0.05 * torch.randn(n_factors, n_factors))

        # Multi-timescale damping rates per factor (fast local -> slow global)
        self.register_buffer("dampings", torch.linspace(0.30, 0.75, n_factors))

        # Detached multi-factor readout heads (ZERO BPTT through relaxation!)
        self.sat_head = nn.Linear(n_factors * 4 + 2, 2)
        self.node_head = nn.Linear(n_factors * 4 + 1, 3)

    def orth_and_var_loss(self, h_factors: torch.Tensor) -> torch.Tensor:
        """OPF within-factor & cross-factor orthogonality + factor variance regularization."""
        # Basis matrix B: (K*Df, D) -> Gram B B^T should approximate Identity
        K, D, Df = self.factor_bases.shape
        B_flat = self.factor_bases.permute(0, 2, 1).reshape(K * Df, D)
        gram = torch.matmul(B_flat, B_flat.t())
        eye = torch.eye(K * Df, device=gram.device, dtype=gram.dtype)
        loss_orth = (gram - eye).pow(2).mean()

        # Factor-activity variance term (discourages dead/collapsed factors)
        # h_factors: (B, K, L, Df)
        std_f = torch.sqrt(h_factors.float().var(dim=(0, 2)) + 1e-4)  # (K, Df)
        loss_var = F.relu(0.5 - std_f).mean()
        return 0.05 * loss_orth + 0.05 * loss_var

    def build_factor_hamiltonians(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L = tokens.shape
        N = query_pos.size(1)
        K, Df = self.n_factors, self.d_factor
        scale = 1.0 / math.sqrt(Df)

        h = self.tok_emb(tokens)
        h = h + F.silu(self.local_conv(h.transpose(1, 2)).transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, attn_mask)
        h = self.norm(h)

        # Project token states onto K orthogonal factor subspaces: (B, K, L, Df)
        h_f = torch.einsum("bld,kdf->bklf", h, self.factor_bases)
        idx = query_pos[:, None, :, None].expand(B, K, N, Df)
        q_f = torch.gather(h_f, dim=2, index=idx)  # (B, K, N, Df)

        qe = self.q_ent(q_f)      # (B, K, N, Df)
        kl = self.k_left(h_f)     # (B, K, L, Df)
        kr = self.k_right(h_f)    # (B, K, L, Df)

        nmask = node_mask[:, None, :, None]
        A_l = torch.softmax((torch.matmul(qe, kl.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
        A_r = torch.softmax((torch.matmul(qe, kr.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)

        tmask = attn_mask[:, None, :].to(h.dtype)
        wp = self.w_pair(h_f).squeeze(-1) * tmask  # (B, K, L)
        J_raw = torch.matmul(A_l * wp.unsqueeze(2), A_r.transpose(-2, -1))  # (B, K, N, N)
        J_f = 0.5 * (J_raw + J_raw.transpose(-2, -1))

        eye = torch.eye(N, device=tokens.device, dtype=torch.bool)[None, None, :, :]
        pair_valid = node_mask[:, None, :, None] & node_mask[:, None, None, :] & (~eye)
        J_f = J_f.masked_fill(~pair_valid, 0.0)

        qeu = self.q_ent_u(q_f)
        ku = self.k_unary(h_f)
        A_u = torch.softmax((torch.matmul(qeu, ku.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4), dim=2) * nmask.to(h.dtype)
        wu = self.w_unary(h_f).squeeze(-1) * tmask  # (B, K, L)
        b_f = (A_u * wu.unsqueeze(2)).sum(dim=3).masked_fill(~node_mask.unsqueeze(1), 0.0)  # (B, K, N)
        return J_f, b_f, h_f

    @torch.no_grad()
    def relax_multi_energy(
        self,
        J_f: torch.Tensor,   # (B, K, N, N)
        b_f: torch.Tensor,   # (B, K, N)
        node_mask: torch.Tensor,
        n_steps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Coupled multi-timescale equilibrium relaxation across K orthogonal energy factors."""
        Jf = J_f.float()
        bf = b_f.float()
        B, K, N, _ = Jf.shape
        M = self.n_trajectories
        nm = node_mask.float()[:, None, None, :]  # (B, 1, 1, N)

        # Normalize per episode across factors
        j_scale = Jf.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1.0)
        Jn = Jf / j_scale
        bn = bf / j_scale.squeeze(-1)
        Jc = Jn * torch.sigmoid((Jn.abs() - 0.25) * 16.0)
        bc = bn * torch.sigmoid((bn.abs() - 0.25) * 16.0)

        # Joint aggregated Hamiltonian + per-factor energies
        # Mix matrix normalized by row sum
        C_mix = torch.softmax(self.factor_mix.float(), dim=-1)  # (K, K)
        damps = self.dampings.float().view(1, 1, K, 1)

        # Spins per trajectory and per factor: s in R^{B x M x K x N}
        s = torch.randn((B, M, K, N), device=Jf.device, dtype=torch.float32) * 0.02 * nm

        for t in range(n_steps):
            frac = t / max(1, n_steps - 1)
            beta = 0.65 + 3.35 * (frac ** 1.3)
            # Within-factor Ising field: (B, M, K, N)
            local_field = bc.unsqueeze(1) + torch.einsum("bmkn,bknj->bmkj", s, Jc)
            # Cross-factor consensus pull (joint Nash/Pareto coupling across factors)
            cross_s = torch.einsum("kl,bmln->bmkn", C_mix, s)
            field = 0.85 * local_field + 0.15 * cross_s
            if frac < 0.25:
                field = field + torch.randn_like(field) * (0.04 * (1.0 - 4.0 * frac))
            target = torch.tanh(beta * field)
            s = ((1.0 - damps) * s + damps * target) * nm

        # Evaluate per-factor frustration on each trajectory
        s_hard = torch.where(s >= 0, 1.0, -1.0) * nm  # (B, M, K, N)
        prod = s_hard.unsqueeze(-1) * s_hard.unsqueeze(-2)  # (B, M, K, N, N)
        viol = F.relu(1.0 - torch.sign(Jc).unsqueeze(1) * prod) * 0.5
        w_viol = Jc.abs().unsqueeze(1) * viol

        sum_ef = 0.5 * w_viol.sum(dim=(-2, -1))              # (B, M, K)
        max_ef = w_viol.amax(dim=(-2, -1))                   # (B, M, K)
        denom = (0.5 * Jc.abs().sum(dim=(-2, -1))).clamp(min=1.0).unsqueeze(1)
        mean_ef = sum_ef / denom                             # (B, M, K)

        b_viol = F.relu(1.0 - torch.sign(bc).unsqueeze(1) * s_hard) * 0.5
        sum_af = (bc.abs().unsqueeze(1) * b_viol).sum(dim=-1)  # (B, M, K)

        tot_frust = (sum_ef + sum_af).sum(dim=-1)            # (B, M)
        best_m = tot_frust.argmin(dim=1)                     # (B,)
        b_idx = torch.arange(B, device=Jf.device)

        sat_feats = torch.cat(
            [
                torch.log1p(sum_ef[b_idx, best_m]),          # (B, K)
                max_ef[b_idx, best_m],                       # (B, K)
                mean_ef[b_idx, best_m],                      # (B, K)
                torch.log1p(sum_af[b_idx, best_m]),          # (B, K)
                s.abs().mean(dim=(1, 2, 3)).unsqueeze(-1),   # (B, 1)
                s.std(dim=2).mean(dim=(1, 2)).unsqueeze(-1), # cross-factor disagreement! (B, 1)
            ],
            dim=-1,
        )  # (B, 4K + 2)
        return s, sat_feats, best_m

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        T = self.default_steps if n_steps is None else n_steps
        J_f, b_f, _ = self.build_factor_hamiltonians(tokens, attn_mask, query_pos, node_mask)
        s, sat_feats, best_m = self.relax_multi_energy(J_f, b_f, node_mask, n_steps=T)

        # Per-node features across K factors: (B, N, 4K + 1)
        mean_s = s.mean(dim=1).transpose(1, 2)               # (B, N, K)
        abs_mean = mean_s.abs()                              # (B, N, K)
        std_s = s.std(dim=1).transpose(1, 2)                 # (B, N, K)
        abs_b = torch.log1p(b_f.detach().float().abs()).transpose(1, 2)  # (B, N, K)
        f_disagree = mean_s.std(dim=-1, keepdim=True)        # (B, N, 1)
        node_feats = torch.cat([mean_s, abs_mean, std_s, abs_b, f_disagree], dim=-1)

        node_logits = self.node_head(node_feats.to(self.node_head.weight.dtype))
        sat_logits = self.sat_head(sat_feats.to(self.sat_head.weight.dtype))

        B = tokens.size(0)
        b_idx = torch.arange(B, device=tokens.device)
        best_s = s[b_idx, best_m].mean(dim=1)  # consensus across factors on best trajectory
        sampled_bits = (best_s >= 0).long()

        return {"sat_logits": sat_logits, "node_logits": node_logits, "sampled_bits": sampled_bits}


def opf_energy_loss(
    model: OPFMultiEnergy,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    n_steps_readout: int = 24,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    tokens = batch["tokens"].to(device)
    attn_mask = batch["attn_mask"].to(device)
    query_pos = batch["query_pos"].to(device)
    node_mask = batch["node_mask"].to(device)
    node_labels = batch["node_labels"].to(device)
    is_sat = batch["is_sat"].to(device)

    J_f, b_f, h_f = model.build_factor_hamiltonians(tokens, attn_mask, query_pos, node_mask)
    loss_opf = model.orth_and_var_loss(h_f)

    det_mask = (node_labels == 0) | (node_labels == 1)
    unk_mask = (node_labels == 2)

    loss_pl = torch.tensor(0.0, device=device)
    if det_mask.any():
        s_det = torch.where(node_labels == 1, 1.0, -1.0) * det_mask.float()  # (B, N)
        y_bin = (node_labels == 1).float()
        K = model.n_factors

        # Train BOTH each factor independently (so every factor learns real physics) AND joint sum!
        J_sum = J_f.float().sum(dim=1)
        b_sum = b_f.float().sum(dim=1)
        keep = (torch.rand_like(s_det) < 0.30).float() * det_mask.float()

        h_full = b_sum + torch.bmm(J_sum, s_det.unsqueeze(-1)).squeeze(-1)
        h_mask = b_sum + torch.bmm(J_sum, (s_det * keep).unsqueeze(-1)).squeeze(-1)
        loss_joint = (
            F.binary_cross_entropy_with_logits(h_full[det_mask], y_bin[det_mask])
            + 0.5 * F.binary_cross_entropy_with_logits(h_mask[det_mask], y_bin[det_mask])
            + 0.35 * F.binary_cross_entropy_with_logits(b_sum[det_mask], y_bin[det_mask])
        )

        # Individual factor PL (keeps every orthogonal factor active on its own)
        h_each = b_f.float() + torch.einsum("bknj,bj->bkn", J_f.float(), s_det)  # (B, K, N)
        y_exp = y_bin.unsqueeze(1).expand(-1, K, -1)
        m_exp = det_mask.unsqueeze(1).expand(-1, K, -1)
        loss_each = F.binary_cross_entropy_with_logits(h_each[m_exp], y_exp[m_exp])
        loss_pl = loss_joint + 0.35 * loss_each

    reg = 0.03 * J_f.float().abs().mean() + 0.02 * b_f.float().abs().mean()
    if unk_mask.any():
        reg = reg + 0.1 * b_f.float().transpose(1, 2)[unk_mask].pow(2).mean()

    s, sat_feats, _ = model.relax_multi_energy(J_f.detach(), b_f.detach(), node_mask, n_steps=n_steps_readout)
    mean_s = s.mean(dim=1).transpose(1, 2)
    abs_mean = mean_s.abs()
    std_s = s.std(dim=1).transpose(1, 2)
    abs_b = torch.log1p(b_f.detach().float().abs()).transpose(1, 2)
    f_disagree = mean_s.std(dim=-1, keepdim=True)
    node_feats = torch.cat([mean_s, abs_mean, std_s, abs_b, f_disagree], dim=-1)

    sat_logits = model.sat_head(sat_feats.to(model.sat_head.weight.dtype))
    node_logits = model.node_head(node_feats.to(model.node_head.weight.dtype))

    loss_sat = F.cross_entropy(sat_logits, is_sat)
    valid_n = node_labels != -100
    loss_node = F.cross_entropy(node_logits[valid_n], node_labels[valid_n]) if valid_n.any() else torch.tensor(0.0, device=device)

    total = loss_pl + loss_opf + reg + 0.5 * loss_sat + 0.5 * loss_node
    return total, {"pl": loss_pl.item(), "opf": loss_opf.item(), "sat_ro": loss_sat.item()}


def train_cand5_opf(
    splits: Dict[str, DynaRelDataset],
    device: torch.device,
    budget_s: float = 90.0,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = OPFMultiEnergy(d_model=256, n_heads=8, n_enc_layers=2, d_ff=768, n_factors=4, d_factor=32).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_episodes)

    name = "cand5_opf_energy"
    smoke_batch = next(iter(loader))
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss0, st0 = opf_energy_loss(model, smoke_batch, device, n_steps_readout=24)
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
            cur_lr = lr * (steps / 150.0) if steps <= 150 else lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el_now / max(1.0, budget_s)))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, st = opf_energy_loss(model, batch, device, n_steps_readout=24)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = loss.item()
            if steps % 300 == 0:
                print(f"  [{name}] step={steps} ep={epochs} t={time.perf_counter()-t0:.1f}s tot={last_loss:.4f} pl={st['pl']:.4f} opf={st['opf']:.4f}")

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
    for ns in [16, 32, 64, 128]:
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
