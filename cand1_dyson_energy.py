"""Candidate #1: Dyson-Attention Energy (0-BPTT Dynamic Hamiltonian + Annealed Ising Relaxation).

Core idea:
- Identical local Conv1d(k=5) + 2-layer RoPE Transformer encoder as baselines (zero parser, zero syntax hacks).
- Bilinear clause-mediated attention builds dynamic symmetric coupling J_ij(x) and unary field b_i(x).
- STRICT 0-BPTT training: Masked Pseudolikelihood on J, b + label-free L1 sparsity on J.
- Paramagnetic-to-ferromagnetic annealing from near-zero noise s^{(0)} ~ N(0, 0.02):
    * Eliminates frozen domain walls on long OOD rings (anchor wave travels freely before tanh freezes).
    * Preserves symmetry breaking across M=8 trajectories on unanchored (UNKNOWN / Multi-Solution) components.
    * Normalized J_eff keeps phase-transition temperature invariant across graph sizes N=6..20.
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


class DysonAttentionEnergy(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_enc_layers: int = 2,
        d_ff: int = 768,
        n_factor_heads: int = 8,
        d_factor: int = 32,
        default_steps: int = 32,
        n_trajectories: int = 8,
        use_conv: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_factor_heads = n_factor_heads
        self.d_factor = d_factor
        self.default_steps = default_steps
        self.n_trajectories = n_trajectories
        self.use_conv = use_conv

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        if use_conv:
            self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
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

        # Small init prevents initial J/b explosion over L tokens
        nn.init.normal_(self.w_pair.weight, std=0.01)
        nn.init.zeros_(self.w_pair.bias)
        nn.init.normal_(self.w_unary.weight, std=0.01)
        nn.init.zeros_(self.w_unary.bias)

        # Tiny detached physics-readout heads (ZERO BPTT into J/b!)
        self.sat_head = nn.Linear(5, 2)
        self.node_head = nn.Linear(5, 3)

    def build_hamiltonian(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = tokens.shape
        N = query_pos.size(1)
        H_f, D_f = self.n_factor_heads, self.d_factor
        scale = 1.0 / math.sqrt(D_f)

        h = self.tok_emb(tokens)
        if self.use_conv:
            h = h + F.silu(self.local_conv(h.transpose(1, 2)).transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, attn_mask)
        h = self.norm(h)

        idx = query_pos.unsqueeze(-1).expand(B, N, self.d_model)
        q_states = torch.gather(h, dim=1, index=idx)

        qe = self.q_ent(q_states).view(B, N, H_f, D_f).permute(0, 2, 1, 3)
        kl = self.k_left(h).view(B, L, H_f, D_f).permute(0, 2, 1, 3)
        kr = self.k_right(h).view(B, L, H_f, D_f).permute(0, 2, 1, 3)

        nmask = node_mask[:, None, :, None]
        logits_l = (torch.matmul(qe, kl.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4)
        logits_r = (torch.matmul(qe, kr.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4)
        A_l = torch.softmax(logits_l, dim=2) * nmask.to(logits_l.dtype)
        A_r = torch.softmax(logits_r, dim=2) * nmask.to(logits_r.dtype)

        tmask = attn_mask[:, None, :].to(h.dtype)
        wp = self.w_pair(h).transpose(1, 2) * tmask
        J_raw = torch.matmul(A_l * wp.unsqueeze(2), A_r.transpose(-2, -1)).sum(dim=1)
        J = 0.5 * (J_raw + J_raw.transpose(-2, -1))

        eye = torch.eye(N, device=tokens.device, dtype=torch.bool).unsqueeze(0)
        pair_valid = node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & (~eye)
        J = J.masked_fill(~pair_valid, 0.0)

        qeu = self.q_ent_u(q_states).view(B, N, H_f, D_f).permute(0, 2, 1, 3)
        ku = self.k_unary(h).view(B, L, H_f, D_f).permute(0, 2, 1, 3)
        logits_u = (torch.matmul(qeu, ku.transpose(-2, -1)) * scale).masked_fill(~nmask, -1e4)
        A_u = torch.softmax(logits_u, dim=2) * nmask.to(logits_u.dtype)
        wu = self.w_unary(h).transpose(1, 2) * tmask
        b = (A_u * wu.unsqueeze(2)).sum(dim=(1, 3)).masked_fill(~node_mask, 0.0)
        return J, b

    @torch.no_grad()
    def relax_energy(
        self,
        J: torch.Tensor,
        b: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: int,
        n_traj: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Paramagnetic-to-ferromagnetic annealed relaxation (avoids domain-wall freezing on long OOD rings)."""
        J_f = J.float()
        b_f = b.float()
        B, N = b_f.shape
        M = self.n_trajectories if n_traj is None else n_traj
        nm = node_mask.float().unsqueeze(1)  # (B, 1, N)

        # Normalize coupling scale per episode so phase transition temperature is invariant to N and |J|!
        j_scale = J_f.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1.0)  # (B, 1, 1)
        J_n = J_f / j_scale
        b_n = b_f / j_scale.squeeze(-1)

        # Soft-threshold phantom near-zero couplings strictly relative to episode's strongest learned edge
        # (smoothly suppresses O(N^2) tiny attention floor noise without any hardcoded task threshold)
        abs_Jn = J_n.abs()
        J_clean = J_n * torch.sigmoid((abs_Jn - 0.25) * 16.0)
        abs_bn = b_n.abs()
        b_clean = b_n * torch.sigmoid((abs_bn - 0.25) * 16.0)

        # Near-zero paramagnetic init: anchor wave propagates cleanly across 20+ hops before nonlinear lock-in,
        # while unanchored components amplify tiny random symmetry-breaking seed into +-ground states!
        s = torch.randn((B, M, N), device=J.device, dtype=torch.float32) * 0.02 * nm

        # Phase 1 (first 60% of steps): gentle linear/soft propagation from paramagnetic state (beta 0.6 -> 1.8)
        # Phase 2 (last 40% of steps): sharp crystallization + low-T cleanup (beta 1.8 -> 4.0)
        damping = 0.55
        for t in range(n_steps):
            frac = t / max(1, n_steps - 1)
            beta = 0.65 + 3.35 * (frac ** 1.3)
            field = b_clean.unsqueeze(1) + torch.matmul(s, J_clean)
            if frac < 0.25:
                # Tiny symmetry-breaking nudge only on near-zero nodes (helps unanchored components split cleanly)
                field = field + torch.randn_like(field) * (0.04 * (1.0 - 4.0 * frac))
            target = torch.tanh(beta * field)
            s = ((1.0 - damping) * s + damping * target) * nm

        # Evaluate discrete constraint frustration on normalized clean couplings
        s_hard = torch.where(s >= 0, 1.0, -1.0) * nm  # (B, M, N)
        prod = s_hard.unsqueeze(-1) * s_hard.unsqueeze(-2)
        viol = F.relu(1.0 - torch.sign(J_clean).unsqueeze(1) * prod) * 0.5  # {0, 1}
        edge_w = J_clean.abs()
        weighted_viol = edge_w.unsqueeze(1) * viol

        sum_edge_frust = 0.5 * weighted_viol.sum(dim=(-2, -1))
        max_edge_frust = weighted_viol.amax(dim=(-2, -1))
        denom_w = (0.5 * edge_w.sum(dim=(-2, -1))).clamp(min=1.0)
        mean_edge_frust = sum_edge_frust / denom_w.unsqueeze(1)

        b_viol = F.relu(1.0 - torch.sign(b_clean).unsqueeze(1) * s_hard) * 0.5
        sum_anchor_frust = (b_clean.abs().unsqueeze(1) * b_viol).sum(dim=-1)

        total_frust = sum_edge_frust + sum_anchor_frust
        best_m = total_frust.argmin(dim=1)
        b_idx = torch.arange(B, device=J.device)

        best_sum_ef = sum_edge_frust[b_idx, best_m]
        best_max_ef = max_edge_frust[b_idx, best_m]
        best_mean_ef = mean_edge_frust[b_idx, best_m]
        best_af = sum_anchor_frust[b_idx, best_m]
        mean_abs_s = (s.abs().sum(dim=-1) / nm.squeeze(1).sum(dim=-1, keepdim=True).clamp(min=1.0)).mean(dim=1)

        sat_feats = torch.stack(
            [
                torch.log1p(best_sum_ef),
                best_max_ef,
                best_mean_ef,
                torch.log1p(best_af),
                mean_abs_s,
            ],
            dim=-1,
        )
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
        J, b = self.build_hamiltonian(tokens, attn_mask, query_pos, node_mask)
        s_traj, sat_feats, best_m = self.relax_energy(J, b, node_mask, n_steps=T)

        mean_s = s_traj.mean(dim=1)
        std_s = s_traj.std(dim=1)
        mean_abs_si = s_traj.abs().mean(dim=1)
        abs_b = torch.log1p(b.detach().float().abs())

        node_feats = torch.stack([mean_s, mean_s.abs(), std_s, mean_abs_si, abs_b], dim=-1)
        node_logits = self.node_head(node_feats.to(self.node_head.weight.dtype))
        sat_logits = self.sat_head(sat_feats.to(self.sat_head.weight.dtype))

        B = tokens.size(0)
        b_idx = torch.arange(B, device=tokens.device)
        best_s = s_traj[b_idx, best_m]
        sampled_bits = (best_s >= 0).long()

        return {
            "sat_logits": sat_logits,
            "node_logits": node_logits,
            "sampled_bits": sampled_bits,
            "J": J,
            "b": b,
        }


def dyson_zero_bptt_loss(
    model: DysonAttentionEnergy,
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

    J, b = model.build_hamiltonian(tokens, attn_mask, query_pos, node_mask)

    det_mask = (node_labels == 0) | (node_labels == 1)
    unk_mask = (node_labels == 2)

    loss_pl = torch.tensor(0.0, device=device)
    if det_mask.any():
        s_det = torch.where(node_labels == 1, 1.0, -1.0) * det_mask.float()
        y_bin = (node_labels == 1).float()

        h_full = b.float() + torch.bmm(J.float(), s_det.unsqueeze(-1)).squeeze(-1)
        loss_full = F.binary_cross_entropy_with_logits(h_full[det_mask], y_bin[det_mask])

        keep = (torch.rand_like(s_det) < 0.30).float() * det_mask.float()
        h_mask = b.float() + torch.bmm(J.float(), (s_det * keep).unsqueeze(-1)).squeeze(-1)
        loss_mask = F.binary_cross_entropy_with_logits(h_mask[det_mask], y_bin[det_mask])

        loss_unary = F.binary_cross_entropy_with_logits(b.float()[det_mask], y_bin[det_mask])
        loss_pl = loss_full + 0.5 * loss_mask + 0.35 * loss_unary

    # Label-free L1 sparsity suppresses phantom O(N^2) non-edge couplings cleanly
    reg_J = 0.03 * J.float().abs().mean() + 1e-4 * J.float().pow(2).mean()
    reg_b = 0.02 * b.float().abs().mean()
    if unk_mask.any():
        reg_b = reg_b + 0.1 * b.float()[unk_mask].pow(2).mean()

    s_traj, sat_feats, _ = model.relax_energy(J.detach(), b.detach(), node_mask, n_steps=n_steps_readout)
    mean_s = s_traj.mean(dim=1)
    std_s = s_traj.std(dim=1)
    mean_abs_si = s_traj.abs().mean(dim=1)
    abs_b = torch.log1p(b.detach().float().abs())
    node_feats = torch.stack([mean_s, mean_s.abs(), std_s, mean_abs_si, abs_b], dim=-1)

    sat_logits = model.sat_head(sat_feats.to(model.sat_head.weight.dtype))
    node_logits = model.node_head(node_feats.to(model.node_head.weight.dtype))

    loss_sat = F.cross_entropy(sat_logits, is_sat)
    valid_n = node_labels != -100
    loss_node_ro = F.cross_entropy(node_logits[valid_n], node_labels[valid_n]) if valid_n.any() else torch.tensor(0.0, device=device)

    total = loss_pl + reg_J + reg_b + 0.5 * loss_sat + 0.5 * loss_node_ro
    return total, {"pl": loss_pl.item(), "sat_ro": loss_sat.item(), "node_ro": loss_node_ro.item()}


def train_cand1_dyson(
    splits: Dict[str, DynaRelDataset],
    device: torch.device,
    budget_s: float = 90.0,
    batch_size: int = 256,
    lr: float = 1e-3,
    use_conv: bool = True,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = DysonAttentionEnergy(
        d_model=256,
        n_heads=8,
        n_enc_layers=2,
        d_ff=768,
        n_factor_heads=8,
        d_factor=32,
        default_steps=32,
        n_trajectories=8,
        use_conv=use_conv,
    ).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_episodes)

    name = "cand1_dyson_conv5" if use_conv else "cand1_dyson_pure_rope"
    smoke_batch = next(iter(loader))
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss0, st0 = dyson_zero_bptt_loss(model, smoke_batch, device, n_steps_readout=24)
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
                loss, st = dyson_zero_bptt_loss(model, batch, device, n_steps_readout=24)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = loss.item()
            if steps % 400 == 0:
                el = time.perf_counter() - t0
                print(
                    f"  [{name}] step={steps} ep={epochs} t={el:.1f}s "
                    f"tot={last_loss:.4f} pl={st['pl']:.4f} sat_ro={st['sat_ro']:.3f} node_ro={st['node_ro']:.3f}"
                )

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
