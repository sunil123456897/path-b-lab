"""Candidate #7: Energy-Guided Asynchronous Neural Cellular Automaton (ZERO Global O(L^2) Attention).

Faithful test of Reasoning with Neural Cellular Automata (Etcheverry et al., 2026) on flat sequences:
- Strictly LOCAL perception along the 1D token tape (multi-scale depthwise Conv1d neighborhood, ZERO global attention!).
- Partitioned cell state: immutable input slice C_in (anchored token embedding) + mutable hidden slice C_hid.
- Asynchronous stochastic cell firing m_i ~ Bernoulli(p_fire) modulated by cell self-uncertainty,
  plus group-wise unit-norm cell normalization (Section 3.1 of NCA paper).
- Trained with stochastic multi-step rollouts + noise perturbations & detached carry replay (emulating
  deep convergence without unbounded BPTT).

Directly tests whether purely local decentralized diffusion can survive long-range shuffled entity binding.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from arena import DynaRelDataset, NUM_NODE_CLASSES, VOCAB_SIZE, collate_episodes, evaluate_model
from baselines import RMSNorm, _extract_heads, count_params, supervised_loss


class SequenceNCA(nn.Module):
    """Strictly local asynchronous 1D Neural Cellular Automaton (~1.42M params, ZERO global attention)."""

    def __init__(
        self,
        c_in: int = 128,
        c_hid: int = 256,
        n_groups: int = 8,
        default_steps: int = 24,
        p_fire: float = 0.75,
    ):
        super().__init__()
        self.c_in = c_in
        self.c_hid = c_hid
        self.c_tot = c_in + c_hid
        self.n_groups = n_groups
        self.default_steps = default_steps
        self.p_fire = p_fire

        self.tok_emb = nn.Embedding(VOCAB_SIZE, c_in)
        self.in_conv = nn.Conv1d(c_in, c_in, kernel_size=5, padding=2, groups=4)

        # Strictly local perception: k=5 immediate neighbors + dilated k=5 (dilation=3) local wave
        self.perc_near = nn.Conv1d(self.c_tot, self.c_tot, kernel_size=5, padding=2, groups=self.c_tot)
        self.perc_mid = nn.Conv1d(self.c_tot, self.c_tot, kernel_size=5, padding=6, dilation=3, groups=self.c_tot)

        # Shared weight-tied cell update MLP (maps perception -> delta C_hid + local energy/confidence)
        self.upd_fc1 = nn.Linear(3 * self.c_tot, 1024)
        self.upd_fc2 = nn.Linear(1024, c_hid)
        self.conf_head = nn.Linear(c_hid, 1)  # decentralized confidence -> freezes settled cells!

        self.out_norm = RMSNorm(c_hid)
        self.cls_head = nn.Linear(c_hid, 2)
        self.node_head = nn.Linear(c_hid, NUM_NODE_CLASSES)

    def _group_unit_norm(self, h: torch.Tensor) -> torch.Tensor:
        # Group-wise L2 normalization (Section 3.1 of Reasoning with NCAs)
        B, L, C = h.shape
        g = self.n_groups
        hg = h.view(B, L, g, C // g)
        hg = F.normalize(hg, dim=-1, eps=1e-5) * math.sqrt(C // g)
        return hg.view(B, L, C)

    def nca_step(self, x_in: torch.Tensor, h: torch.Tensor, attn_mask: torch.Tensor, stochastic: bool) -> torch.Tensor:
        # Concatenate immutable C_in with mutable C_hid
        state = torch.cat([x_in, h], dim=-1)  # (B, L, C_tot)
        st_t = state.transpose(1, 2)          # (B, C_tot, L)
        p1 = self.perc_near(st_t).transpose(1, 2)
        p2 = self.perc_mid(st_t).transpose(1, 2)
        perc = torch.cat([state, p1, p2], dim=-1)

        delta = self.upd_fc2(F.silu(self.upd_fc1(perc)))

        # Decentralized adaptive compute: confident cells damp updates; asynchronous stochastic mask
        conf = torch.sigmoid(self.conf_head(h))  # (B, L, 1), 1 = settled
        rate = 1.0 - 0.7 * conf
        if stochastic:
            fire = (torch.rand((h.size(0), h.size(1), 1), device=h.device) < self.p_fire).to(h.dtype)
            # Tiny stochastic perturbation (Sec 3.2: improves robustness & symmetry breaking)
            delta = delta + torch.randn_like(delta) * 0.02
        else:
            fire = torch.tensor(self.p_fire, device=h.device, dtype=h.dtype)

        h_next = h + (fire * rate) * delta
        h_next = self._group_unit_norm(h_next) * attn_mask.unsqueeze(-1).to(h.dtype)
        return h_next

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: torch.Tensor,
        query_pos: torch.Tensor,
        node_mask: torch.Tensor,
        n_steps: Optional[int] = None,
        truncated_bptt: int = 0,
    ) -> Dict[str, torch.Tensor]:
        T = self.default_steps if n_steps is None else n_steps
        B, L = tokens.shape
        x_in = self.tok_emb(tokens)
        x_in = (x_in + F.silu(self.in_conv(x_in.transpose(1, 2)).transpose(1, 2))) * attn_mask.unsqueeze(-1).to(x_in.dtype)

        # Initialize mutable hidden slice with tiny symmetry-breaking noise
        h = torch.randn((B, L, self.c_hid), device=tokens.device, dtype=x_in.dtype) * 0.05 * attn_mask.unsqueeze(-1).to(x_in.dtype)

        if self.training and truncated_bptt > 0 and T > truncated_bptt:
            # Emulate replay rollout: detach warm-up steps, backprop only through last `truncated_bptt` steps!
            with torch.no_grad():
                for _ in range(T - truncated_bptt):
                    h = self.nca_step(x_in, h, attn_mask, stochastic=True)
            h = h.detach()
            for _ in range(truncated_bptt):
                h = self.nca_step(x_in, h, attn_mask, stochastic=True)
        else:
            for _ in range(T):
                h = self.nca_step(x_in, h, attn_mask, stochastic=self.training)

        h_out = self.out_norm(h)
        out = _extract_heads(h_out, query_pos, self.cls_head, self.node_head)
        out["sampled_bits"] = out["node_logits"][:, :, :2].argmax(dim=-1)
        return out


def train_cand7_nca(
    splits: Dict[str, DynaRelDataset],
    device: torch.device,
    budget_s: float = 90.0,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = SequenceNCA(c_in=128, c_hid=256, n_groups=8, default_steps=24, p_fire=0.75).to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_episodes)

    name = "cand7_energy_nca"
    smoke_batch = next(iter(loader))
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out0 = model(
            smoke_batch["tokens"].to(device),
            smoke_batch["attn_mask"].to(device),
            smoke_batch["query_pos"].to(device),
            smoke_batch["node_mask"].to(device),
            n_steps=16,
            truncated_bptt=8,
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
            cur_lr = lr * (steps / 150.0) if steps <= 150 else lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, el_now / max(1.0, budget_s)))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            # Randomize rollout length in [12, 28] with 8-step truncated backprop (replay stability)
            T_roll = 12 + (steps * 7) % 17
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    batch["tokens"].to(device),
                    batch["attn_mask"].to(device),
                    batch["query_pos"].to(device),
                    batch["node_mask"].to(device),
                    n_steps=T_roll,
                    truncated_bptt=8,
                )
                loss = supervised_loss(out, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = loss.item()
            if steps % 200 == 0:
                print(f"  [{name}] step={steps} ep={epochs} t={time.perf_counter()-t0:.1f}s loss={last_loss:.4f}")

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
    for ns in [24, 48, 96]:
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
