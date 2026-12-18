"""Stage-4 Bolt #2b: Frozen Qwen2.5-3B-Instruct + 4K-Param 0-BPTT Factor-Graph Energy (Bug-Fixed).

Fixes two exact bugs diagnosed in Bolt #2 v1 (`stage4_bolt2_qwen_cavity.py`):
  1. `w_unary` undertraining + anchor erasure: v1 averaged unary loss over 83% empty nodes at 0.35 weight
     under AdamW wd=0.25, leaving `|b| << |J|` so `sigmoid((|b/j_scale| - 0.25)*16)` zeroed out anchors
     (`anchor_acc = 0.075 / 0.51`, `unk_acc = 0.0`). Fix: compute unary PL loss on `det & has_unary`
     (still 0 sentence labels — strictly episode `node_labels`!), `wd=0.0` on biases, train-mean centering.
  2. Arity-matched semantic cue (1-entity vs 2-entity sentence, ZERO unseen words in prompt!) on 100% FROZEN
     `Qwen2.5-3B-Instruct` (d=2048), keeping 100% raw unmodified sentences with original person names.
     Total trainable parameters: ONLY 4,130 (0.00013% of 3.09B frozen LLM!).
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from arena import NODE_UNK, check_assignment_consistency
import stage3_testA_pretrained_prose as s3a


def fmt_unary(s: str) -> str:
    return (
        f"Sentence: {s}\n"
        f"Considering any negation carefully, does this person belong to the red side, the blue side, or is no side stated?\n"
        f"Answer:"
    )


def fmt_pair(s: str) -> str:
    return (
        f"Sentence: {s}\n"
        f"Considering any negation carefully, are the two people on the same side, on opposite sides, or is no side relation stated?\n"
        f"Answer:"
    )


def sentence_arity(s: str, names_set: set) -> int:
    seen = set()
    for w in s.split():
        if w in names_set:
            seen.add(w)
    return len(seen)


@torch.no_grad()
def encode_unique_arity_sentences(
    splits: Dict[str, s3a.TextProseDataset],
    model,
    tokenizer,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Encode every unique (arity, raw_sentence) once with 100% frozen Qwen2.5-3B-Instruct."""
    uniq = set()
    for ds in splits.values():
        for ep in ds.episodes:
            ns = set(ep.names)
            for s in ep.sentences:
                ar = sentence_arity(s, ns)
                if ar in (1, 2):
                    uniq.add((ar, s))
    uniq_list = sorted(uniq)
    t0 = time.perf_counter()
    d_emb = model.config.hidden_size
    vecs = torch.empty((len(uniq_list), d_emb), dtype=torch.float16)

    for st in range(0, len(uniq_list), batch_size):
        chunk = uniq_list[st : st + batch_size]
        prompts = [fmt_unary(s) if ar == 1 else fmt_pair(s) for ar, s in chunk]
        enc = tokenizer(prompts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc, use_cache=False).last_hidden_state
        lens = enc["attention_mask"].sum(dim=1) - 1
        last_h = out[torch.arange(len(chunk), device=device), lens].float()
        last_h = F.normalize(last_h, dim=-1)
        vecs[st : st + len(chunk)] = last_h.half().cpu()
        if (st // batch_size) % 100 == 0 and st > 0:
            print(f"    encoded {st + len(chunk):,}/{len(uniq_list):,} in {time.perf_counter()-t0:.1f}s")

    print(f"  Encoded {len(uniq_list):,} unique (arity, raw_sentence) pairs with frozen Qwen2.5-3B in {time.perf_counter()-t0:.1f}s")
    return {k: vecs[i] for i, k in enumerate(uniq_list)}


def fit_train_centering(
    train_ds: s3a.TextProseDataset,
    sent_map: Dict[Tuple[int, str], torch.Tensor],
    d_emb: int,
) -> Tuple[torch.Tensor, float, torch.Tensor, float]:
    """Compute strictly train-split mean & RMS scale for unary and pairwise embeddings (zero test leakage)."""
    u_vecs, p_vecs = [], []
    seen_u, seen_p = set(), set()
    for ep in train_ds.episodes:
        ns = set(ep.names)
        for s in ep.sentences:
            ar = sentence_arity(s, ns)
            if ar == 1 and s not in seen_u:
                seen_u.add(s); u_vecs.append(sent_map[(1, s)].float())
            elif ar == 2 and s not in seen_p:
                seen_p.add(s); p_vecs.append(sent_map[(2, s)].float())
    U = torch.stack(u_vecs, dim=0)
    P = torch.stack(p_vecs, dim=0)
    mu_u = U.mean(dim=0)
    mu_p = P.mean(dim=0)
    sc_u = (U - mu_u).norm(dim=-1).mean().item()
    sc_p = (P - mu_p).norm(dim=-1).mean().item()
    print(f"  Train centering fitted on {len(u_vecs):,} unary (rms={sc_u:.3f}) and {len(p_vecs):,} pair (rms={sc_p:.3f}) unique train sentences")
    return mu_u, max(sc_u, 1e-4), mu_p, max(sc_p, 1e-4)


def build_packed(
    ds: s3a.TextProseDataset,
    sent_map: Dict[Tuple[int, str], torch.Tensor],
    mu_u: torch.Tensor,
    sc_u: float,
    mu_p: torch.Tensor,
    sc_p: float,
    d_emb: int,
) -> List[Dict]:
    packed = []
    for ep in ds.episodes:
        C = len(ep.sentences)
        N = ep.n_nodes
        H = torch.zeros((C, d_emb), dtype=torch.float16)
        M = torch.zeros((C, N), dtype=torch.float32)
        name_to_idx = {nm: idx for idx, nm in enumerate(ep.names)}
        ns = set(ep.names)
        for c, s in enumerate(ep.sentences):
            ar = sentence_arity(s, ns)
            for w in s.split():
                if w in name_to_idx:
                    M[c, name_to_idx[w]] = 1.0
            if ar == 1:
                H[c] = ((sent_map[(1, s)].float() - mu_u) / sc_u).half()
            elif ar == 2:
                H[c] = ((sent_map[(2, s)].float() - mu_p) / sc_p).half()
        packed.append({
            "H": H,
            "M": M,
            "node_labels": torch.tensor(ep.node_labels if ep.is_sat == 1 else [-100] * N, dtype=torch.long),
            "is_sat": ep.is_sat,
            "ep": ep,
        })
    return packed


def collate_packed(items: List[Dict], device: torch.device) -> Dict:
    B = len(items)
    max_c = max(it["H"].size(0) for it in items)
    max_n = max(it["M"].size(1) for it in items)
    D = items[0]["H"].size(1)
    H = torch.zeros((B, max_c, D), dtype=torch.float32)
    M = torch.zeros((B, max_c, max_n), dtype=torch.float32)
    c_valid = torch.zeros((B, max_c), dtype=torch.bool)
    n_mask = torch.zeros((B, max_n), dtype=torch.bool)
    nl = torch.full((B, max_n), -100, dtype=torch.long)
    isat = torch.zeros((B,), dtype=torch.long)
    for b, it in enumerate(items):
        C, N = it["M"].shape
        H[b, :C] = it["H"].float()
        M[b, :C, :N] = it["M"]
        c_valid[b, :C] = True
        n_mask[b, :N] = True
        nl[b, :N] = it["node_labels"]
        isat[b] = it["is_sat"]
    return {
        "H": H.to(device), "M": M.to(device), "c_valid": c_valid.to(device),
        "n_mask": n_mask.to(device), "node_labels": nl.to(device),
        "is_sat": isat.to(device), "episodes": [it["ep"] for it in items],
    }


class LinearQwenFactorEnergy(nn.Module):
    """4,130-param Linear 0-BPTT Factor-Graph Energy over 100% FROZEN Qwen2.5-3B-Instruct."""

    def __init__(self, d_emb: int = 2048, n_trajectories: int = 8):
        super().__init__()
        self.n_trajectories = n_trajectories
        self.w_unary = nn.Linear(d_emb, 1)
        self.w_pair = nn.Linear(d_emb, 1)
        nn.init.normal_(self.w_unary.weight, std=0.01); nn.init.zeros_(self.w_unary.bias)
        nn.init.normal_(self.w_pair.weight, std=0.01); nn.init.zeros_(self.w_pair.bias)
        self.sat_head = nn.Linear(6, 2)
        self.node_head = nn.Linear(5, 3)

    def build_hamiltonian(self, H: torch.Tensor, M: torch.Tensor, c_valid: torch.Tensor, n_mask: torch.Tensor):
        B, C, N = M.shape
        n_ent = M.sum(dim=-1)
        is_unary = ((n_ent > 0.5) & (n_ent < 1.5) & c_valid).float()
        is_pair = ((n_ent > 1.5) & (n_ent < 2.5) & c_valid).float()

        u_c = self.w_unary(H).squeeze(-1) * is_unary
        j_c = self.w_pair(H).squeeze(-1) * is_pair

        b = torch.einsum("bci,bc->bi", M, u_c) * n_mask.float()
        J = torch.einsum("bci,bcj,bc->bij", M, M, j_c)
        eye = torch.eye(N, device=H.device, dtype=torch.bool).unsqueeze(0)
        J = J.masked_fill(eye | (~(n_mask.unsqueeze(2) & n_mask.unsqueeze(1))), 0.0)
        has_unary = (torch.einsum("bci,bc->bi", M, is_unary) > 0.5) & n_mask
        return J, b, u_c, j_c, is_unary, is_pair, has_unary

    @torch.no_grad()
    def relax_energy(self, J: torch.Tensor, b: torch.Tensor, n_mask: torch.Tensor, n_steps: int):
        B, N = b.shape
        M = self.n_trajectories
        nm = n_mask.float().unsqueeze(1)

        j_scale = J.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1.0)
        Jn = J / j_scale
        bn = b / j_scale.squeeze(-1)
        Jc = Jn * torch.sigmoid((Jn.abs() - 0.18) * 16.0)
        bc = bn * torch.sigmoid((bn.abs() - 0.18) * 16.0)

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
        mean_ef = sum_ef / (0.5 * Jc.abs().sum(dim=(-2, -1))).clamp(min=1.0).unsqueeze(1)
        cnt_viol = (w_viol > 0.30).float().sum(dim=(-2, -1)) * 0.5

        b_viol = F.relu(1.0 - torch.sign(bc).unsqueeze(1) * s_hard) * 0.5
        sum_af = (bc.abs().unsqueeze(1) * b_viol).sum(dim=-1)

        best_m = (sum_ef + sum_af).argmin(dim=1)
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

    def extract_feats(self, b: Dict, n_steps: int):
        J, bv, *_ = self.build_hamiltonian(b["H"], b["M"], b["c_valid"], b["n_mask"])
        s_tr, sat_feats, best_m = self.relax_energy(J, bv, b["n_mask"], n_steps=n_steps)
        ms = s_tr.mean(dim=1)
        ss = s_tr.std(dim=1)
        nf = torch.stack([ms, ms.abs(), ss, s_tr.abs().mean(dim=1), torch.log1p(bv.detach().abs())], dim=-1)
        bi = torch.arange(J.size(0), device=J.device)
        return sat_feats, nf, (s_tr[bi, best_m] >= 0).long(), J, bv

    def forward(self, b: Dict, n_steps: int = 32):
        sf, nf, bits, J, bv = self.extract_feats(b, n_steps=n_steps)
        return {
            "sat_logits": self.sat_head(sf),
            "node_logits": self.node_head(nf),
            "sampled_bits": bits,
            "J": J,
            "b": bv,
        }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Building Stage-4 Bolt #2b datasets (exact same Test A unseen-synonym splits, 2K train episodes)...")
    splits = {
        "train": s3a.TextProseDataset(2000, "train_id", seed=11001),
        "val_id": s3a.TextProseDataset(600, "val_id", seed=12001),
        "ood_depth_seen": s3a.TextProseDataset(600, "ood_depth_seen", seed=13001),
        "ood_unseen_lex": s3a.TextProseDataset(600, "ood_unseen_lex", seed=14001),
        "multi_sol_unseen": s3a.TextProseDataset(400, "multi_sol_unseen", seed=15001),
    }

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    qwen = AutoModel.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    d_emb = qwen.config.hidden_size

    sent_map = encode_unique_arity_sentences(splits, qwen, tokenizer, device, batch_size=32)
    del qwen
    torch.cuda.empty_cache()

    mu_u, sc_u, mu_p, sc_p = fit_train_centering(splits["train"], sent_map, d_emb)
    packed = {k: build_packed(v, sent_map, mu_u, sc_u, mu_p, sc_p, d_emb) for k, v in splits.items()}

    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    model = LinearQwenFactorEnergy(d_emb=d_emb, n_trajectories=8).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([
        {"params": [model.w_unary.weight, model.w_pair.weight], "lr": 1.2e-2, "weight_decay": 0.10},
        {"params": [model.w_unary.bias, model.w_pair.bias], "lr": 1.2e-2, "weight_decay": 0.0},
    ])

    t0 = time.perf_counter()
    tr_items = packed["train"]
    n_tr = len(tr_items)
    for ep_i in range(30):
        perm = torch.randperm(n_tr).tolist()
        for st in range(0, n_tr, 128):
            b = collate_packed([tr_items[i] for i in perm[st : st + 128]], device)
            nl = b["node_labels"]
            det = (nl == 0) | (nl == 1)
            unk = (nl == 2)
            if not det.any():
                continue
            J, bv, u_c, j_c, is_u, is_p, has_u = model.build_hamiltonian(b["H"], b["M"], b["c_valid"], b["n_mask"])
            sd = torch.where(nl == 1, 1.0, -1.0) * det.float()
            yb = (nl == 1).float()
            hf = bv + torch.bmm(J, sd.unsqueeze(-1)).squeeze(-1)
            keep = (torch.rand_like(sd) < 0.35).float() * det.float()
            hm = bv + torch.bmm(J, (sd * keep).unsqueeze(-1)).squeeze(-1)

            loss_pl = (
                F.binary_cross_entropy_with_logits(hf[det], yb[det])
                + 0.5 * F.binary_cross_entropy_with_logits(hm[det], yb[det])
            )
            du = det & has_u
            if du.any():
                loss_pl = loss_pl + 1.0 * F.binary_cross_entropy_with_logits(bv[du], yb[du])
            uu = unk & has_u
            reg = 0.04 * j_c[is_p > 0.5].abs().mean() + 0.02 * u_c[is_u > 0.5].abs().mean()
            if uu.any():
                reg = reg + 0.5 * bv[uu].pow(2).mean()
            opt.zero_grad(set_to_none=True)
            (loss_pl + reg).backward()
            opt.step()

    model.eval()
    cached_ro = []
    with torch.no_grad():
        for st in range(0, min(n_tr, 1280), 128):
            b = collate_packed(tr_items[st : st + 128], device)
            sf, nf, _, _, _ = model.extract_feats(b, n_steps=32)
            cached_ro.append((sf, nf, b["is_sat"], b["node_labels"]))
    s3a.fast_convex_calib(model.sat_head, model.node_head, cached_ro)
    print(f"  [bolt2b_qwen3b] trainable_params={n_p:,} train_time={time.perf_counter()-t0:.1f}s final_pl={loss_pl.item():.4f}")

    res = {"model_backbone": model_id, "trainable_params": n_p, "j_audit": {}, "evals": {}}
    for sp_name in ("val_id", "ood_depth_seen", "ood_unseen_lex", "multi_sol_unseen"):
        items_sp = packed[sp_name]
        e_sign = e_str = e_tot = a_sign = a_str = a_tot = dist_leak = dist_tot = 0
        j_abs_t, b_abs_t = [], []
        with torch.no_grad():
            for st in range(0, len(items_sp), 128):
                b = collate_packed(items_sp[st : st + 128], device)
                J, bv, *_ = model.build_hamiltonian(b["H"], b["M"], b["c_valid"], b["n_mask"])
                Jc, bc = J.cpu(), bv.cpu()
                for bi, ep in enumerate(b["episodes"]):
                    eset = set()
                    for u, v, r in ep.edges:
                        eset.add((u, v)); eset.add((v, u))
                        val = Jc[bi, u, v].item() * (1.0 if r == 0 else -1.0)
                        j_abs_t.append(abs(Jc[bi, u, v].item()))
                        if val > 0.0: e_sign += 1
                        if val > 0.3: e_str += 1
                        e_tot += 1
                    for i in range(ep.n_nodes):
                        for j in range(i + 1, ep.n_nodes):
                            if (i, j) not in eset:
                                dist_tot += 1
                                if abs(Jc[bi, i, j].item()) > 0.5:
                                    dist_leak += 1
                    for u, av in ep.anchors:
                        val = bc[bi, u].item() * (1.0 if av == 1 else -1.0)
                        b_abs_t.append(abs(bc[bi, u].item()))
                        if val > 0.0: a_sign += 1
                        if val > 0.3: a_str += 1
                        a_tot += 1
        res["j_audit"][sp_name] = {
            "edge_sign_acc": round(e_sign / max(1, e_tot), 4),
            "edge_strong_acc": round(e_str / max(1, e_tot), 4),
            "anchor_sign_acc": round(a_sign / max(1, a_tot), 4) if a_tot > 0 else None,
            "anchor_strong_acc": round(a_str / max(1, a_tot), 4) if a_tot > 0 else None,
            "spurious_edge_rate": round(dist_leak / max(1, dist_tot), 4),
            "mean_abs_J": round(sum(j_abs_t) / max(1, len(j_abs_t)), 3),
            "mean_abs_b": round(sum(b_abs_t) / max(1, len(b_abs_t)), 3) if b_abs_t else None,
        }
        ja = res["j_audit"][sp_name]
        print(
            f"  [J-audit {sp_name}] edge_sign={ja['edge_sign_acc']:.3f} (str={ja['edge_strong_acc']:.3f}, |J|={ja['mean_abs_J']}) | "
            f"anc_sign={ja['anchor_sign_acc']} (str={ja['anchor_strong_acc']}, |b|={ja['mean_abs_b']}) | spur={ja['spurious_edge_rate']:.4f}"
        )

    for ns in [32, 64]:
        res["evals"][f"T={ns}"] = {}
        for sp_name in ("val_id", "ood_depth_seen", "ood_unseen_lex", "multi_sol_unseen"):
            items_sp = packed[sp_name]
            sat_ok = sat_tot = node_ok = node_tot = det_ok = det_tot = unk_ok = unk_tot = ex_ok = ex_tot = ms_ok = ms_tot = 0
            ms_edge_sum = 0.0
            with torch.no_grad():
                for st in range(0, len(items_sp), 128):
                    b = collate_packed(items_sp[st : st + 128], device)
                    out = model(b, n_steps=ns)
                    sp = out["sat_logits"].argmax(-1).cpu()
                    np_pred = out["node_logits"].argmax(-1).cpu()
                    bits_all = out["sampled_bits"].cpu()
                    for bi, ep in enumerate(b["episodes"]):
                        N = ep.n_nodes
                        sat_tot += 1
                        if sp[bi].item() == ep.is_sat: sat_ok += 1
                        if ep.is_sat == 1:
                            ex_tot += 1
                            pl = np_pred[bi, :N].tolist()
                            if sp[bi].item() == 1 and pl == ep.node_labels: ex_ok += 1
                            for i in range(N):
                                node_tot += 1
                                if pl[i] == ep.node_labels[i]: node_ok += 1
                                if ep.node_labels[i] == NODE_UNK:
                                    unk_tot += 1
                                    if pl[i] == NODE_UNK: unk_ok += 1
                                else:
                                    det_tot += 1
                                    if pl[i] == ep.node_labels[i]: det_ok += 1
                        if sp_name == "multi_sol_unseen":
                            ms_tot += 1
                            ok, frac = check_assignment_consistency(bits_all[bi, :N].tolist(), ep.edges, ep.anchors)
                            if ok: ms_ok += 1
                            ms_edge_sum += frac
            ev = {
                "sat_acc": sat_ok / max(1, sat_tot),
                "node_acc": node_ok / max(1, node_tot),
                "det_acc": det_ok / max(1, det_tot) if det_tot > 0 else float("nan"),
                "unk_acc": unk_ok / max(1, unk_tot) if unk_tot > 0 else float("nan"),
                "ep_exact": ex_ok / max(1, ex_tot),
            }
            if ms_tot > 0:
                ev["multisol_exact"] = ms_ok / ms_tot
                ev["multisol_edge_acc"] = ms_edge_sum / ms_tot
            res["evals"][f"T={ns}"][sp_name] = ev
            if ns == 64:
                print(
                    f"  [bolt2b T=64 {sp_name}] sat={ev['sat_acc']:.3f} node={ev['node_acc']:.3f} "
                    f"det={ev['det_acc']:.3f} unk={ev['unk_acc']:.3f} ex={ev['ep_exact']:.3f}"
                    + (f" ms={ev['multisol_exact']:.3f} edge={ev['multisol_edge_acc']:.3f}" if "multisol_exact" in ev else "")
                )

    out_path = os.path.join(os.path.dirname(__file__), "results", "stage4_bolt2b_qwen3b_unseen_prose.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
