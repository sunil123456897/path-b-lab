"""Unified Stage-1 Kill-Arena Runner (matched wall-clock budget on RTX 5060)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Callable, Dict, Optional

import torch
from torch.utils.data import DataLoader

from arena import DynaRelDataset, collate_episodes, evaluate_model, run_leakage_audit
from baselines import LoopedTransformer, StandardTransformer, count_params, supervised_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_splits(n_train: int = 60000, n_val: int = 2000, n_ood: int = 2000, n_multi: int = 1000):
    return {
        "train": DynaRelDataset(n_train, "train_id", seed=1001),
        "val_id": DynaRelDataset(n_val, "id", seed=2001),
        "ood_depth": DynaRelDataset(n_ood, "ood_depth", seed=3001),
        "multi_sol": DynaRelDataset(n_multi, "multi_sol", seed=4001),
    }


def train_wallclock_bp(
    name: str,
    model: torch.nn.Module,
    splits: Dict[str, DynaRelDataset],
    device: torch.device,
    budget_s: float = 90.0,
    batch_size: int = 256,
    lr: float = 1e-3,
    eval_steps_list: Optional[list] = None,
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    model = model.to(device)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loader = DataLoader(splits["train"], batch_size=batch_size, shuffle=True, collate_fn=collate_episodes)

    # Smoke check on 1 batch: shapes, finite loss, live grads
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
    grad_norm0 = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    assert grad_norm0 > 0 and math.isfinite(grad_norm0), f"{name}: bad init grad norm {grad_norm0}"
    opt.zero_grad(set_to_none=True)

    print(f"[{name}] params={n_params:,} smoke_loss={loss0.item():.4f} init_gnorm={grad_norm0:.3f} budget={budget_s:.0f}s")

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
            # Linear warmup (first 200 steps) + smooth cosine decay over wall-clock progress
            el_now = time.perf_counter() - t0
            if steps <= 200:
                cur_lr = lr * (steps / 200.0)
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

    step_cfgs = eval_steps_list if eval_steps_list is not None else [None]
    for ns in step_cfgs:
        tag = "default" if ns is None else f"T={ns}"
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


import math


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="audit,ctrl0,ctrl1")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    targets = [x.strip() for x in args.only.split(",") if x.strip()]

    if "audit" in targets:
        audit = run_leakage_audit()
        print("=== LEAKAGE AUDIT ===")
        for k, v in audit.items():
            print(f"  {k}: {v:.4f}")

    if any(t != "audit" for t in targets):
        splits = make_splits()
        print(f"Splits ready: train={len(splits['train'])} val_id={len(splits['val_id'])} ood={len(splits['ood_depth'])} ms={len(splits['multi_sol'])}")
    else:
        return

    all_res = {}
    if "ctrl0" in targets:
        # Matched ~1.43M params: 4 layers, d=192, d_ff=512
        m0 = StandardTransformer(d_model=192, n_heads=6, n_layers=4, d_ff=512)
        all_res["ctrl0"] = train_wallclock_bp("ctrl0_std_tf4", m0, splits, device, budget_s=args.budget, seed=args.seed)

    if "ctrl1" in targets:
        # Matched ~1.45M params: 2 tied layers, d=256, d_ff=768, looped T=6
        m1 = LoopedTransformer(d_model=256, n_heads=8, d_ff=768, n_inner_layers=2, default_steps=6)
        all_res["ctrl1"] = train_wallclock_bp(
            "ctrl1_looped_tf", m1, splits, device, budget_s=args.budget, eval_steps_list=[6, 12, 18], seed=args.seed
        )

    if "cand1" in targets:
        from cand1_dyson_energy import train_cand1_dyson
        all_res["cand1"] = train_cand1_dyson(splits, device, budget_s=args.budget, use_conv=True, seed=args.seed)

    if "cand1_rope" in targets:
        from cand1_dyson_energy import train_cand1_dyson
        all_res["cand1_rope"] = train_cand1_dyson(splits, device, budget_s=args.budget, use_conv=False, seed=args.seed)

    if "cand2_pc" in targets:
        from cand2_circular_pcalm import train_cand2_circular
        all_res["cand2_pc"] = train_cand2_circular("pc", splits, device, budget_s=args.budget, seed=args.seed)

    if "cand2_pcalm" in targets:
        from cand2_circular_pcalm import train_cand2_circular
        all_res["cand2_pcalm"] = train_cand2_circular("pc_alm", splits, device, budget_s=args.budget, alpha=0.5, seed=args.seed)

    if "cand3" in targets:
        from cand3_looped_flow import train_cand3_flow
        all_res["cand3"] = train_cand3_flow(splits, device, budget_s=args.budget, seed=args.seed)

    if "cand4" in targets:
        from cand4_fastweight_unifier import train_cand4_fastweight
        all_res["cand4"] = train_cand4_fastweight(splits, device, budget_s=args.budget, seed=args.seed)

    if "cand5" in targets:
        from cand5_opf_energy import train_cand5_opf
        all_res["cand5"] = train_cand5_opf(splits, device, budget_s=args.budget, seed=args.seed)

    if "cand6" in targets:
        from cand6_goodview_jepa import train_cand6_jepa
        all_res["cand6"] = train_cand6_jepa(splits, device, budget_s=args.budget, seed=args.seed)

    if "cand7" in targets:
        from cand7_energy_nca import train_cand7_nca
        all_res["cand7"] = train_cand7_nca(splits, device, budget_s=args.budget, seed=args.seed)

    tag_name = "_".join(t for t in targets if t != "audit") or "run"
    out_path = os.path.join(os.path.dirname(__file__), "results", f"stage1_{tag_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
